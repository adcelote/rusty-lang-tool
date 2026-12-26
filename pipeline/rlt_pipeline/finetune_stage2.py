"""Stage-2 fine-tuning (+ optional ensemble knowledge distillation) for `scianek/gec-*` taggers.

Preserves the exact checkpoint 5,002-label head (`label_proj_layer`, `d_proj_layer`) so the
fine-tuned model exports directly through `pipeline/rlt_pipeline/quantize.py` into `rlt-tagger`
with zero Rust changes.

Intended to run on a single GPU (T4 / A10 / A100 — typically 10–40 min on WI+LOCNESS train):

    python -m rlt_pipeline.finetune_stage2 \\
        --base-model scianek/gec-roberta-base \\
        --train-m2 data/wi+locness/m2/ABC.train.gold.bea19.m2 \\
        --dev-m2 resources/l4/eval/dev.gold.m2 \\
        --out-dir runs/roberta-base-stage2 \\
        --epochs 4 --lr 5e-6 --batch-size 32 --bf16 --export-onnx

License note: WI+LOCNESS / FCE / NUCLE are non-commercial research datasets. Any model fine-tuned
on them inherits those restrictions; use commercially safe datasets for commercial bundles.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel

from .quantize import quantize_model


class GecTagger(nn.Module):
    """Exact wrapper matching `scianek/gec-*` safetensors checkpoints."""

    def __init__(self, encoder: nn.Module, n_labels: int, n_d: int = 2) -> None:
        super().__init__()
        self.bert = encoder
        hidden = encoder.config.hidden_size
        self.label_proj_layer = nn.Linear(hidden, n_labels)
        self.d_proj_layer = nn.Linear(hidden, n_d)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.label_proj_layer(h), self.d_proj_layer(h)


def parse_m2_examples(m2_path: Path, annotator: str = "0") -> list[tuple[list[str], list[tuple[int, int, str]]]]:
    """Parse an M2 file into `(src_tokens, [(start, end, repl), ...])` examples."""
    examples: list[tuple[list[str], list[tuple[int, int, str]]]] = []
    cur_src: list[str] | None = None
    cur_edits: list[tuple[int, int, str]] = []
    for raw in m2_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            if cur_src is not None:
                examples.append((cur_src, cur_edits))
                cur_src = None
                cur_edits = []
            continue
        if line.startswith("S "):
            cur_src = line[2:].split()
            cur_edits = []
        elif line.startswith("A ") and cur_src is not None:
            parts = line[2:].split("|||")
            if len(parts) < 3 or parts[1] in {"noop", "UNK", "Um", "-NONE-"}:
                continue
            if len(parts) > 5 and parts[5].strip() != annotator:
                continue
            s, e = map(int, parts[0].split())
            if s >= 0:
                cur_edits.append((s, e, parts[2]))
    if cur_src is not None:
        examples.append((cur_src, cur_edits))
    return examples


def infer_tag(src_tok: str, repl: str, label2id: dict[str, int]) -> str | None:
    """Map a single-token gold edit to the closest tag inside the checkpoint's vocabulary."""
    if not repl:
        return "$DELETE" if "$DELETE" in label2id else None
    rep_tag = f"$REPLACE_{repl}"
    if rep_tag in label2id:
        return rep_tag
    if repl.lower() == src_tok.lower():
        if repl == src_tok.upper() and "$TRANSFORM_CASE_UPPER" in label2id:
            return "$TRANSFORM_CASE_UPPER"
        if repl == src_tok.lower() and "$TRANSFORM_CASE_LOWER" in label2id:
            return "$TRANSFORM_CASE_LOWER"
        if repl == src_tok.capitalize() and "$TRANSFORM_CASE_CAPITAL" in label2id:
            return "$TRANSFORM_CASE_CAPITAL"
    if repl == f"{src_tok}s" and "$TRANSFORM_AGREEMENT_PLURAL" in label2id:
        return "$TRANSFORM_AGREEMENT_PLURAL"
    if src_tok == f"{repl}s" and "$TRANSFORM_AGREEMENT_SINGULAR" in label2id:
        return "$TRANSFORM_AGREEMENT_SINGULAR"
    return None


def edits_to_word_tags(
    src_tokens: list[str], edits: list[tuple[int, int, str]], label2id: dict[str, int]
) -> tuple[list[str], list[int]]:
    """Convert M2 edits to word-level edit tags (plus `$START` at index 0) and binary d-tags."""
    words = ["$START", *src_tokens]
    tags = ["$KEEP"] * len(words)
    d_tags = [0] * len(words)
    for start, end, repl in edits:
        if start == end:
            # Insertion after `start` (word index `start` in `$START`-prepended sequence).
            app_tag = f"$APPEND_{repl}"
            if app_tag in label2id and start < len(words):
                tags[start] = app_tag
                d_tags[start] = 1
        elif end - start == 1 and start + 1 < len(words):
            tag = infer_tag(src_tokens[start], repl, label2id)
            if tag is not None:
                tags[start + 1] = tag
                d_tags[start + 1] = 1
        elif end - start == 2 and start + 2 < len(words):
            if repl == src_tokens[start] + src_tokens[start + 1] and "$MERGE_SPACE" in label2id:
                tags[start + 1] = "$MERGE_SPACE"
                d_tags[start + 1] = 1
            elif repl == f"{src_tokens[start]}-{src_tokens[start + 1]}" and "$MERGE_HYPHEN" in label2id:
                tags[start + 1] = "$MERGE_HYPHEN"
                d_tags[start + 1] = 1
    return tags, d_tags


class M2TagDataset(Dataset[dict[str, list[int]]]):
    def __init__(
        self,
        examples: list[tuple[list[str], list[tuple[int, int, str]]]],
        tokenizer: Tokenizer,
        label2id: dict[str, int],
        max_len: int = 80,
    ) -> None:
        self.items: list[dict[str, list[int]]] = []
        keep_id = label2id["$KEEP"]
        for src_tokens, edits in examples:
            tags, d_tags = edits_to_word_tags(src_tokens, edits, label2id)
            enc = tokenizer.encode(["$START", *src_tokens], is_pretokenized=True)
            ids = enc.ids[:max_len]
            mask = enc.attention_mask[:max_len]
            wids = enc.word_ids[:max_len]
            lab_ids: list[int] = []
            det_ids: list[int] = []
            prev: int | None = None
            for wi in wids:
                if wi is None or wi == prev or wi >= len(tags):
                    lab_ids.append(-100)
                    det_ids.append(-100)
                else:
                    lab_ids.append(label2id.get(tags[wi], keep_id))
                    det_ids.append(d_tags[wi])
                prev = wi
            self.items.append({"ids": ids, "mask": mask, "labels": lab_ids, "d_labels": det_ids})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.items[idx]


def collate_fn(pad_id: int) -> Any:
    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_l = max(len(x["ids"]) for x in batch)
        ids, mask, labels, d_labels = [], [], [], []
        for x in batch:
            pad = max_l - len(x["ids"])
            ids.append(x["ids"] + [pad_id] * pad)
            mask.append(x["mask"] + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
            d_labels.append(x["d_labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "d_labels": torch.tensor(d_labels, dtype=torch.long),
        }

    return _collate


def load_scianek(repo_or_dir: str) -> tuple[GecTagger, Tokenizer, dict[str, Any]]:
    path = Path(repo_or_dir)
    snap = path if path.is_dir() else Path(snapshot_download(repo_or_dir))
    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    ec_d = cfg["encoder_config"]
    enc_cfg = AutoConfig.for_model(ec_d["model_type"], **{k: v for k, v in ec_d.items() if k != "model_type"})
    sd = load_file(str(snap / "model.safetensors"))
    for emb_key in ("bert.embeddings.word_embeddings.weight", "bert.embeddings.tok_embeddings.weight"):
        if emb_key in sd:
            enc_cfg.vocab_size = sd[emb_key].shape[0]
            break
    model = GecTagger(
        AutoModel.from_config(enc_cfg),
        sd["label_proj_layer.weight"].shape[0],
        sd["d_proj_layer.weight"].shape[0],
    )
    model.load_state_dict(sd, strict=False)
    tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
    tok.no_padding()
    return model, tok, cfg


def export_onnx_int8(
    model: GecTagger,
    cfg: dict[str, Any],
    snap_tok_path: Path,
    out_dir: Path,
    *,
    weight_type: str,
    per_channel: bool,
    reduce_range: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_labels = model.label_proj_layer.out_features
    id2l = cfg["id2label"]
    labels = [id2l[str(i)] for i in range(n_labels)]
    (out_dir / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "keep_label_index": labels.index("$KEEP"),
                "detect_incorrect_index": 1,
                "start_token": "$START",
                "prepend_start": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tok_data = json.loads(snap_tok_path.read_text(encoding="utf-8"))
    tok_data["padding"] = None
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_data), encoding="utf-8")

    fp32 = out_dir / "model.fp32.onnx"
    int8 = out_dir / "model.int8.onnx"
    model.eval().cpu()
    torch.onnx.export(
        model,
        (torch.randint(0, 1000, (1, 16), dtype=torch.long), torch.ones((1, 16), dtype=torch.long)),
        str(fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits_labels", "logits_d"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits_labels": {0: "batch_size", 1: "seq_len"},
            "logits_d": {0: "batch_size", 1: "seq_len"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_model(
        str(fp32),
        str(int8),
        weight_type=weight_type,
        per_channel=per_channel,
        reduce_range=reduce_range,
    )
    fp32.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 GPU fine-tuning for scianek/gec-* taggers.")
    parser.add_argument("--base-model", default="scianek/gec-roberta-base")
    parser.add_argument("--train-m2", action="append", required=True, help="Repeatable M2 train file")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--max-len", type=int, default=80)
    parser.add_argument("--keep-weight", type=float, default=0.5, help="Loss weight on $KEEP class")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--d-loss-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--weight-type", choices=("quint8", "qint8"), default="quint8")
    parser.add_argument("--no-per-channel", action="store_true")
    parser.add_argument("--reduce-range", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tok, cfg = load_scianek(args.base_model)
    model.to(device)
    n_labels = model.label_proj_layer.out_features
    id2l = cfg["id2label"]
    label2id = {id2l[str(i)]: i for i in range(n_labels)}
    keep_id = label2id["$KEEP"]

    examples = []
    for m2 in args.train_m2:
        examples.extend(parse_m2_examples(Path(m2)))
    random.shuffle(examples)
    ds = M2TagDataset(examples, tok, label2id, max_len=args.max_len)
    pad_id = tok.token_to_id("<pad>") or tok.token_to_id("[PAD]") or 0
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn(pad_id))

    class_weights = torch.ones(n_labels, device=device)
    class_weights[keep_id] = args.keep_weight
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, args.epochs * len(loader))
    warmup = max(1, int(0.1 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_dtype = torch.bfloat16 if args.bf16 and device.type == "cuda" else None

    print(f"Stage-2 training {args.base_model} on {len(ds)} examples ({device}, epochs={args.epochs})")
    model.train()
    for epoch in range(1, args.epochs + 1):
        running = 0.0
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            d_labels = batch["d_labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                ll, ld = model(ids, mask)
                loss_l = F.cross_entropy(
                    ll.view(-1, n_labels),
                    labels.view(-1),
                    weight=class_weights,
                    ignore_index=-100,
                    label_smoothing=args.label_smoothing,
                )
                loss_d = F.cross_entropy(ld.view(-1, 2), d_labels.view(-1), ignore_index=-100)
                loss = loss_l + args.d_loss_weight * loss_d
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += float(loss.detach())
        print(f"  epoch {epoch}/{args.epochs}: mean_loss={running / max(1, len(loader)):.4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.cpu() for k, v in model.state_dict().items()}, str(args.out_dir / "model.safetensors"))
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tok.save(str(args.out_dir / "tokenizer.json"))
    if args.export_onnx:
        export_onnx_int8(
            model,
            cfg,
            args.out_dir / "tokenizer.json",
            args.out_dir / "onnx",
            weight_type=args.weight_type,
            per_channel=not args.no_per_channel,
            reduce_range=args.reduce_range,
        )
        print(f"exported quantized ONNX bundle to {args.out_dir / 'onnx'}")


if __name__ == "__main__":
    main()
