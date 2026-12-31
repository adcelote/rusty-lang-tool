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
import gc
import json
import math
import random
import shutil
import time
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

from .kd_utils import (
    ModelEma,
    copy_clean_state,
    d_head_kd_loss,
    dense_kd_weights,
    disable_qat,
    dkd_loss_from_probs,
    enable_qat,
    kl_loss_from_probs,
    reconstruct_sparse_probs,
    sparse_kl_loss_from_topk,
    topk_keep_weights,
)
from .paths import BEA_URL
from .quantize import quantize_matmul_nbits_4bit, quantize_model, quantize_w8a32


class GecTagger(nn.Module):
    """Exact wrapper matching `scianek/gec-*` and `gotutiyan/gector-*-5k` safetensors checkpoints."""

    def __init__(self, encoder: nn.Module, n_labels: int, n_d: int = 2) -> None:
        super().__init__()
        self.bert = encoder
        hidden = getattr(encoder.config, "hidden_size", None) or encoder.config.d_model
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


def load_clean_examples(jsonl_path: Path) -> list[tuple[list[str], list[tuple[int, int, str]]]]:
    """Load clean (error-free) sentences from JSONL (`{"text": ...}` or `{"src": ...}`)."""
    out: list[tuple[list[str], list[tuple[int, int, str]]]] = []
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        text = obj.get("text") or obj.get("src") or ""
        toks = text.split()
        if toks:
            out.append((toks, []))
    return out


def subsample_error_free(
    examples: list[tuple[list[str], list[tuple[int, int, str]]]],
    max_error_free_frac: float,
    seed: int = 42,
) -> tuple[list[tuple[list[str], list[tuple[int, int, str]]]], int, int]:
    """Subsample error-free sentences so they represent at most `max_error_free_frac` of examples.

    Matches `scianek`'s training balance (e.g. `0.1`–`0.25`) instead of letting clean sentences
    dominate gradient updates. Preserves deterministic ordering for offline KD caches.
    """
    errorful = [ex for ex in examples if ex[1]]
    clean = [ex for ex in examples if not ex[1]]
    if max_error_free_frac >= 1.0 or not clean or not errorful:
        return examples, len(errorful), len(clean)
    if max_error_free_frac <= 0.0:
        return errorful, len(errorful), 0
    max_clean = int(len(errorful) * max_error_free_frac / (1.0 - max_error_free_frac))
    if len(clean) <= max_clean:
        return examples, len(errorful), len(clean)
    rng = random.Random(seed)
    kept_idx = set(rng.sample(range(len(clean)), max_clean))
    out: list[tuple[list[str], list[tuple[int, int, str]]]] = []
    clean_ptr = 0
    for ex in examples:
        if ex[1]:
            out.append(ex)
        elif clean_ptr in kept_idx:
            out.append(ex)
            clean_ptr += 1
        else:
            clean_ptr += 1
    return out, len(errorful), len(kept_idx)


def parse_verb_reverse_dict(path: Path | None) -> dict[tuple[str, str], str]:
    """Build `(from_word, to_word) -> "$TRANSFORM_VERB_{tags}"` from `verb-form-vocab.txt`."""
    rev: dict[tuple[str, str], str] = {}
    if path is None or not path.exists():
        return rev
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        words, tags = line.split(":", 1)
        if "_" not in words:
            continue
        src, dst = words.split("_", 1)
        rev.setdefault((src, dst), f"$TRANSFORM_VERB_{tags.strip()}")
    return rev


def recommended_quant_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    """Pick verified rten-friendly dynamic quantization flags from backbone metadata."""
    enc = cfg.get("encoder_config", {})
    mtype = str(enc.get("model_type", "") or cfg.get("model_id", "")).lower()
    hidden = int(enc.get("hidden_size", 0) or enc.get("d_model", 0) or 0)
    if "distilbert" in mtype:
        return {"weight_type": "qint8", "per_channel": False, "reduce_range": True}
    if "modernbert" in mtype or "electra" in mtype or "large" in mtype or hidden >= 1024:
        return {"weight_type": "qint8", "per_channel": True, "reduce_range": True}
    return {"weight_type": "quint8", "per_channel": True, "reduce_range": False}


def build_label_remap(
    teacher_cfg: dict[str, Any],
    student_label2id: dict[str, int],
    n_out: int | None = None,
) -> list[int]:
    """Map teacher label indices onto student's canonical tag order (`-1` if absent)."""
    t_id2l = teacher_cfg["id2label"]
    n_t = min(len(t_id2l), n_out) if n_out is not None else len(t_id2l)
    return [student_label2id.get(t_id2l[str(i)], -1) for i in range(n_t)]


def infer_tag(
    src_tok: str,
    repl: str,
    label2id: dict[str, int],
    verb_rev: dict[tuple[str, str], str] | None = None,
) -> str | None:
    """Map a single-token gold edit to the closest tag inside the checkpoint's vocabulary."""
    if not repl:
        return "$DELETE" if "$DELETE" in label2id else None
    if repl == src_tok:
        return None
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
        if (
            len(src_tok) > 1
            and repl == src_tok[0] + src_tok[1:].capitalize()
            and "$TRANSFORM_CASE_CAPITAL_1" in label2id
        ):
            return "$TRANSFORM_CASE_CAPITAL_1"
    if repl == f"{src_tok}s" and "$TRANSFORM_AGREEMENT_PLURAL" in label2id:
        return "$TRANSFORM_AGREEMENT_PLURAL"
    if src_tok == f"{repl}s" and "$TRANSFORM_AGREEMENT_SINGULAR" in label2id:
        return "$TRANSFORM_AGREEMENT_SINGULAR"
    if (
        "-" in src_tok
        and repl == src_tok.replace("-", " ")
        and "$TRANSFORM_SPLIT_HYPHEN" in label2id
    ):
        return "$TRANSFORM_SPLIT_HYPHEN"
    if verb_rev is not None:
        vtag = verb_rev.get((src_tok, repl))
        if vtag is not None and vtag in label2id:
            return vtag
    return None


def edits_to_word_tags(
    src_tokens: list[str],
    edits: list[tuple[int, int, str]],
    label2id: dict[str, int],
    verb_rev: dict[tuple[str, str], str] | None = None,
) -> tuple[list[str | None], list[int]]:
    """Convert M2 edits to word-level tags (`None` = ignore/`-100`) and binary d-tags (`-1` = ignore).

    Decomposes single-pass-representable multi-token edits (multi-delete, 1-to-2 prefix/suffix
    insertions, equal-length multi-span replacements, merges) and masks any remaining unmappable
    edit tokens with `None` / `-1` so the model is never trained to output `$KEEP` on real errors.
    """
    words = ["$START", *src_tokens]
    tags: list[str | None] = ["$KEEP"] * len(words)
    d_tags: list[int] = [0] * len(words)

    def _mask_if_keep(pos: int) -> None:
        if 0 <= pos < len(words) and tags[pos] == "$KEEP":
            tags[pos] = None
            d_tags[pos] = -1

    for start, end, repl in edits:
        if start == end:
            if not repl:
                continue
            app_tag = f"$APPEND_{repl}"
            if app_tag in label2id and start < len(words):
                tags[start] = app_tag
                d_tags[start] = 1
            else:
                _mask_if_keep(start)
        elif end - start == 1 and start + 1 < len(words):
            src_tok = src_tokens[start]
            if repl == src_tok:
                continue
            if " " in repl:
                r_toks = repl.split()
                if (
                    len(r_toks) == 2
                    and r_toks[0] == src_tok
                    and f"$APPEND_{r_toks[1]}" in label2id
                ):
                    tags[start + 1] = f"$APPEND_{r_toks[1]}"
                    d_tags[start + 1] = 1
                elif (
                    len(r_toks) == 2
                    and r_toks[1] == src_tok
                    and f"$APPEND_{r_toks[0]}" in label2id
                    and tags[start] == "$KEEP"
                ):
                    tags[start] = f"$APPEND_{r_toks[0]}"
                    d_tags[start] = 1
                else:
                    _mask_if_keep(start + 1)
                continue
            tag = infer_tag(src_tok, repl, label2id, verb_rev)
            if tag is not None:
                tags[start + 1] = tag
                d_tags[start + 1] = 1
            else:
                _mask_if_keep(start + 1)
        elif end - start >= 2 and start + 1 < len(words):
            hi = min(end, len(src_tokens))
            if not repl:
                for k in range(start, hi):
                    if "$DELETE" in label2id:
                        tags[k + 1] = "$DELETE"
                        d_tags[k + 1] = 1
                    else:
                        _mask_if_keep(k + 1)
                continue
            if end - start == 2 and start + 2 < len(words):
                if repl == src_tokens[start] + src_tokens[start + 1] and "$MERGE_SPACE" in label2id:
                    tags[start + 1] = "$MERGE_SPACE"
                    d_tags[start + 1] = 1
                    continue
                if repl == f"{src_tokens[start]}-{src_tokens[start + 1]}" and "$MERGE_HYPHEN" in label2id:
                    tags[start + 1] = "$MERGE_HYPHEN"
                    d_tags[start + 1] = 1
                    continue
            r_toks = repl.split()
            if len(r_toks) == hi - start:
                for i in range(hi - start):
                    if r_toks[i] == src_tokens[start + i]:
                        continue
                    tag = infer_tag(src_tokens[start + i], r_toks[i], label2id, verb_rev)
                    if tag is not None:
                        tags[start + i + 1] = tag
                        d_tags[start + i + 1] = 1
                    else:
                        _mask_if_keep(start + i + 1)
            else:
                for k in range(start, hi):
                    _mask_if_keep(k + 1)
    return tags, d_tags


def get_pad_id(tokenizer: Tokenizer) -> int:
    """Return tokenizer pad token ID without conflating valid ID `0` with missing."""
    for tok in ("<pad>", "[PAD]"):
        tid = tokenizer.token_to_id(tok)
        if tid is not None:
            return int(tid)
    return 0


def tokenizers_match(tok_a: Tokenizer, tok_b: Tokenizer) -> bool:
    """Check whether two `tokenizers.Tokenizer` instances share the exact same serialized spec."""
    return tok_a.to_str() == tok_b.to_str()


def first_subword_word_indices(word_ids: list[int | None], n_words: int) -> list[int]:
    """Return `word_id` at the first subword of each word in `[0, n_words)`, else `-1`."""
    out: list[int] = []
    prev: int | None = None
    for wi in word_ids:
        if wi is None or wi == prev or wi >= n_words:
            out.append(-1)
        else:
            out.append(wi)
        prev = wi
    return out


class M2TagDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        examples: list[tuple[list[str], list[tuple[int, int, str]]]],
        tokenizer: Tokenizer,
        label2id: dict[str, int],
        max_len: int = 80,
        verb_rev: dict[tuple[str, str], str] | None = None,
        teacher_tokenizers: list[tuple[int, Tokenizer]] | None = None,
        teacher_max_len: int | None = None,
        kd_only_flags: list[bool] | None = None,
        kd_on_unmappable: bool = True,
    ) -> None:
        self.items: list[dict[str, Any]] = []
        self.mapped_edits = 0
        self.masked_tokens = 0
        self.keep_tokens = 0
        self.kd_only_examples = 0
        keep_id = label2id["$KEEP"]
        t_max_len = teacher_max_len if teacher_max_len is not None else max_len
        t_toks = teacher_tokenizers or []
        for ex_idx, (src_tokens, edits) in enumerate(examples):
            is_kd_only = bool(kd_only_flags[ex_idx]) if kd_only_flags is not None else False
            words = ["$START", *src_tokens]
            enc = tokenizer.encode(words, is_pretokenized=True)
            ids = enc.ids[:max_len]
            mask = enc.attention_mask[:max_len]
            wids = first_subword_word_indices(enc.word_ids[:max_len], len(words))
            lab_ids: list[int] = []
            det_ids: list[int] = []
            kd_mask: list[int] = []
            if is_kd_only:
                self.kd_only_examples += 1
                for wi in wids:
                    lab_ids.append(-100)
                    det_ids.append(-100)
                    kd_mask.append(1 if wi >= 0 else 0)
            else:
                tags, d_tags = edits_to_word_tags(src_tokens, edits, label2id, verb_rev)
                for wi in wids:
                    if wi < 0:
                        lab_ids.append(-100)
                        det_ids.append(-100)
                        kd_mask.append(0)
                    elif tags[wi] is None or d_tags[wi] < 0:
                        if tags[wi] is None:
                            self.masked_tokens += 1
                        lab_ids.append(-100)
                        det_ids.append(-100)
                        kd_mask.append(1 if kd_on_unmappable else 0)
                    else:
                        tag_str = tags[wi]
                        assert tag_str is not None
                        if tag_str == "$KEEP":
                            self.keep_tokens += 1
                        else:
                            self.mapped_edits += 1
                        lab_ids.append(label2id.get(tag_str, keep_id))
                        det_ids.append(d_tags[wi])
                        kd_mask.append(1)
            item: dict[str, Any] = {
                "ex_idx": ex_idx,
                "ids": ids,
                "mask": mask,
                "labels": lab_ids,
                "d_labels": det_ids,
                "kd_mask": kd_mask,
                "word_idx": wids,
            }
            for t_idx, t_tok in t_toks:
                t_enc = t_tok.encode(words, is_pretokenized=True)
                t_ids = t_enc.ids[:t_max_len]
                t_mask = t_enc.attention_mask[:t_max_len]
                t_widx = first_subword_word_indices(t_enc.word_ids[:t_max_len], len(words))
                item[f"t{t_idx}_ids"] = t_ids
                item[f"t{t_idx}_mask"] = t_mask
                item[f"t{t_idx}_word_idx"] = t_widx
            self.items.append(item)

    def strip_teacher_inputs(self) -> None:
        """Drop teacher token arrays once an offline KD cache has been built."""
        for item in self.items:
            for k in [k for k in item if k.startswith("t") and ("_ids" in k or "_mask" in k or "_word_idx" in k)]:
                del item[k]

    def attach_kd_cache(self, cached_items: list[dict[str, torch.Tensor]]) -> None:
        if len(cached_items) != len(self.items):
            raise ValueError(f"KD cache length {len(cached_items)} != dataset length {len(self.items)}")
        for item, c in zip(self.items, cached_items, strict=True):
            item["kd_topk_idx"] = c["topk_idx"]
            item["kd_topk_probs"] = c["topk_probs"]
            item["kd_d_probs"] = c["d_probs"]
            item["kd_valid"] = c["valid"]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def collate_fn(pad_id: int, teacher_pad_ids: list[tuple[int, int]] | None = None) -> Any:
    t_pads = teacher_pad_ids or []

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_l = max(len(x["ids"]) for x in batch)
        ids, mask, labels, d_labels, kd_mask, word_idx, ex_idx = [], [], [], [], [], [], []
        for x in batch:
            pad = max_l - len(x["ids"])
            ex_idx.append(x["ex_idx"])
            ids.append(x["ids"] + [pad_id] * pad)
            mask.append(x["mask"] + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
            d_labels.append(x["d_labels"] + [-100] * pad)
            if "kd_mask" in x:
                kd_mask.append(x["kd_mask"] + [0] * pad)
            else:
                kd_mask.append([1 if lbl != -100 else 0 for lbl in x["labels"]] + [0] * pad)
            word_idx.append(x["word_idx"] + [-1] * pad)
        out: dict[str, torch.Tensor] = {
            "ex_idx": torch.tensor(ex_idx, dtype=torch.long),
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "d_labels": torch.tensor(d_labels, dtype=torch.long),
            "kd_mask": torch.tensor(kd_mask, dtype=torch.float32),
            "word_idx": torch.tensor(word_idx, dtype=torch.long),
        }
        if "kd_topk_idx" in batch[0]:
            k = batch[0]["kd_topk_idx"].shape[1]
            b = len(batch)
            topk_idx = torch.zeros((b, max_l, k), dtype=torch.int16)
            topk_probs = torch.zeros((b, max_l, k), dtype=torch.float16)
            d_probs = torch.zeros((b, max_l, 2), dtype=torch.float16)
            valid = torch.zeros((b, max_l, 1), dtype=torch.float32)
            for i, x in enumerate(batch):
                ln = x["kd_topk_idx"].shape[0]
                topk_idx[i, :ln] = x["kd_topk_idx"]
                topk_probs[i, :ln] = x["kd_topk_probs"]
                d_probs[i, :ln] = x["kd_d_probs"]
                valid[i, :ln, 0] = x["kd_valid"].float()
            out["kd_topk_idx"] = topk_idx
            out["kd_topk_probs"] = topk_probs
            out["kd_d_probs"] = d_probs
            out["kd_valid"] = valid
        for t_idx, t_pad in t_pads:
            k_ids, k_mask, k_widx = f"t{t_idx}_ids", f"t{t_idx}_mask", f"t{t_idx}_word_idx"
            if k_ids not in batch[0]:
                continue
            t_max_l = max(len(x[k_ids]) for x in batch)
            t_ids, t_mask, t_widx = [], [], []
            for x in batch:
                pad = t_max_l - len(x[k_ids])
                t_ids.append(x[k_ids] + [t_pad] * pad)
                t_mask.append(x[k_mask] + [0] * pad)
                t_widx.append(x[k_widx] + [-1] * pad)
            out[k_ids] = torch.tensor(t_ids, dtype=torch.long)
            out[k_mask] = torch.tensor(t_mask, dtype=torch.long)
            out[k_widx] = torch.tensor(t_widx, dtype=torch.long)
        return out

    return _collate


def load_scianek(repo_or_dir: str) -> tuple[GecTagger, Tokenizer, dict[str, Any]]:
    """Load a `scianek/gec-*` or `gotutiyan/gector-*-5k` checkpoint (local dir or HF repo)."""
    path = Path(repo_or_dir)
    snap = (
        path
        if path.is_dir()
        else Path(snapshot_download(repo_or_dir, ignore_patterns=["pytorch_model.bin"]))
    )
    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    if "encoder_config" in cfg:
        ec_d = cfg["encoder_config"]
        enc_cfg = AutoConfig.for_model(
            ec_d["model_type"], **{k: v for k, v in ec_d.items() if k != "model_type"}
        )
    elif "model_id" in cfg:
        enc_cfg = AutoConfig.from_pretrained(cfg["model_id"])
    else:
        raise ValueError(f"Unsupported GEC tagger config in {repo_or_dir}: expected 'encoder_config' or 'model_id'")
    sd = load_file(str(snap / "model.safetensors"))
    for emb_key in (
        "bert.embeddings.word_embeddings.weight",
        "bert.embeddings.tok_embeddings.weight",
        "bert.word_embedding.weight",
    ):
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
    tok.no_truncation()
    return model, tok, cfg


def export_onnx_int8(
    model: GecTagger,
    cfg: dict[str, Any],
    snap_tok_path: Path,
    out_dir: Path,
    *,
    export_mode: str = "int8",
    block_size: int = 32,
    weight_type: str = "quint8",
    per_channel: bool = True,
    reduce_range: bool = False,
    keep_fp32_heads: bool = False,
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
    out_onnx = out_dir / "model.int8.onnx"
    model.eval().cpu()
    dummy_hi = min(1000, int(getattr(model.bert.config, "vocab_size", 1000)))
    torch.onnx.export(
        model,
        (torch.randint(0, max(1, dummy_hi), (1, 16), dtype=torch.long), torch.ones((1, 16), dtype=torch.long)),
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
    if export_mode == "fp32":
        fp32.replace(out_onnx)
        return
    if export_mode == "w8a32":
        exclude = ("/label_proj_layer/MatMul",) if keep_fp32_heads else ()
        quantize_w8a32(str(fp32), str(out_onnx), exclude_nodes=exclude)
    elif export_mode == "matmul-nbits-4":
        exclude = ("/label_proj_layer/MatMul",) if keep_fp32_heads else ()
        quantize_matmul_nbits_4bit(str(fp32), str(out_onnx), block_size=block_size, exclude_nodes=exclude)
    else:
        quantize_model(
            str(fp32),
            str(out_onnx),
            weight_type=weight_type,
            per_channel=per_channel,
            reduce_range=reduce_range,
            quantize_remaining_heads=not keep_fp32_heads,
        )
    fp32.unlink()


@torch.no_grad()
def evaluate_token_f05(
    model: GecTagger,
    loader: DataLoader[dict[str, torch.Tensor]],
    keep_id: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[float, float, float]:
    """Fast token-level edit P / R / F0.5 for checkpoint selection during Stage-2 training."""
    model.eval()
    tp = fp = fn = 0
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        gold = batch["labels"].to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            ll, _ = model(ids, mask)
        preds = ll.argmax(dim=-1)
        valid = gold != -100
        g = gold[valid]
        p = preds[valid]
        g_edit = g != keep_id
        p_edit = p != keep_id
        tp += int((g_edit & p_edit & (g == p)).sum())
        fp += int((p_edit & (g != p)).sum())
        fn += int((g_edit & (g != p)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f05 = (1.25 * prec * rec) / (0.25 * prec + rec) if (prec + rec) > 0 else 0.0
    model.train()
    return prec, rec, f05


def align_teacher_probs_by_word(
    t_probs: torch.Tensor,
    t_word_idx: torch.Tensor,
    s_word_idx: torch.Tensor,
    remap_idx: torch.Tensor,
    n_labels: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align teacher `[B, T_t, n_t]` probabilities onto student `[B, T_s, n_labels]` word starts.

    Returns `(aligned_probs, covered_mask)` where `covered_mask` is `[B, T_s, 1]` (`1.0` when the
    teacher saw that word, `0.0` if truncated or non-word-start).
    """
    b, t_s = s_word_idx.shape
    device = t_probs.device
    aligned = torch.zeros((b, t_s, n_labels), device=device, dtype=torch.float32)
    covered = torch.zeros((b, t_s, 1), device=device, dtype=torch.float32)

    s_max = int(s_word_idx.max().item()) if s_word_idx.numel() > 0 else -1
    t_max = int(t_word_idx.max().item()) if t_word_idx.numel() > 0 else -1
    max_w = max(s_max, t_max) + 1
    if max_w <= 0:
        return aligned, covered

    word_to_tpos = torch.full((b, max_w), -1, dtype=torch.long, device=device)
    tb, tt = torch.nonzero(t_word_idx >= 0, as_tuple=True)
    if tb.numel() == 0:
        return aligned, covered
    word_to_tpos[tb, t_word_idx[tb, tt]] = tt

    sb, st = torch.nonzero(s_word_idx >= 0, as_tuple=True)
    if sb.numel() == 0:
        return aligned, covered
    tp = word_to_tpos[sb, s_word_idx[sb, st]]
    keep = tp >= 0
    if not bool(keep.any()):
        return aligned, covered
    sb, st, tp = sb[keep], st[keep], tp[keep]

    gathered = t_probs[sb, tp]  # [N, n_t]
    valid_lbl = remap_idx >= 0
    if bool(valid_lbl.all()):
        remapped = torch.zeros((gathered.shape[0], n_labels), device=device, dtype=torch.float32)
        remapped.index_add_(1, remap_idx, gathered)
    else:
        src_idx = torch.nonzero(valid_lbl, as_tuple=False).squeeze(-1)
        dst_idx = remap_idx[src_idx]
        remapped = torch.zeros((gathered.shape[0], n_labels), device=device, dtype=torch.float32)
        remapped.index_add_(1, dst_idx, gathered.index_select(1, src_idx))

    aligned[sb, st] = remapped
    covered[sb, st, 0] = 1.0
    return aligned, covered


@torch.no_grad()
def _single_teacher_aligned_probs(
    t_model: GecTagger,
    remap_idx: torch.Tensor,
    same_tok: bool,
    ids: torch.Tensor,
    mask: torch.Tensor,
    s_word_idx: torch.Tensor,
    t_ids: torch.Tensor | None,
    t_mask: torch.Tensor | None,
    t_word_idx: torch.Tensor | None,
    device: torch.device,
    n_labels: int,
    temp: float,
    amp_dtype: torch.dtype | None,
    *,
    min_mapped_mass: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Run one teacher on a batch, align to student word starts, and filter non-finite / OOV tokens.

    Returns `(probs [B,T_s,C], d_probs [B,T_s,2], valid [B,T_s,1], nonfinite_n, oov_abstain_n)`.
    When a teacher uses a partially overlapping vocabulary (e.g. `gotutiyan` 3,802/5,001 -> `scianek`),
    tokens with `< min_mapped_mass` inside the student vocabulary abstain cleanly instead of inflating
    `$KEEP` or residual tail mass; covered tokens are renormalized to sum to 1.0.
    """
    b, t_s = ids.shape
    s_word_valid = (s_word_idx >= 0).unsqueeze(-1).float()
    d_remap = torch.tensor([0, 1], dtype=torch.long, device=device)

    if same_tok:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            t_logits, t_d_logits = t_model(ids, mask)
        t_probs = F.softmax(t_logits.float() / temp, dim=-1)
        t_d_probs = F.softmax(t_d_logits.float() / temp, dim=-1)
        fin = torch.isfinite(t_probs).all(dim=-1, keepdim=True) & torch.isfinite(t_d_probs).all(
            dim=-1, keepdim=True
        )
        nonfin_n = int(((~fin) & (s_word_valid > 0.5)).sum().item())
        t_probs = torch.nan_to_num(t_probs, nan=0.0, posinf=0.0, neginf=0.0)
        t_d_probs = torch.nan_to_num(t_d_probs, nan=0.0, posinf=0.0, neginf=0.0)
        base_cov = s_word_valid * fin.float()
        t_probs = t_probs * base_cov
        t_d_probs = t_d_probs * base_cov
        aligned = torch.zeros((b, t_s, n_labels), device=device, dtype=torch.float32)
        valid_lbl = remap_idx >= 0
        if bool(valid_lbl.all()):
            aligned.index_add_(2, remap_idx, t_probs)
        else:
            src_idx = torch.nonzero(valid_lbl, as_tuple=False).squeeze(-1)
            dst_idx = remap_idx[src_idx]
            aligned.index_add_(2, dst_idx, t_probs.index_select(2, src_idx))
        d_aligned = t_d_probs
    else:
        assert t_ids is not None and t_mask is not None and t_word_idx is not None
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            t_logits, t_d_logits = t_model(t_ids, t_mask)
        t_probs = F.softmax(t_logits.float() / temp, dim=-1)
        t_d_probs = F.softmax(t_d_logits.float() / temp, dim=-1)
        fin = torch.isfinite(t_probs).all(dim=-1, keepdim=True) & torch.isfinite(t_d_probs).all(
            dim=-1, keepdim=True
        )
        t_wvalid = (t_word_idx >= 0).unsqueeze(-1)
        nonfin_n = int(((~fin) & t_wvalid).sum().item())
        t_probs = torch.nan_to_num(t_probs, nan=0.0, posinf=0.0, neginf=0.0) * fin.float()
        t_d_probs = torch.nan_to_num(t_d_probs, nan=0.0, posinf=0.0, neginf=0.0) * fin.float()
        aligned, covered = align_teacher_probs_by_word(
            t_probs, t_word_idx, s_word_idx, remap_idx, n_labels
        )
        d_aligned, _ = align_teacher_probs_by_word(t_d_probs, t_word_idx, s_word_idx, d_remap, 2)
        fin_s, _ = align_teacher_probs_by_word(
            fin.float(), t_word_idx, s_word_idx, torch.tensor([0], dtype=torch.long, device=device), 1
        )
        base_cov = covered * (fin_s > 0.5).float()

    mapped_mass = aligned.sum(dim=-1, keepdim=True)
    ok_mass = mapped_mass >= min_mapped_mass
    oov_n = int(((base_cov > 0.5) & (~ok_mass)).sum().item())
    tok_cov = base_cov * ok_mass.float()
    aligned = (aligned / mapped_mass.clamp_min(1e-6)) * tok_cov
    d_aligned = d_aligned * tok_cov
    return aligned, d_aligned, tok_cov, nonfin_n, oov_n


@torch.no_grad()
def teacher_soft_probs(
    teachers: list[tuple[int, GecTagger, torch.Tensor, float, bool]],
    batch: dict[str, torch.Tensor],
    device: torch.device,
    n_labels: int,
    temp: float,
    amp_dtype: torch.dtype | None,
    nonfinite_counts: dict[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute weighted, label-remapped teacher label + detect probabilities.

    Supports mixed same-tokenizer (fast shared-`input_ids` path) and cross-tokenizer (word-aligned)
    ensembles. Returns `(label_probs [B,T,C], d_probs [B,T,2], valid_mask [B,T,1])`.
    """
    ids = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    s_word_idx = batch["word_idx"].to(device)
    b, t_s = ids.shape
    acc = torch.zeros((b, t_s, n_labels), device=device, dtype=torch.float32)
    d_acc = torch.zeros((b, t_s, 2), device=device, dtype=torch.float32)
    w_acc = torch.zeros((b, t_s, 1), device=device, dtype=torch.float32)

    for t_idx, t_model, remap_idx, weight, same_tok in teachers:
        t_ids = None if same_tok else batch[f"t{t_idx}_ids"].to(device)
        t_mask = None if same_tok else batch[f"t{t_idx}_mask"].to(device)
        t_word_idx = None if same_tok else batch[f"t{t_idx}_word_idx"].to(device)
        aligned, d_aligned, tok_cov, nonfin_n, _ = _single_teacher_aligned_probs(
            t_model,
            remap_idx,
            same_tok,
            ids,
            mask,
            s_word_idx,
            t_ids,
            t_mask,
            t_word_idx,
            device,
            n_labels,
            temp,
            amp_dtype,
        )
        if nonfinite_counts is not None:
            nonfinite_counts[t_idx] = nonfinite_counts.get(t_idx, 0) + nonfin_n
        acc.add_(aligned * weight)
        d_acc.add_(d_aligned * weight)
        w_acc.add_(tok_cov * weight)

    denom = w_acc.clamp_min(1e-6)
    return acc / denom, d_acc / denom, (w_acc > 0).float()


def _fmt_eta(seconds: float) -> str:
    """Format duration in seconds as `MM:SS` or `H:MM:SS`."""
    secs = max(0, int(round(seconds)))
    hours, rem = divmod(secs, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _vram_suffix(device: torch.device) -> str:
    """Return a compact allocated/peak CUDA memory string in GiB (empty on CPU)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return ""
    alloc = torch.cuda.memory_allocated(device) / (1024 ** 3)
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    return f" | vram {alloc:.2f}/{peak:.2f} GiB"


def validate_input_paths(args: argparse.Namespace) -> None:
    """Fail fast before downloading Hugging Face checkpoints if required input files are missing."""
    missing: list[tuple[str, Path]] = []
    for m2 in args.train_m2:
        p = Path(m2)
        if not p.is_file():
            missing.append(("--train-m2", p))
    if args.dev_m2 is not None and not args.dev_m2.is_file():
        missing.append(("--dev-m2", args.dev_m2))
    if args.clean_jsonl is not None and args.clean_ratio > 0.0 and not args.clean_jsonl.is_file():
        missing.append(("--clean-jsonl", args.clean_jsonl))
    for uj in getattr(args, "unlabeled_jsonl", []):
        p = Path(uj)
        if not p.is_file():
            missing.append(("--unlabeled-jsonl", p))
    if args.verb_dict is not None and not args.verb_dict.is_file():
        missing.append(("--verb-dict", args.verb_dict))
    if not missing:
        return
    lines = [
        f"ERROR: missing input file(s) (cwd={Path.cwd()}):",
        *[f"  {flag}: {p} (resolved: {p.resolve()})" for flag, p in missing],
        "",
        "Note: WI+LOCNESS (`ABC.train.gold.bea19.m2`) is not included in this repository.",
        f"Download BEA-2019 / WI+LOCNESS v2.1 (non-commercial research license) from:\n  {BEA_URL}",
        "and extract `wi+locness/m2/*.m2` into `pipeline/data/` (or pass explicit paths).",
    ]
    raise SystemExit("\n".join(lines))


def sanitize_kd_cache_items(items: list[dict[str, torch.Tensor]]) -> tuple[int, float]:
    """Zero out non-finite KD cache entries, disable their `valid` bit, and return `(bad_tokens, mean_mass)`."""
    bad_tokens = 0
    mass_vals: list[float] = []
    for idx, it in enumerate(items):
        tk = it["topk_probs"]
        dp = it["d_probs"]
        val = it["valid"]
        tk_bad = ~torch.isfinite(tk).all(dim=-1)
        dp_bad = ~torch.isfinite(dp).all(dim=-1)
        tok_bad = tk_bad | dp_bad
        if bool(tok_bad.any()):
            bad_tokens += int(tok_bad.sum().item())
            tk = torch.nan_to_num(tk, nan=0.0, posinf=0.0, neginf=0.0)
            dp = torch.nan_to_num(dp, nan=0.0, posinf=0.0, neginf=0.0)
            val = val.clone()
            val[tok_bad] = 0
            it["topk_probs"] = tk
            it["d_probs"] = dp
            it["valid"] = val
        if idx < 200 and bool(val.any()):
            mass_vals.append(float(tk[val.bool()].float().sum(dim=-1).mean().item()))
    mean_mass = sum(mass_vals) / max(1, len(mass_vals))
    return bad_tokens, mean_mass


@torch.no_grad()
def build_offline_kd_cache(
    teachers: list[tuple[int, GecTagger, torch.Tensor, float, bool]],
    ds: M2TagDataset,
    pad_id: int,
    cross_pads: list[tuple[int, int]],
    batch_size: int,
    device: torch.device,
    n_labels: int,
    keep_id: int,
    temp: float,
    topk: int,
    amp_dtype: torch.dtype | None,
    cache_path: Path,
    log_every: int = 50,
) -> list[dict[str, torch.Tensor]]:
    """Run teacher ensemble once over `ds`, save compact top-K int16/fp16 cache to `cache_path`."""
    k = min(topk, n_labels)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn(pad_id, teacher_pad_ids=cross_pads),
    )
    total_batches = len(loader)
    t0 = time.perf_counter()
    cached: list[dict[str, torch.Tensor]] = []
    nonfinite_counts: dict[int, int] = {t[0]: 0 for t in teachers}
    for step, batch in enumerate(loader, start=1):
        probs, d_probs, valid = teacher_soft_probs(
            teachers, batch, device, n_labels, temp, amp_dtype, nonfinite_counts=nonfinite_counts
        )
        tk_vals, tk_idx = torch.topk(probs, k=k, dim=-1)
        b = probs.shape[0]
        for i in range(b):
            ex_i = int(batch["ex_idx"][i].item())
            ln = len(ds.items[ex_i]["ids"])
            cached.append(
                {
                    "topk_idx": tk_idx[i, :ln].to(dtype=torch.int16).cpu(),
                    "topk_probs": tk_vals[i, :ln].to(dtype=torch.float16).cpu(),
                    "d_probs": d_probs[i, :ln].to(dtype=torch.float16).cpu(),
                    "valid": valid[i, :ln, 0].to(dtype=torch.uint8).cpu(),
                }
            )
        if log_every > 0 and (step % log_every == 0 or step == total_batches):
            elapsed = time.perf_counter() - t0
            rate = step / max(1e-6, elapsed)
            eta = (total_batches - step) / max(1e-6, rate)
            pct = 100.0 * step / max(1, total_batches)
            print(
                f"  [cache] {step}/{total_batches} ({pct:.1f}%) | "
                f"{rate:.2f} it/s | elapsed {_fmt_eta(elapsed)} | "
                f"eta {_fmt_eta(eta)}{_vram_suffix(device)}",
                flush=True,
            )
    bad_tokens, mean_mass = sanitize_kd_cache_items(cached)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "n_labels": n_labels,
            "keep_id": keep_id,
            "temp": temp,
            "topk": k,
            "items": cached,
        },
        cache_path,
    )
    per_t = ", ".join(f"t{k_t}={v_t}" for k_t, v_t in sorted(nonfinite_counts.items()))
    print(
        f"saved offline top-{k} KD cache ({len(cached)} examples, "
        f"mean_topk_mass={mean_mass:.3f}, nonfinite_tokens={bad_tokens}, "
        f"per_teacher_nonfinite=[{per_t}]) -> {cache_path}",
        flush=True,
    )
    return cached


@torch.no_grad()
def build_offline_kd_cache_sequential(
    teacher_specs: list[tuple[str, float]],
    examples: list[tuple[list[str], list[tuple[int, int, str]]]],
    ds: M2TagDataset,
    student_tok: Tokenizer,
    label2id: dict[str, int],
    pad_id: int,
    batch_size: int,
    device: torch.device,
    n_labels: int,
    keep_id: int,
    temp: float,
    topk: int,
    amp_dtype: torch.dtype | None,
    cache_path: Path,
    *,
    teacher_max_len: int | None = None,
    log_every: int = 50,
) -> list[dict[str, torch.Tensor]]:
    """Build an offline ensemble KD cache one teacher at a time (peak VRAM = 1 teacher).

    Each teacher runs once in order and merges its top-`M` (`M = max(2*k, 128)`) weighted,
    OOV-safe remapped probabilities into a compact CPU sparse accumulator before being unloaded.
    Supports arbitrarily large ensembles (e.g. 5–7 Large FP32 teachers) in ~2.5 GiB VRAM.
    """
    k = min(topk, n_labels)
    m = min(n_labels, max(2 * k, 128))
    n_ex = len(ds)
    max_s_len = max((len(it["ids"]) for it in ds.items), default=1)
    t_max_len = teacher_max_len if teacher_max_len is not None else max_s_len

    acc_idx: list[torch.Tensor | None] = [None] * n_ex
    acc_val: list[torch.Tensor | None] = [None] * n_ex
    d_acc: list[torch.Tensor] = [torch.zeros((len(it["ids"]), 2), dtype=torch.float32) for it in ds.items]
    w_acc: list[torch.Tensor] = [torch.zeros((len(it["ids"]),), dtype=torch.float32) for it in ds.items]
    merge_buf = torch.zeros((max_s_len, n_labels), dtype=torch.float32)

    nonfinite_counts: dict[int, int] = {}
    oov_counts: dict[int, int] = {}

    for t_i, (t_repo, weight) in enumerate(teacher_specs):
        t_model, t_tok, t_cfg = load_scianek(t_repo)
        t_model.eval().to(device)
        for p in t_model.parameters():
            p.requires_grad_(False)
        n_t_out = t_model.label_proj_layer.out_features
        remap_list = build_label_remap(t_cfg, label2id, n_out=n_t_out)
        overlap = sum(1 for x in remap_list if x >= 0)
        remap = torch.tensor(remap_list, dtype=torch.long, device=device)
        same_tok = tokenizers_match(student_tok, t_tok)
        t_pad_id = get_pad_id(t_tok)
        mode_str = "same-tokenizer fast path" if same_tok else "cross-tokenizer word-aligned"
        print(
            f"[cache teacher {t_i + 1}/{len(teacher_specs)}] {t_repo} "
            f"(weight={weight}, overlap={overlap}/{n_t_out}, {mode_str}, "
            f"fp32={amp_dtype is None}, bs={batch_size})",
            flush=True,
        )

        def _make_collate(
            cur_tok: Tokenizer, cur_pad: int, is_same: bool
        ) -> Any:
            def _col(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
                max_l = max(len(x["ids"]) for x in batch)
                ex_idx, ids, mask, widx = [], [], [], []
                for x in batch:
                    pad = max_l - len(x["ids"])
                    ex_idx.append(x["ex_idx"])
                    ids.append(x["ids"] + [pad_id] * pad)
                    mask.append(x["mask"] + [0] * pad)
                    widx.append(x["word_idx"] + [-1] * pad)
                out: dict[str, torch.Tensor] = {
                    "ex_idx": torch.tensor(ex_idx, dtype=torch.long),
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.tensor(mask, dtype=torch.long),
                    "word_idx": torch.tensor(widx, dtype=torch.long),
                }
                if not is_same:
                    t_ids_l, t_mask_l, t_widx_l = [], [], []
                    for x in batch:
                        words = ["$START", *examples[x["ex_idx"]][0]]
                        t_enc = cur_tok.encode(words, is_pretokenized=True)
                        t_ids_l.append(t_enc.ids[:t_max_len])
                        t_mask_l.append(t_enc.attention_mask[:t_max_len])
                        t_widx_l.append(first_subword_word_indices(t_enc.word_ids[:t_max_len], len(words)))
                    t_max_b = max(len(v) for v in t_ids_l)
                    for i_b in range(len(t_ids_l)):
                        p_b = t_max_b - len(t_ids_l[i_b])
                        t_ids_l[i_b] = t_ids_l[i_b] + [cur_pad] * p_b
                        t_mask_l[i_b] = t_mask_l[i_b] + [0] * p_b
                        t_widx_l[i_b] = t_widx_l[i_b] + [-1] * p_b
                    out["t_ids"] = torch.tensor(t_ids_l, dtype=torch.long)
                    out["t_mask"] = torch.tensor(t_mask_l, dtype=torch.long)
                    out["t_word_idx"] = torch.tensor(t_widx_l, dtype=torch.long)
                return out

            return _col

        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=_make_collate(t_tok, t_pad_id, same_tok),
        )
        total_batches = len(loader)
        t0 = time.perf_counter()
        t_nonfin = 0
        t_oov = 0
        for step, batch in enumerate(loader, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            s_widx = batch["word_idx"].to(device)
            t_ids = None if same_tok else batch["t_ids"].to(device)
            t_mask = None if same_tok else batch["t_mask"].to(device)
            t_widx = None if same_tok else batch["t_word_idx"].to(device)

            aligned, d_aligned, tok_cov, nf_n, oov_n = _single_teacher_aligned_probs(
                t_model,
                remap,
                same_tok,
                ids,
                mask,
                s_widx,
                t_ids,
                t_mask,
                t_widx,
                device,
                n_labels,
                temp,
                amp_dtype,
            )
            t_nonfin += nf_n
            t_oov += oov_n
            tk_vals, tk_idx = torch.topk(aligned, k=m, dim=-1)
            tk_vals_cpu = (tk_vals * weight).cpu()
            tk_idx_cpu = tk_idx.to(dtype=torch.int16).cpu()
            d_cpu = (d_aligned * weight).cpu()
            w_cpu = (tok_cov[..., 0] * weight).cpu()

            b = ids.shape[0]
            for i in range(b):
                ex_i = int(batch["ex_idx"][i].item())
                ln = len(ds.items[ex_i]["ids"])
                d_acc[ex_i].add_(d_cpu[i, :ln])
                w_acc[ex_i].add_(w_cpu[i, :ln])
                cur_i = tk_idx_cpu[i, :ln]
                cur_v = tk_vals_cpu[i, :ln]
                prev_i = acc_idx[ex_i]
                prev_v = acc_val[ex_i]
                if prev_i is None or prev_v is None:
                    acc_idx[ex_i] = cur_i.clone()
                    acc_val[ex_i] = cur_v.to(dtype=torch.float16).clone()
                else:
                    buf = merge_buf[:ln]
                    buf.zero_()
                    buf.scatter_add_(1, prev_i.long(), prev_v.float())
                    buf.scatter_add_(1, cur_i.long(), cur_v)
                    mv, mi = torch.topk(buf, k=m, dim=-1)
                    acc_idx[ex_i] = mi.to(dtype=torch.int16)
                    acc_val[ex_i] = mv.to(dtype=torch.float16)

            if log_every > 0 and (step % log_every == 0 or step == total_batches):
                elapsed = time.perf_counter() - t0
                rate = step / max(1e-6, elapsed)
                eta = (total_batches - step) / max(1e-6, rate)
                pct = 100.0 * step / max(1, total_batches)
                print(
                    f"  [cache t{t_i + 1}/{len(teacher_specs)}] {step}/{total_batches} ({pct:.1f}%) | "
                    f"{rate:.2f} it/s | elapsed {_fmt_eta(elapsed)} | "
                    f"eta {_fmt_eta(eta)}{_vram_suffix(device)}",
                    flush=True,
                )

        nonfinite_counts[t_i] = t_nonfin
        oov_counts[t_i] = t_oov
        print(
            f"  finished teacher {t_i + 1}/{len(teacher_specs)} ({t_repo}): "
            f"nonfinite={t_nonfin}, oov_abstained={t_oov}",
            flush=True,
        )
        del t_model, remap
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cached: list[dict[str, torch.Tensor]] = []
    for ex_i in range(n_ex):
        w = w_acc[ex_i]
        valid = (w > 0).to(dtype=torch.uint8)
        denom = w.clamp_min(1e-6).unsqueeze(-1)
        ai = acc_idx[ex_i]
        av = acc_val[ex_i]
        assert ai is not None and av is not None
        tk_i = ai[:, :k].contiguous()
        tk_v = (av[:, :k].float() / denom).to(dtype=torch.float16).contiguous()
        dp = (d_acc[ex_i] / denom).to(dtype=torch.float16).contiguous()
        cached.append(
            {
                "topk_idx": tk_i,
                "topk_probs": tk_v,
                "d_probs": dp,
                "valid": valid,
            }
        )

    bad_tokens, mean_mass = sanitize_kd_cache_items(cached)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "n_labels": n_labels,
            "keep_id": keep_id,
            "temp": temp,
            "topk": k,
            "items": cached,
        },
        cache_path,
    )
    per_nf = ", ".join(f"t{k_t}={v_t}" for k_t, v_t in sorted(nonfinite_counts.items()))
    per_oov = ", ".join(f"t{k_t}={v_t}" for k_t, v_t in sorted(oov_counts.items()))
    print(
        f"saved sequential offline top-{k} KD cache ({len(cached)} examples, "
        f"mean_topk_mass={mean_mass:.3f}, nonfinite_tokens={bad_tokens}, "
        f"per_teacher_nonfinite=[{per_nf}], per_teacher_oov=[{per_oov}]) -> {cache_path}",
        flush=True,
    )
    return cached


def _save_and_export_bundle(
    model: GecTagger,
    cfg: dict[str, Any],
    tok: Tokenizer,
    args: argparse.Namespace,
    *,
    ema: ModelEma | None = None,
    best_state: dict[str, torch.Tensor] | None = None,
) -> None:
    """Validate weights, save safetensors checkpoint, and optionally export ONNX bundle."""
    bad_params = [k for k, v in model.state_dict().items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if bad_params:
        raise RuntimeError(f"Refusing to save/export non-finite weights ({len(bad_params)} tensors, first={bad_params[0]})")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.cpu() for k, v in model.state_dict().items()}, str(args.out_dir / "model.safetensors"))
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tok.save(str(args.out_dir / "tokenizer.json"))
    if ema is not None and best_state is not None and args.save_ema:
        ema_path = args.out_dir / "model_ema.safetensors"
        save_file({k: v.cpu() for k, v in ema.state_dict().items()}, str(ema_path))
        print(f"saved EMA shadow weights -> {ema_path}", flush=True)
    if args.export_onnx:
        auto_q = recommended_quant_kwargs(cfg)
        wt = args.weight_type or auto_q["weight_type"]
        pc = auto_q["per_channel"] if not args.no_per_channel else False
        rr = True if args.reduce_range else auto_q["reduce_range"]
        export_onnx_int8(
            model,
            cfg,
            args.out_dir / "tokenizer.json",
            args.out_dir / "onnx",
            export_mode=args.export_mode,
            block_size=args.block_size,
            weight_type=wt,
            per_channel=pc,
            reduce_range=rr,
            keep_fp32_heads=args.keep_fp32_heads,
        )
        if args.verb_dict is not None and args.verb_dict.is_file():
            shutil.copy2(args.verb_dict, args.out_dir / "onnx" / "verb-form-vocab.txt")
        print(
            f"exported ONNX bundle to {args.out_dir / 'onnx'} "
            f"(mode={args.export_mode}, weight_type={wt}, per_channel={pc}, "
            f"reduce_range={rr}, keep_fp32_heads={args.keep_fp32_heads})",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 GPU fine-tuning for scianek/gec-* taggers.")
    parser.add_argument("--base-model", default="scianek/gec-roberta-base")
    parser.add_argument("--train-m2", action="append", default=[], help="Repeatable M2 train file (required when --epochs > 0)")
    parser.add_argument("--dev-m2", type=Path, help="Optional dev M2 file for per-epoch F0.5 early stopping")
    parser.add_argument("--clean-jsonl", type=Path, help="Optional clean prose JSONL (e.g. arxiv_clean.jsonl)")
    parser.add_argument("--clean-ratio", type=float, default=0.0, help="Fraction of clean prose mixed into train")
    parser.add_argument("--max-error-free-frac", type=float, default=1.0, help="Cap fraction of error-free M2 sentences (e.g. 0.2 matches scianek balance; 1.0 keeps all)")
    parser.add_argument("--unlabeled-jsonl", action="append", default=[], help="Repeatable plain-text JSONL (`{\"text\": ...}`) for pure ensemble KD (no gold labels)")
    parser.add_argument("--max-unlabeled", type=int, default=0, help="Optional cap on total unlabeled KD-only examples (0 keeps all)")
    parser.add_argument("--verb-dict", type=Path, help="Optional verb-form-vocab.txt for $TRANSFORM_VERB_* tags")
    parser.add_argument("--teacher-model", action="append", default=[], help="Repeatable teacher HF repo/dir for KD")
    parser.add_argument("--teacher-weight", action="append", type=float, default=[], help="Weights matching --teacher-model")
    parser.add_argument("--teacher-max-len", type=int, help="Max subword length for cross-tokenizer teachers (defaults to --max-len)")
    parser.add_argument("--teacher-logits-cache", type=Path, help="Offline top-K sparse KD cache path (loads if present, builds+frees VRAM if absent)")
    parser.add_argument("--teacher-topk", type=int, default=32, help="Top-K labels kept in offline KD cache")
    parser.add_argument("--cache-fp32", action="store_true", help="Run offline KD cache teacher forwards in exact float32 (avoids bf16 NaN overflows)")
    parser.add_argument("--cache-batch-size", type=int, default=0, help="Optional batch size for offline KD cache build (0 uses --batch-size)")
    parser.add_argument("--kd-mode", choices=("kl", "dkd"), default="kl", help="Distillation objective (DKD decouples target vs non-target)")
    parser.add_argument("--kd-tail-mode", choices=("uniform", "renorm"), default="uniform", help="Tail handling when densifying sparse top-K KD cache for DKD")
    parser.add_argument("--dkd-alpha", type=float, default=1.0, help="TCKD weight for --kd-mode dkd")
    parser.add_argument("--dkd-beta", type=float, default=2.0, help="NCKD weight for --kd-mode dkd")
    parser.add_argument("--edit-kd-weight", type=float, default=2.0, help="Multiplier on KD loss where p_teacher($KEEP) < threshold")
    parser.add_argument("--edit-kd-keep-thresh", type=float, default=0.95, help="Teacher $KEEP probability threshold for edit-weighted KD")
    parser.add_argument("--d-kd-weight", type=float, default=0.5, help="Weight on binary detection-head (`logits_d`) KD loss")
    parser.add_argument("--distill-alpha", type=float, default=0.5, help="KD loss blend weight when teachers/cache are provided")
    parser.add_argument("--distill-temp", type=float, default=2.0, help="Softmax temperature for KD")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="Optional EMA shadow decay (e.g. 0.999; 0 disables)")
    parser.add_argument("--select-by", choices=("dev", "ema", "last"), default="dev", help="Checkpoint selection: 'dev' (best raw M2 dev F0.5), 'ema' (final EMA shadow), or 'last'")
    parser.add_argument("--save-ema", action="store_true", help="Also write model_ema.safetensors (~500 MB) alongside best model.safetensors")
    parser.add_argument("--qat-epochs", type=int, default=0, help="Enable rten-matched STE QAT for the final N epochs")
    parser.add_argument("--qat-bits", type=int, choices=(4, 8), help="QAT bit width (defaults to 4 for matmul-nbits-4, else 8)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--max-len", type=int, default=80)
    parser.add_argument("--keep-weight", type=float, default=1.0, help="Loss weight on $KEEP class (1.0 preserves scianek calibration)")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing (0.0 matches scianek/gec-* calibration)")
    parser.add_argument("--d-loss-weight", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=2, help="Early-stopping epochs without dev F0.5 gain")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--export-mode", choices=("int8", "w8a32", "matmul-nbits-4", "fp32"), default="int8")
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--keep-fp32-heads", action="store_true", help="Keep large classifier MatMul heads in FP32 during INT8 export")
    parser.add_argument("--weight-type", choices=("quint8", "qint8"), help="Override auto backbone quant type")
    parser.add_argument("--no-per-channel", action="store_true")
    parser.add_argument("--reduce-range", action="store_true")
    parser.add_argument("--log-every", type=int, default=50, help="Print live progress/ETA every N batches (0 disables)")
    args = parser.parse_args()

    validate_input_paths(args)
    if args.epochs > 0 and not args.train_m2 and not args.unlabeled_jsonl:
        raise SystemExit("ERROR: --train-m2 (or --unlabeled-jsonl) is required when --epochs > 0.")
    if args.epochs > 0 and args.select_by == "ema" and args.ema_decay <= 0.0:
        raise SystemExit("ERROR: --select-by ema requires --ema-decay > 0.")
    if args.unlabeled_jsonl and args.kd_mode == "dkd":
        raise SystemExit("ERROR: --unlabeled-jsonl requires --kd-mode kl (DKD needs gold target labels).")
    if args.unlabeled_jsonl and args.distill_alpha <= 0.0:
        raise SystemExit("ERROR: --unlabeled-jsonl requires --distill-alpha > 0 and teacher/cache.")
    if args.unlabeled_jsonl and not args.teacher_model and not (
        args.teacher_logits_cache is not None and args.teacher_logits_cache.exists()
    ):
        raise SystemExit(
            "ERROR: --unlabeled-jsonl requires --teacher-model or an existing --teacher-logits-cache."
        )
    probe_dir = args.out_dir if args.out_dir.exists() else Path.cwd()
    free_gib = shutil.disk_usage(probe_dir).free / (1024 ** 3)
    min_gib = 1.8 if args.export_onnx else 1.0
    if free_gib < min_gib:
        print(
            f"WARNING: only {free_gib:.2f} GiB free on disk at {probe_dir} "
            f"(saving checkpoint + ONNX needs ~{min_gib:.1f} GiB peak).",
            flush=True,
        )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if args.bf16 and device.type == "cuda" else None

    model, tok, cfg = load_scianek(args.base_model)
    if args.epochs == 0:
        print(f"export-only run (--epochs 0) for {args.base_model}", flush=True)
        _save_and_export_bundle(model, cfg, tok, args)
        return
    n_labels = model.label_proj_layer.out_features
    id2l = cfg["id2label"]
    label2id = {id2l[str(i)]: i for i in range(n_labels)}
    keep_id = label2id["$KEEP"]
    verb_rev = parse_verb_reverse_dict(args.verb_dict)

    examples = []
    for m2 in args.train_m2:
        examples.extend(parse_m2_examples(Path(m2)))
    if args.max_error_free_frac < 1.0:
        before_n = len(examples)
        examples, n_err, n_clean = subsample_error_free(examples, args.max_error_free_frac, seed=args.seed)
        print(
            f"subsampled error-free M2 sentences (max_frac={args.max_error_free_frac:.2f}): "
            f"{before_n} -> {len(examples)} (errorful={n_err}, error_free={n_clean})",
            flush=True,
        )
    else:
        n_err = sum(1 for ex in examples if ex[1])
        print(f"loaded M2 train: {len(examples)} sentences (errorful={n_err}, error_free={len(examples) - n_err})", flush=True)
    if args.clean_jsonl and args.clean_ratio > 0.0:
        clean_pool = load_clean_examples(args.clean_jsonl)
        if clean_pool:
            target_n = int(len(examples) * args.clean_ratio / max(1e-6, 1.0 - args.clean_ratio))
            mixed = [random.choice(clean_pool) for _ in range(target_n)]
            print(f"mixing {len(mixed)} clean sentences (ratio={args.clean_ratio:.2f}) from {args.clean_jsonl}", flush=True)
            examples.extend(mixed)
    kd_only_flags = [False] * len(examples)
    if args.unlabeled_jsonl:
        unlab_pool: list[tuple[list[str], list[tuple[int, int, str]]]] = []
        for uj in args.unlabeled_jsonl:
            unlab_pool.extend(load_clean_examples(Path(uj)))
        if args.max_unlabeled > 0 and len(unlab_pool) > args.max_unlabeled:
            rng = random.Random(args.seed)
            unlab_pool = rng.sample(unlab_pool, args.max_unlabeled)
        print(f"appending {len(unlab_pool)} unlabeled KD-only sentences", flush=True)
        examples.extend(unlab_pool)
        kd_only_flags.extend([True] * len(unlab_pool))
    # Keep deterministic order before attaching/building offline KD cache; DataLoader shuffles.
    use_cached_kd = False
    cache_path = args.teacher_logits_cache
    cached_items: list[dict[str, torch.Tensor]] | None = None
    teachers: list[tuple[int, GecTagger, torch.Tensor, float, bool]] = []
    cross_toks: list[tuple[int, Tokenizer]] = []
    cross_pads: list[tuple[int, int]] = []

    build_seq_cache = (
        cache_path is not None
        and not cache_path.exists()
        and bool(args.teacher_model)
        and args.distill_alpha > 0.0
    )

    if cache_path is not None and cache_path.exists() and args.distill_alpha > 0.0:
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        if int(blob["n_labels"]) != n_labels or int(blob["keep_id"]) != keep_id:
            raise ValueError(f"KD cache vocab mismatch in {cache_path}")
        cached_items = blob["items"]
        use_cached_kd = True
        bad_tokens, mean_mass = sanitize_kd_cache_items(cached_items)
        print(
            f"loaded offline top-{blob['topk']} KD cache ({len(cached_items)} examples, "
            f"T={blob.get('temp', '?')}, mean_topk_mass={mean_mass:.3f}, "
            f"nonfinite_tokens={bad_tokens}, tail={args.kd_tail_mode}) "
            f"from {cache_path}",
            flush=True,
        )
    elif args.teacher_model and args.distill_alpha > 0.0 and not build_seq_cache:
        for i, t_repo in enumerate(args.teacher_model):
            t_model, t_tok, t_cfg = load_scianek(t_repo)
            t_model.eval().to(device)
            for p in t_model.parameters():
                p.requires_grad_(False)
            remap = torch.tensor(
                build_label_remap(t_cfg, label2id, n_out=t_model.label_proj_layer.out_features),
                dtype=torch.long,
                device=device,
            )
            w = args.teacher_weight[i] if i < len(args.teacher_weight) else 1.0
            same_tok = tokenizers_match(tok, t_tok)
            teachers.append((i, t_model, remap, w, same_tok))
            if not same_tok:
                cross_toks.append((i, t_tok))
                cross_pads.append((i, get_pad_id(t_tok)))
            mode_str = "same-tokenizer fast path" if same_tok else "cross-tokenizer word-aligned"
            print(f"loaded teacher {t_repo} (weight={w}, {mode_str})", flush=True)

    kd_on_unmappable = args.kd_mode == "kl"
    ds = M2TagDataset(
        examples,
        tok,
        label2id,
        max_len=args.max_len,
        verb_rev=verb_rev,
        teacher_tokenizers=cross_toks,
        teacher_max_len=args.teacher_max_len,
        kd_only_flags=kd_only_flags,
        kd_on_unmappable=kd_on_unmappable,
    )
    print(
        f"train M2 tags: mapped_edits={ds.mapped_edits} masked_unmappable={ds.masked_tokens} "
        f"keep={ds.keep_tokens} kd_only_sents={ds.kd_only_examples} kd_on_unmappable={kd_on_unmappable}",
        flush=True,
    )
    pad_id = get_pad_id(tok)

    if cached_items is not None:
        ds.attach_kd_cache(cached_items)
    elif build_seq_cache:
        assert cache_path is not None
        cache_amp = None if args.cache_fp32 else amp_dtype
        cache_bs = args.cache_batch_size if args.cache_batch_size > 0 else args.batch_size
        teacher_specs = [
            (t_repo, args.teacher_weight[i] if i < len(args.teacher_weight) else 1.0)
            for i, t_repo in enumerate(args.teacher_model)
        ]
        cached_items = build_offline_kd_cache_sequential(
            teacher_specs,
            examples,
            ds,
            tok,
            label2id,
            pad_id,
            cache_bs,
            device,
            n_labels,
            keep_id,
            args.distill_temp,
            args.teacher_topk,
            cache_amp,
            cache_path,
            teacher_max_len=args.teacher_max_len,
            log_every=args.log_every,
        )
        ds.attach_kd_cache(cached_items)
        use_cached_kd = True

    model.to(device)

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn(pad_id, teacher_pad_ids=cross_pads),
    )
    dev_loader: DataLoader[dict[str, Any]] | None = None
    if args.dev_m2 and args.dev_m2.exists():
        dev_ex = parse_m2_examples(args.dev_m2)
        dev_ds = M2TagDataset(dev_ex, tok, label2id, max_len=args.max_len, verb_rev=verb_rev)
        print(
            f"dev   M2 tags: mapped_edits={dev_ds.mapped_edits} masked_unmappable={dev_ds.masked_tokens} "
            f"keep={dev_ds.keep_tokens}",
            flush=True,
        )
        dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn(pad_id))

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
    ema = ModelEma(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None
    qat_bits = args.qat_bits if args.qat_bits is not None else (4 if args.export_mode == "matmul-nbits-4" else 8)
    qat_start_epoch = args.epochs - args.qat_epochs + 1 if args.qat_epochs > 0 else args.epochs + 1
    qat_active = False

    kd_active = (use_cached_kd or bool(teachers)) and args.distill_alpha > 0.0
    print(
        f"Stage-2 training {args.base_model} on {len(ds)} examples "
        f"({device}, epochs={args.epochs}, kd={args.kd_mode if kd_active else 'off'}, "
        f"cached_kd={use_cached_kd}, online_teachers={len(teachers)}, "
        f"ema={args.ema_decay}, qat_epochs={args.qat_epochs}@{qat_bits}b, "
        f"verb_pairs={len(verb_rev)}, log_every={args.log_every})",
        flush=True,
    )
    best_f05 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    total_batches = len(loader)
    global_step = 0
    train_elapsed_acc = 0.0
    nonfinite_grad_streak = 0

    model.train()
    for epoch in range(1, args.epochs + 1):
        if not qat_active and epoch >= qat_start_epoch:
            n_q = enable_qat(model, bits=qat_bits, block_size=args.block_size)
            qat_active = True
            print(f"  enabled STE QAT ({qat_bits}-bit, block={args.block_size}) on {n_q} linear layers", flush=True)
        running = 0.0
        ep_t0 = time.perf_counter()
        for step, batch in enumerate(loader, start=1):
            global_step += 1
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            d_labels = batch["d_labels"].to(device)
            kd_mask = batch["kd_mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            t_out: tuple[torch.Tensor | None, torch.Tensor, torch.Tensor] | None = None
            cached_sparse = False
            if use_cached_kd and args.distill_alpha > 0.0:
                t_d_probs = batch["kd_d_probs"].to(device=device, dtype=torch.float32)
                t_valid = batch["kd_valid"].to(device=device, dtype=torch.float32)
                if args.kd_mode == "kl":
                    cached_sparse = True
                    t_out = (None, t_d_probs, t_valid)
                else:
                    t_probs = reconstruct_sparse_probs(
                        batch["kd_topk_idx"],
                        batch["kd_topk_probs"],
                        n_labels,
                        keep_id,
                        device,
                        tail_mode=args.kd_tail_mode,
                    )
                    t_out = (t_probs, t_d_probs, t_valid)
            elif teachers and args.distill_alpha > 0.0:
                t_out = teacher_soft_probs(teachers, batch, device, n_labels, args.distill_temp, amp_dtype)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                ll, ld = model(ids, mask)
            ll = ll.float()
            ld = ld.float()
            loss_hard: torch.Tensor | None = None
            need_hard = t_out is None or args.distill_alpha < 1.0
            if need_hard and bool((labels != -100).any()):
                loss_l = F.cross_entropy(
                    ll.view(-1, n_labels),
                    labels.view(-1),
                    weight=class_weights,
                    ignore_index=-100,
                    label_smoothing=args.label_smoothing,
                )
                loss_d = F.cross_entropy(ld.view(-1, 2), d_labels.view(-1), ignore_index=-100)
                loss_hard = loss_l + args.d_loss_weight * loss_d
            loss_kd_scaled: torch.Tensor | None = None
            w_valid_sum = 0.0
            if t_out is not None:
                t_probs, t_d_probs, t_valid = t_out
                valid = kd_mask.unsqueeze(-1).float() * t_valid
                if cached_sparse:
                    tok_w = topk_keep_weights(
                        batch["kd_topk_idx"],
                        batch["kd_topk_probs"],
                        keep_id,
                        args.edit_kd_weight,
                        args.edit_kd_keep_thresh,
                        device=device,
                    )
                    per_tok_kd = sparse_kl_loss_from_topk(
                        ll, batch["kd_topk_idx"], batch["kd_topk_probs"], args.distill_temp
                    )
                else:
                    assert t_probs is not None
                    tok_w = dense_kd_weights(t_probs, keep_id, args.edit_kd_weight, args.edit_kd_keep_thresh)
                    if args.kd_mode == "dkd":
                        per_tok_kd = dkd_loss_from_probs(
                            ll, t_probs, labels, args.distill_temp, args.dkd_alpha, args.dkd_beta
                        )
                    else:
                        per_tok_kd = kl_loss_from_probs(ll, t_probs, args.distill_temp)
                w_valid = valid * tok_w
                w_valid_sum = float(w_valid.sum().item())
                denom = w_valid.sum().clamp_min(1.0)
                loss_kd = (per_tok_kd * w_valid).sum() / denom
                if args.d_kd_weight > 0.0:
                    d_kd = d_head_kd_loss(ld, t_d_probs, args.distill_temp)
                    loss_kd = loss_kd + args.d_kd_weight * ((d_kd * w_valid).sum() / denom)
                loss_kd_scaled = (args.distill_temp ** 2) * loss_kd
            if loss_hard is not None and loss_kd_scaled is not None:
                loss = (1.0 - args.distill_alpha) * loss_hard + args.distill_alpha * loss_kd_scaled
            elif loss_kd_scaled is not None:
                loss = loss_kd_scaled
            elif loss_hard is not None:
                loss = loss_hard
            else:
                scheduler.step()
                continue
            if not bool(torch.isfinite(loss)):
                tk_fin = bool(torch.isfinite(batch["kd_topk_probs"]).all()) if "kd_topk_probs" in batch else True
                td_fin = bool(torch.isfinite(batch["kd_d_probs"]).all()) if "kd_d_probs" in batch else True
                raise RuntimeError(
                    f"Non-finite loss at ep {epoch} step {step}: loss={loss.item()} "
                    f"loss_hard={None if loss_hard is None else loss_hard.item()} "
                    f"loss_kd={None if loss_kd_scaled is None else loss_kd_scaled.item()} "
                    f"ll_fin={bool(torch.isfinite(ll).all())} ld_fin={bool(torch.isfinite(ld).all())} "
                    f"tk_fin={tk_fin} td_fin={td_fin} w_valid_sum={w_valid_sum:.1f}"
                )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not bool(torch.isfinite(grad_norm)):
                optimizer.zero_grad(set_to_none=True)
                nonfinite_grad_streak += 1
                print(
                    f"  [warn] skipping step with non-finite grad_norm={float(grad_norm)} "
                    f"(ep {epoch} step {step}, streak={nonfinite_grad_streak})",
                    flush=True,
                )
                if nonfinite_grad_streak >= 3:
                    raise RuntimeError(
                        f"Aborting after {nonfinite_grad_streak} consecutive non-finite gradient steps "
                        f"(ep {epoch} step {step})."
                    )
                scheduler.step()
                continue
            nonfinite_grad_streak = 0
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            running += float(loss.detach())
            if args.log_every > 0 and (step % args.log_every == 0 or step == total_batches):
                ep_elapsed = time.perf_counter() - ep_t0
                ep_rate = step / max(1e-6, ep_elapsed)
                ep_eta = (total_batches - step) / max(1e-6, ep_rate)
                global_rate = global_step / max(1e-6, train_elapsed_acc + ep_elapsed)
                total_eta = (total_steps - global_step) / max(1e-6, global_rate)
                pct = 100.0 * step / max(1, total_batches)
                eta_str = _fmt_eta(ep_eta) if args.epochs == 1 else f"{_fmt_eta(ep_eta)} (total {_fmt_eta(total_eta)})"
                print(
                    f"  [ep {epoch}/{args.epochs}] {step}/{total_batches} ({pct:.1f}%) | "
                    f"loss {running / step:.4f} | {ep_rate:.2f} it/s | "
                    f"elapsed {_fmt_eta(ep_elapsed)} | eta {eta_str}{_vram_suffix(device)}",
                    flush=True,
                )
        train_elapsed_acc += time.perf_counter() - ep_t0
        msg = f"  epoch {epoch}/{args.epochs}: mean_loss={running / max(1, total_batches):.4f}"
        if dev_loader is not None:
            p, r, f05 = evaluate_token_f05(model, dev_loader, keep_id, device, amp_dtype)
            msg += f" | dev token P={p:.4f} R={r:.4f} F0.5={f05:.4f}"
            if args.select_by == "dev":
                if math.isfinite(f05) and f05 > best_f05:
                    best_f05 = f05
                    best_state = copy_clean_state(model)
                    stale_epochs = 0
                    msg += " *"
                else:
                    stale_epochs += 1
        print(msg, flush=True)
        if args.select_by == "dev" and dev_loader is not None and stale_epochs >= args.patience:
            print(f"early stopping at epoch {epoch} (best dev token F0.5={best_f05:.4f})", flush=True)
            break

    if qat_active:
        disable_qat(model, leave_parametrized=False)
    if args.select_by == "ema":
        assert ema is not None
        ema.copy_to(model)
        print("selected final EMA shadow weights (--select-by ema)", flush=True)
    elif args.select_by == "last":
        print("selected final epoch weights (--select-by last)", flush=True)
    elif best_state is not None:
        model.load_state_dict(best_state)
    elif ema is not None:
        ema.copy_to(model)

    _save_and_export_bundle(model, cfg, tok, args, ema=ema, best_state=best_state)


if __name__ == "__main__":
    main()
