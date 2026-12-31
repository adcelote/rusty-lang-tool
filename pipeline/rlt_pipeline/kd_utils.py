"""Reusable distillation, EMA/Model-Soup, and rten-matched QAT helpers for RLT L4 training.

Shared by `finetune_stage2.py` (single-language Stage-2 / KD) and future multilingual trainers.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


def dense_kd_weights(
    teacher_probs: torch.Tensor,
    keep_id: int,
    edit_weight: float = 1.0,
    keep_thresh: float = 0.95,
) -> torch.Tensor:
    """Return per-token weight `[B, T, 1]`, upweighting tokens where teacher doubts `$KEEP`."""
    if edit_weight == 1.0:
        return torch.ones((*teacher_probs.shape[:2], 1), device=teacher_probs.device, dtype=torch.float32)
    p_keep = teacher_probs[..., keep_id : keep_id + 1]
    return torch.where(p_keep < keep_thresh, edit_weight, 1.0).float()


def dkd_loss_from_probs(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    targets: torch.Tensor,
    temp: float,
    alpha: float = 1.0,
    beta: float = 8.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Per-token Decoupled Knowledge Distillation (TCKD + NCKD), shape `[B, T, 1]`.

    Works directly with dense teacher probability distributions `[B, T, C]` (already temperature-
    scaled and remapped across teacher ensembles) and ignores `targets == -100`.
    """
    b, t, c = student_logits.shape
    s_logits = student_logits.float() / temp
    s_logp = F.log_softmax(s_logits, dim=-1)
    s_p = s_logp.exp()

    safe_t = targets.clamp_min(0).unsqueeze(-1)  # [B, T, 1]
    pt_t = teacher_probs.gather(-1, safe_t).clamp(eps, 1.0 - eps)
    ps_t = s_p.gather(-1, safe_t).clamp(eps, 1.0 - eps)

    # TCKD: binary KL between target vs non-target mass.
    tckd = pt_t * (pt_t.log() - ps_t.log()) + (1.0 - pt_t) * ((1.0 - pt_t).log() - (1.0 - ps_t).log())

    # NCKD: KL over non-target classes renormalized to sum to 1.
    nt_mask = torch.ones((b, t, c), device=student_logits.device, dtype=torch.bool)
    nt_mask.scatter_(-1, safe_t, False)
    pt_nt = teacher_probs.masked_fill(~nt_mask, 0.0)
    pt_nt = pt_nt / pt_nt.sum(dim=-1, keepdim=True).clamp_min(eps)

    s_logits_nt = s_logits.masked_fill(~nt_mask, -1e9)
    s_logp_nt = F.log_softmax(s_logits_nt, dim=-1)
    nckd = F.kl_div(s_logp_nt, pt_nt, reduction="none").masked_fill(~nt_mask, 0.0).sum(dim=-1, keepdim=True)

    return alpha * tckd + beta * nckd


def kl_loss_from_probs(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    temp: float,
) -> torch.Tensor:
    """Per-token standard KL divergence `[B, T, 1]` from temperature-scaled teacher probs."""
    s_logp = F.log_softmax(student_logits.float() / temp, dim=-1)
    t_p = torch.nan_to_num(
        teacher_probs.to(device=student_logits.device, dtype=torch.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).clamp_min(0.0)
    return F.kl_div(s_logp, t_p, reduction="none").sum(dim=-1, keepdim=True)


def d_head_kd_loss(
    student_d_logits: torch.Tensor,
    teacher_d_probs: torch.Tensor,
    temp: float,
) -> torch.Tensor:
    """Per-token KL distillation `[B, T, 1]` for the binary detection head (`logits_d`)."""
    s_logp = F.log_softmax(student_d_logits.float() / temp, dim=-1)
    t_d = torch.nan_to_num(
        teacher_d_probs.to(device=student_d_logits.device, dtype=torch.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).clamp_min(0.0)
    t_sum = t_d.sum(dim=-1, keepdim=True)
    t_d = torch.where(t_sum > 0.0, t_d / t_sum.clamp_min(1e-7), t_d)
    return F.kl_div(s_logp, t_d, reduction="none").sum(dim=-1, keepdim=True).clamp_min(0.0)


def topk_keep_weights(
    topk_idx: torch.Tensor,
    topk_probs: torch.Tensor,
    keep_id: int,
    edit_weight: float = 1.0,
    keep_thresh: float = 0.95,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Per-token KD weight `[B, T, 1]` from cached sparse top-K probabilities without densifying."""
    target_device = device if device is not None else topk_probs.device
    if edit_weight == 1.0:
        return torch.ones((*topk_probs.shape[:2], 1), device=target_device, dtype=torch.float32)
    idx = topk_idx.to(device=target_device, dtype=torch.long)
    vals = torch.nan_to_num(
        topk_probs.to(device=target_device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    p_keep = torch.where(idx == keep_id, vals, torch.zeros_like(vals)).sum(dim=-1, keepdim=True)
    return torch.where(p_keep < keep_thresh, edit_weight, 1.0).float()


def sparse_kl_loss_from_topk(
    student_logits: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_probs: torch.Tensor,
    temp: float,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Exact `(K + 1)`-bucket KL divergence `[B, T, 1]` over top-K classes plus one residual tail bucket.

    Avoids allocating dense `[B, T, C]` teacher tensors, never dumps missing tail mass onto `$KEEP`,
    and sanitizes non-finite teacher entries so `torch.where` cannot leak `NaN` gradients.
    """
    c = student_logits.shape[-1]
    device = student_logits.device
    s_logp = F.log_softmax(student_logits.float() / temp, dim=-1)
    idx = topk_idx.to(device=device, dtype=torch.long).clamp(0, c - 1)
    p_t_tk = torch.nan_to_num(
        topk_probs.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min(0.0)
    mass = p_t_tk.sum(dim=-1, keepdim=True)
    p_t_tk = torch.where(mass > 1.0, p_t_tk / mass.clamp_min(eps), p_t_tk)

    s_logp_tk = s_logp.gather(-1, idx)
    s_p_tk = s_logp_tk.exp()

    p_t_tail = (1.0 - p_t_tk.sum(dim=-1, keepdim=True)).clamp(0.0, 1.0)
    p_s_tail = (1.0 - s_p_tk.sum(dim=-1, keepdim=True)).clamp_min(eps)

    kl_tk = torch.where(
        p_t_tk > 0.0,
        p_t_tk * (p_t_tk.clamp_min(eps).log() - s_logp_tk),
        torch.zeros_like(p_t_tk),
    ).sum(dim=-1, keepdim=True)
    kl_tail = torch.where(
        p_t_tail > 0.0,
        p_t_tail * (p_t_tail.clamp_min(eps).log() - p_s_tail.log()),
        torch.zeros_like(p_t_tail),
    )
    return (kl_tk + kl_tail).clamp_min(0.0)


def reconstruct_sparse_probs(
    topk_idx: torch.Tensor,
    topk_probs: torch.Tensor,
    n_labels: int,
    keep_id: int,
    device: torch.device,
    *,
    tail_mode: str = "uniform",
) -> torch.Tensor:
    """Scatter cached sparse `[B, T, K]` probabilities back into `[B, T, n_labels]`.

    Residual tail mass `1 - sum(topk_probs)` is **never** assigned to `keep_id` (which would
    poison real error tokens with massive fake `$KEEP` probability at `T > 1`). Instead:
    - `tail_mode="uniform"` (default): spreads residual mass uniformly across non-top-K classes.
    - `tail_mode="renorm"`: renormalizes the cached top-K entries to sum to 1.0.
    """
    del keep_id  # Retained in signature for backward compatibility; never dump tail onto $KEEP.
    b, t, k = topk_idx.shape
    out = torch.zeros((b, t, n_labels), device=device, dtype=torch.float32)
    idx = topk_idx.to(device=device, dtype=torch.long).clamp(0, n_labels - 1)
    vals = topk_probs.to(device=device, dtype=torch.float32).clamp_min(0.0)
    mass = vals.sum(dim=-1, keepdim=True)
    valid_pos = (mass > 0).float()
    out.scatter_add_(2, idx, vals)
    if tail_mode == "renorm":
        return (out / mass.clamp_min(1e-7)) * valid_pos
    if tail_mode == "uniform":
        if k < n_labels:
            rem = (1.0 - mass).clamp_min(0.0) * valid_pos
            tail_val = rem / float(n_labels - k)
            in_topk = torch.zeros((b, t, n_labels), device=device, dtype=torch.bool)
            in_topk.scatter_(2, idx, True)
            out = out + torch.where(in_topk, torch.zeros_like(out), tail_val)
        return out
    raise ValueError(f"unsupported tail_mode={tail_mode!r} (expected 'uniform' or 'renorm')")


def _canonical_param_key(key: str) -> str:
    """Map PyTorch parametrize keys (`...parametrizations.weight.original`) back to `...weight`."""
    marker = ".parametrizations."
    if marker in key and key.endswith(".original"):
        prefix, rest = key.split(marker, 1)
        attr = rest.removesuffix(".original")
        return f"{prefix}.{attr}"
    if key.startswith("parametrizations.") and key.endswith(".original"):
        return key.removeprefix("parametrizations.").removesuffix(".original")
    return key


class ModelEma:
    """Exponential Moving Average of model parameters (zero runtime inference cost)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            _canonical_param_key(k): v.detach().cpu().float().clone()
            for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            ck = _canonical_param_key(k)
            if ck not in self.shadow:
                continue
            if not v.is_floating_point():
                self.shadow[ck].copy_(v.detach().cpu())
                continue
            self.shadow[ck].mul_(d).add_(v.detach().cpu().float(), alpha=1.0 - d)

    def copy_to(self, model: nn.Module) -> None:
        target_sd = model.state_dict()
        merged: dict[str, torch.Tensor] = {}
        for k, v in target_sd.items():
            s = self.shadow.get(_canonical_param_key(k))
            if s is not None:
                merged[k] = s.to(device=v.device, dtype=v.dtype)
            else:
                merged[k] = v
        model.load_state_dict(merged, strict=True)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}


def fake_quant_weight(weight: torch.Tensor, bits: int = 4, block_size: int = 32) -> torch.Tensor:
    """Straight-Through Estimator fake-quantization matching `rten 0.28.0`.

    - `bits == 8`: symmetric per-channel INT8 (`[-127, 127]`, matches `MatMulInteger`).
    - `bits == 4`: symmetric block-wise INT4 (`[-7, 7]`, matches `com.microsoft::MatMulNBits`).
    """
    if bits == 8:
        max_abs = weight.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = max_abs / 127.0
        q = torch.clamp(torch.round(weight / scale), -127.0, 127.0) * scale
        return weight + (q - weight).detach()
    if bits == 4:
        orig_shape = weight.shape
        out_f, in_f = orig_shape[0], orig_shape[1]
        pad = (block_size - (in_f % block_size)) % block_size
        w = F.pad(weight, (0, pad)) if pad > 0 else weight
        wb = w.view(out_f, -1, block_size)
        max_abs = wb.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = max_abs / 7.0
        qb = torch.clamp(torch.round(wb / scale), -7.0, 7.0) * scale
        q = qb.view(out_f, -1)
        if pad > 0:
            q = q[:, :in_f]
        return weight + (q - weight).detach()
    raise ValueError(f"unsupported QAT bits={bits} (expected 4 or 8)")


class _SteFakeQuant(nn.Module):
    def __init__(self, bits: int, block_size: int) -> None:
        super().__init__()
        self.bits = bits
        self.block_size = block_size

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return fake_quant_weight(weight, bits=self.bits, block_size=self.block_size)


def enable_qat(model: nn.Module, bits: int = 4, block_size: int = 32, min_dim: int = 128) -> int:
    """Attach STE fake-quantization parametrizations to eligible `nn.Linear` layers."""
    count = 0
    for mod in model.modules():
        if isinstance(mod, nn.Linear) and min(mod.weight.shape) >= min_dim:
            if not torch.nn.utils.parametrize.is_parametrized(mod, "weight"):
                torch.nn.utils.parametrize.register_parametrization(
                    mod, "weight", _SteFakeQuant(bits=bits, block_size=block_size)
                )
                count += 1
    return count


def disable_qat(model: nn.Module, leave_parametrized: bool = False) -> None:
    """Remove QAT parametrizations so clean `weight` parameter names are restored for export."""
    for mod in model.modules():
        if isinstance(mod, nn.Linear) and torch.nn.utils.parametrize.is_parametrized(mod, "weight"):
            torch.nn.utils.parametrize.remove_parametrizations(
                mod, "weight", leave_parametrized=leave_parametrized
            )


def average_state_dicts(
    ckpt_paths: list[Path],
    weights: list[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute a (weighted) Model Soup average across `model.safetensors` checkpoints."""
    if not ckpt_paths:
        raise ValueError("need at least one checkpoint path")
    ws = weights if weights is not None else [1.0] * len(ckpt_paths)
    if len(ws) != len(ckpt_paths):
        raise ValueError("weights length must match ckpt_paths length")
    w_sum = sum(ws)
    if w_sum <= 0.0:
        raise ValueError("weights sum must be positive")

    acc: dict[str, torch.Tensor] = {}
    dtypes: dict[str, torch.dtype] = {}
    for p, w in zip(ckpt_paths, ws, strict=True):
        sd = load_file(str(p))
        wn = w / w_sum
        for k, v in sd.items():
            if not v.is_floating_point():
                if k not in acc:
                    acc[k] = v.clone()
                    dtypes[k] = v.dtype
                continue
            if k not in acc:
                acc[k] = v.float() * wn
                dtypes[k] = v.dtype
            else:
                acc[k].add_(v.float(), alpha=wn)
    return {k: v.to(dtypes[k]) for k, v in acc.items()}


def build_model_soup(
    ckpt_dirs: list[Path],
    out_dir: Path,
    weights: list[float] | None = None,
) -> Path:
    """Average multiple Stage-2 run directories into a single checkpoint directory."""
    st_paths = [d / "model.safetensors" for d in ckpt_dirs]
    soup_sd = average_state_dicts(st_paths, weights=weights)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(soup_sd, str(out_dir / "model.safetensors"))
    for extra in ("config.json", "tokenizer.json"):
        src = ckpt_dirs[0] / extra
        if src.exists():
            shutil.copy2(src, out_dir / extra)
    meta: dict[str, Any] = {
        "soup_sources": [str(d) for d in ckpt_dirs],
        "weights": weights or [1.0] * len(ckpt_dirs),
    }
    (out_dir / "soup_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir / "model.safetensors"


def copy_clean_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot `model` weights on CPU with clean parameter names even if QAT is active."""
    return {
        _canonical_param_key(k): v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a Model Soup from multiple Stage-2 runs.")
    parser.add_argument("--soup", nargs="+", type=Path, required=True, help="Checkpoint directories")
    parser.add_argument("--weight", action="append", type=float, default=[], help="Optional weights matching --soup")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--export-onnx", action="store_true", help="Also export ONNX bundle to <out-dir>/onnx")
    parser.add_argument("--verb-dict", type=Path, help="Optional verb-form-vocab.txt to copy into <out-dir>/onnx")
    parser.add_argument("--export-mode", choices=("int8", "w8a32", "matmul-nbits-4", "fp32"), default="int8")
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--keep-fp32-heads", action="store_true", help="Keep large classifier MatMul heads in FP32")
    parser.add_argument("--weight-type", choices=("quint8", "qint8"), help="Override auto backbone quant type")
    parser.add_argument("--no-per-channel", action="store_true")
    parser.add_argument("--reduce-range", action="store_true")
    args = parser.parse_args()
    weights = args.weight if args.weight else None
    out = build_model_soup(args.soup, args.out_dir, weights=weights)
    print(f"wrote Model Soup ({len(args.soup)} checkpoints) -> {out}", flush=True)
    if args.export_onnx:
        from .finetune_stage2 import export_onnx_int8, load_scianek, recommended_quant_kwargs

        model, _, cfg = load_scianek(str(args.out_dir))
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
        verb_src = args.verb_dict
        if verb_src is None:
            cand = args.soup[0] / "onnx" / "verb-form-vocab.txt"
            if cand.is_file():
                verb_src = cand
        if verb_src is not None and verb_src.is_file():
            shutil.copy2(verb_src, args.out_dir / "onnx" / "verb-form-vocab.txt")
        print(
            f"exported Model Soup ONNX bundle to {args.out_dir / 'onnx'} "
            f"(mode={args.export_mode}, weight_type={wt}, per_channel={pc}, "
            f"reduce_range={rr}, keep_fp32_heads={args.keep_fp32_heads})",
            flush=True,
        )


if __name__ == "__main__":
    main()
