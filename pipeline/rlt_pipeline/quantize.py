"""Dynamic int8 quantization of the exported GECToR ONNX graph.

Quantizes MatMul weights with `QUInt8` (`per_channel=True`) — which avoids the QInt8 calibration
collapses we measured on `scianek/gec-*` (+0.9–1.1 pp F0.5 on RoBERTa-base) — and then applies a
mathematically lossless `-128` shift to convert `MatMulInteger` weight & zero-point initializers
from `UINT8` to `INT8`. That matches `rten`'s `shift_cast_in` exactly while unlocking
`MatMulInteger::prepack` (2.45x faster pure-Rust inference at identical size and RAM).

Pass `--reduce-range` for backbones (e.g. DistilBERT) whose activations saturate `rten`'s
non-VNNI `vpmaddubsw` path without 7-bit range reduction.
"""

from __future__ import annotations

import argparse

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

from .paths import ONNX_FP32, ONNX_INT8


def shift_u8_matmul_weights_to_i8(model_path: str) -> int:
    """Losslessly shift MatMulInteger UINT8 weights/zero-points to INT8 (`x - 128`)."""
    model = onnx.load(model_path)
    inits = {init.name: init for init in model.graph.initializer}
    converted: set[str] = set()
    for node in model.graph.node:
        if node.op_type != "MatMulInteger":
            continue
        for idx in (1, 3):
            if idx >= len(node.input):
                continue
            name = node.input[idx]
            if name in inits and name not in converted and inits[name].data_type == TensorProto.UINT8:
                arr = numpy_helper.to_array(inits[name])
                arr_i8 = (arr.astype(np.int16) - 128).astype(np.int8)
                inits[name].CopyFrom(numpy_helper.from_array(arr_i8, name=name))
                converted.add(name)
    onnx.save(model, model_path)
    return len(converted)


def find_unquantized_large_matmuls(model_path: str, min_elements: int = 100_000) -> list[str]:
    """Return names of FP32 `MatMul` nodes with constant 2D weight >= `min_elements`."""
    model = onnx.load(model_path, load_external_data=False)
    inits = {init.name: init for init in model.graph.initializer}
    names: list[str] = []
    for node in model.graph.node:
        if node.op_type != "MatMul" or len(node.input) < 2:
            continue
        w = inits.get(node.input[1])
        if w is None or w.data_type != TensorProto.FLOAT or len(w.dims) != 2:
            continue
        if w.dims[0] * w.dims[1] >= min_elements and node.name:
            names.append(node.name)
    return names


def quantize_model(
    src: str,
    dst: str,
    *,
    weight_type: str = "quint8",
    per_channel: bool = True,
    reduce_range: bool = False,
    quantize_remaining_heads: bool = True,
) -> int:
    """Dynamically quantize `src` to `dst` with rten-friendly INT8 weights."""
    wt = QuantType.QUInt8 if weight_type == "quint8" else QuantType.QInt8
    quantize_dynamic(
        model_input=src,
        model_output=dst,
        weight_type=wt,
        per_channel=per_channel,
        reduce_range=reduce_range,
    )
    if quantize_remaining_heads:
        # On some backbones (e.g. RoBERTa-base, DistilBERT), onnxruntime's first pass skips
        # `/label_proj_layer/MatMul` (768x5002 FP32 = 15.37 MB). A targeted second pass shrinks
        # it to ~3.84 MB INT8 with no measurable accuracy change.
        leftover = find_unquantized_large_matmuls(dst)
        if leftover:
            quantize_dynamic(
                model_input=dst,
                model_output=dst,
                weight_type=wt,
                per_channel=per_channel,
                reduce_range=reduce_range,
                nodes_to_quantize=leftover,
                op_types_to_quantize=["MatMul"],
            )
    if wt == QuantType.QUInt8:
        return shift_u8_matmul_weights_to_i8(dst)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize exported GECToR ONNX graph for rten.")
    parser.add_argument("--input", default=str(ONNX_FP32), help="FP32 ONNX input path")
    parser.add_argument("--output", default=str(ONNX_INT8), help="INT8 ONNX output path")
    parser.add_argument(
        "--weight-type",
        choices=("quint8", "qint8"),
        default="quint8",
        help="ONNX dynamic quantization weight type (`quint8` is shifted losslessly to INT8).",
    )
    parser.add_argument(
        "--no-per-channel",
        action="store_true",
        help="Disable per-channel weight quantization.",
    )
    parser.add_argument(
        "--reduce-range",
        action="store_true",
        help="Use 7-bit reduced weight range (fixes saturation on DistilBERT / ELECTRA in rten).",
    )
    parser.add_argument(
        "--keep-fp32-heads",
        action="store_true",
        help="Skip the second pass that quantizes any leftover large FP32 MatMul head.",
    )
    args = parser.parse_args()

    from pathlib import Path

    src = Path(args.input)
    dst = Path(args.output)
    assert src.exists(), f"run export first; missing {src}"
    per_channel = not args.no_per_channel
    shifted = quantize_model(
        str(src),
        str(dst),
        weight_type=args.weight_type,
        per_channel=per_channel,
        reduce_range=args.reduce_range,
        quantize_remaining_heads=not args.keep_fp32_heads,
    )
    fp32 = src.stat().st_size / 1e6
    int8 = dst.stat().st_size / 1e6
    print(
        f"wrote {dst} ({int8:.1f} MB, from {fp32:.1f} MB fp32; "
        f"weight_type={args.weight_type}, per_channel={per_channel}, "
        f"reduce_range={args.reduce_range}, shifted={shifted})"
    )


if __name__ == "__main__":
    main()

