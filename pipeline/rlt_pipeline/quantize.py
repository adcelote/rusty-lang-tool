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


def _pack_matmul_nbits_4bit(
    weight_kn: np.ndarray, block_size: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Pack FP32 `[K, N]` weights into symmetric 4-bit `MatMulNBits` `(B_packed, scales)`.

    Matches `rten 0.28.0`'s `com.microsoft::MatMulNBits` contract exactly:
    - `B_packed`: `uint8` shape `[N, K // block_size, block_size // 2]` with even element in low
      nibble and odd element in high nibble, shifted by `zero_point = 8`.
    - `scales`: `float32` shape `[N, K // block_size]`.
    """
    k, n = weight_kn.shape
    assert k % block_size == 0, f"K={k} not divisible by block_size={block_size}"
    k_blocks = k // block_size
    # Transpose to [N, K_blocks, block_size]
    w = np.ascontiguousarray(weight_kn.T, dtype=np.float32).reshape(n, k_blocks, block_size)
    max_abs = np.max(np.abs(w), axis=-1, keepdims=True)
    # Symmetric 4-bit range [-7, +7] mapped to [1, 15] via zero_point=8 (never clips to -8).
    scales = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scales), -8, 7).astype(np.int16) + 8  # uint4 in [0, 15]
    q_u8 = q.astype(np.uint8)
    packed = (q_u8[..., 0::2] & 0x0F) | (q_u8[..., 1::2] << 4)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales.squeeze(-1))


def quantize_matmul_nbits_4bit(
    src: str,
    dst: str,
    *,
    block_size: int = 32,
    min_elements: int = 16_384,
    quantize_gather: bool = True,
    exclude_nodes: tuple[str, ...] = (),
) -> int:
    """Quantize constant-weight `MatMul` layers to 4-bit `com.microsoft::MatMulNBits` (FP32 acts).

    Optionally quantizes `Gather` embeddings to `UINT8` first (shrinking `roberta-large` word
    embeddings from `206 MB` FP32 to `51.5 MB` UINT8).
    """
    from onnx import helper

    assert block_size >= 16 and (block_size & (block_size - 1)) == 0, (
        f"block_size must be a power of two >= 16, got {block_size}"
    )
    if quantize_gather:
        quantize_dynamic(
            model_input=src,
            model_output=dst,
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["Gather"],
        )
        model = onnx.load(dst)
    else:
        model = onnx.load(src)

    inits = {init.name: init for init in model.graph.initializer}
    used_inits: set[str] = set()
    replaced = 0
    new_nodes = []
    exclude_set = set(exclude_nodes)

    for node in model.graph.node:
        if (
            node.op_type == "MatMul"
            and node.name not in exclude_set
            and len(node.input) == 2
            and node.input[1] in inits
        ):
            w_init = inits[node.input[1]]
            if (
                w_init.data_type == TensorProto.FLOAT
                and len(w_init.dims) == 2
                and w_init.dims[0] % block_size == 0
                and w_init.dims[0] * w_init.dims[1] >= min_elements
            ):
                k, n = int(w_init.dims[0]), int(w_init.dims[1])
                w_arr = numpy_helper.to_array(w_init)
                b_packed, scales = _pack_matmul_nbits_4bit(w_arr, block_size=block_size)
                b_name = f"{w_init.name}_nbits_b"
                s_name = f"{w_init.name}_nbits_s"
                model.graph.initializer.append(numpy_helper.from_array(b_packed, name=b_name))
                model.graph.initializer.append(numpy_helper.from_array(scales, name=s_name))
                nbits_node = helper.make_node(
                    "MatMulNBits",
                    inputs=[node.input[0], b_name, s_name],
                    outputs=list(node.output),
                    name=f"{node.name}_nbits",
                    domain="com.microsoft",
                    K=k,
                    N=n,
                    bits=4,
                    block_size=block_size,
                    accuracy_level=0,
                )
                new_nodes.append(nbits_node)
                replaced += 1
                continue
        new_nodes.append(node)
        for inp in node.input:
            used_inits.add(inp)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    # Remove replaced FP32 weight initializers that are no longer referenced.
    kept_inits = [
        init
        for init in model.graph.initializer
        if init.name in used_inits or init.name.endswith(("_nbits_b", "_nbits_s"))
    ]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)

    # Ensure com.microsoft opset import is present.
    if not any(opset.domain == "com.microsoft" for opset in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))

    onnx.save(model, dst)
    return replaced


def quantize_w8a32(
    src: str,
    dst: str,
    *,
    min_elements: int = 16_384,
    quantize_gather: bool = True,
    exclude_nodes: tuple[str, ...] = (),
) -> int:
    """Quantize constant-weight `MatMul` layers to per-channel symmetric INT8 with FP32 activations.

    Stores weights on disk as `INT8` (`~129 MB` for RoBERTa-base — identical to dynamic INT8) and
    inserts standard ONNX `DequantizeLinear(axis=1)` nodes before FP32 `MatMul`. `rten 0.28.0`
    folds `DequantizeLinear` once at load time and prepacks the FP32 GEMM weights, eliminating
    dynamic per-tensor activation quantization noise while preserving the `~129 MB` download size.
    """
    from onnx import helper

    if quantize_gather:
        quantize_dynamic(
            model_input=src,
            model_output=dst,
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["Gather"],
        )
        model = onnx.load(dst)
    else:
        model = onnx.load(src)

    inits = {init.name: init for init in model.graph.initializer}
    used_inits: set[str] = set()
    dequantized: dict[str, str] = {}
    replaced = 0
    new_nodes = []
    exclude_set = set(exclude_nodes)

    for node in model.graph.node:
        if (
            node.op_type == "MatMul"
            and node.name not in exclude_set
            and len(node.input) == 2
            and node.input[1] in inits
        ):
            w_init = inits[node.input[1]]
            if (
                w_init.data_type == TensorProto.FLOAT
                and len(w_init.dims) == 2
                and w_init.dims[0] * w_init.dims[1] >= min_elements
            ):
                w_name = w_init.name
                if w_name not in dequantized:
                    w_arr = numpy_helper.to_array(w_init).astype(np.float32)
                    max_abs = np.max(np.abs(w_arr), axis=0)
                    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
                    q_i8 = np.clip(np.rint(w_arr / scales[None, :]), -127, 127).astype(np.int8)
                    q_name = f"{w_name}_w8_q"
                    s_name = f"{w_name}_w8_s"
                    dq_out = f"{w_name}_w8_fp32"
                    model.graph.initializer.append(numpy_helper.from_array(q_i8, name=q_name))
                    model.graph.initializer.append(numpy_helper.from_array(scales, name=s_name))
                    dq_node = helper.make_node(
                        "DequantizeLinear",
                        inputs=[q_name, s_name],
                        outputs=[dq_out],
                        name=f"{node.name}_dequant_w8",
                        axis=1,
                    )
                    new_nodes.append(dq_node)
                    dequantized[w_name] = dq_out
                mm_node = helper.make_node(
                    "MatMul",
                    inputs=[node.input[0], dequantized[w_name]],
                    outputs=list(node.output),
                    name=node.name,
                )
                new_nodes.append(mm_node)
                used_inits.add(node.input[0])
                replaced += 1
                continue
        new_nodes.append(node)
        for inp in node.input:
            used_inits.add(inp)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    kept_inits = [
        init
        for init in model.graph.initializer
        if init.name in used_inits or init.name.endswith(("_w8_q", "_w8_s"))
    ]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)

    onnx.save(model, dst)
    return replaced


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize exported GECToR ONNX graph for rten.")
    parser.add_argument("--input", default=str(ONNX_FP32), help="FP32 ONNX input path")
    parser.add_argument("--output", default=str(ONNX_INT8), help="INT8/4-bit ONNX output path")
    parser.add_argument(
        "--mode",
        choices=("int8", "w8a32", "matmul-nbits-4"),
        default="int8",
        help="Quantization mode (`int8` MatMulInteger, `w8a32` INT8 weights + FP32 acts, or `matmul-nbits-4` 4-bit).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=32,
        help="Power-of-two K block size >= 16 for `matmul-nbits-4` (default 32).",
    )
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
        help="Skip quantizing large FP32 MatMul head(s) like `/label_proj_layer/MatMul`.",
    )
    args = parser.parse_args()

    from pathlib import Path

    src = Path(args.input)
    dst = Path(args.output)
    assert src.exists(), f"run export first; missing {src}"
    fp32 = src.stat().st_size / 1e6
    if args.mode == "w8a32":
        exclude = ("/label_proj_layer/MatMul",) if args.keep_fp32_heads else ()
        replaced = quantize_w8a32(str(src), str(dst), exclude_nodes=exclude)
        out_mb = dst.stat().st_size / 1e6
        out_mib = dst.stat().st_size / (1024 * 1024)
        print(
            f"wrote {dst} ({out_mb:.2f} MB / {out_mib:.2f} MiB, from {fp32:.1f} MB fp32; "
            f"mode=w8a32, replaced={replaced})"
        )
        return
    if args.mode == "matmul-nbits-4":
        exclude = ("/label_proj_layer/MatMul",) if args.keep_fp32_heads else ()
        replaced = quantize_matmul_nbits_4bit(
            str(src),
            str(dst),
            block_size=args.block_size,
            exclude_nodes=exclude,
        )
        out_mb = dst.stat().st_size / 1e6
        out_mib = dst.stat().st_size / (1024 * 1024)
        print(
            f"wrote {dst} ({out_mb:.2f} MB / {out_mib:.2f} MiB, from {fp32:.1f} MB fp32; "
            f"mode=matmul-nbits-4, block_size={args.block_size}, replaced={replaced})"
        )
        return

    per_channel = not args.no_per_channel
    shifted = quantize_model(
        str(src),
        str(dst),
        weight_type=args.weight_type,
        per_channel=per_channel,
        reduce_range=args.reduce_range,
        quantize_remaining_heads=not args.keep_fp32_heads,
    )
    int8 = dst.stat().st_size / 1e6
    print(
        f"wrote {dst} ({int8:.1f} MB, from {fp32:.1f} MB fp32; "
        f"weight_type={args.weight_type}, per_channel={per_channel}, "
        f"reduce_range={args.reduce_range}, shifted={shifted})"
    )


if __name__ == "__main__":
    main()

