"""
Export SuperPoint backbone to ONNX for optimised inference.
============================================================
Exports the SuperPoint CNN backbone (pre-NMS) to ONNX opset 11
with dynamic spatial axes so it works at any input resolution.

The backbone outputs (semi, desc) are decoded to keypoints in
Python via src/superpoint_backbone.py::decode_keypoints().

Usage:
    python scripts/export_onnx.py
    python scripts/export_onnx.py --fp16       # also save FP16 version
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.superpoint_backbone import SuperPointBackbone, load_from_lightglue_checkpoint
from src.config import Config


def export_fp32(model: torch.nn.Module, dummy: torch.Tensor, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        traced = torch.jit.trace(model, (dummy,), strict=False)
    torch.onnx.export(
        traced, (dummy,), str(out_path),
        opset_version=11,
        input_names=["image"],
        output_names=["semi", "desc"],
        dynamic_axes={
            "image": {2: "height", 3: "width"},
            "semi":  {2: "Hc",    3: "Wc"},
            "desc":  {2: "Hc",    3: "Wc"},
        },
        do_constant_folding=True,
        export_params=True,
        dynamo=False,
    )
    print(f"  FP32 ONNX saved -> {out_path}")


def convert_fp16(fp32_path: Path, fp16_path: Path) -> None:
    try:
        import onnx
        from onnx import numpy_helper, TensorProto
        import numpy as np
    except ImportError:
        print("  [WARN] onnx package missing -- skipping FP16 conversion.")
        return
    model = onnx.load(str(fp32_path))
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            data = numpy_helper.to_array(init).astype(np.float16)
            init.CopyFrom(numpy_helper.from_array(data, name=init.name))
    for t in list(model.graph.input) + list(model.graph.output):
        if t.type.tensor_type.elem_type == TensorProto.FLOAT:
            t.type.tensor_type.elem_type = TensorProto.FLOAT16
    onnx.checker.check_model(model)
    onnx.save(model, str(fp16_path))
    print(f"  FP16 ONNX saved -> {fp16_path}")


def quantize_int8(fp32_path: Path, int8_path: Path) -> None:
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        print("  [WARN] onnxruntime.quantization missing -- skipping INT8.")
        return
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
    size_fp32 = fp32_path.stat().st_size // 1024
    size_int8 = int8_path.stat().st_size // 1024
    print(f"  INT8 ONNX saved -> {int8_path}  "
          f"({size_fp32} KB -> {size_int8} KB, {size_fp32/size_int8:.1f}x smaller)")


def validate(onnx_path: Path, dummy_np) -> None:
    try:
        import onnxruntime as ort
    except ImportError:
        return
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    semi, desc = sess.run(["semi", "desc"],
                          {sess.get_inputs()[0].name: dummy_np})
    print(f"  Validated: semi={semi.shape}  desc={desc.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SuperPoint to ONNX")
    parser.add_argument("--input-h", type=int, default=480)
    parser.add_argument("--input-w", type=int, default=640)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--int8", action="store_true",
                        help="Also export INT8 quantized model (default: True)")
    args = parser.parse_args()
    do_int8 = args.int8 or not args.fp16  # int8 by default

    cfg = Config(onnx_input_h=args.input_h, onnx_input_w=args.input_w)
    out_dir = cfg.onnx_dir
    fp32_path = out_dir / "superpoint_dynamic.onnx"
    fp16_path = out_dir / "superpoint_fp16.onnx"
    int8_path = out_dir / "superpoint_int8.onnx"

    print(f"\n{'='*55}")
    print("  SuperPoint ONNX Export")
    print(f"{'='*55}")
    print(f"  Input size : {args.input_h} x {args.input_w}")
    print(f"  FP16       : {args.fp16}")
    print(f"  INT8       : {do_int8}\n")

    print("  Loading pretrained SuperPoint weights...")
    backbone = SuperPointBackbone().eval()
    backbone = load_from_lightglue_checkpoint(backbone)

    dummy = torch.randn(1, 1, args.input_h, args.input_w).clamp(0, 1)

    print("  Exporting FP32 ONNX...")
    export_fp32(backbone, dummy, fp32_path)

    if args.fp16:
        print("  Converting FP16...")
        convert_fp16(fp32_path, fp16_path)

    if do_int8:
        print("  Quantizing INT8...")
        quantize_int8(fp32_path, int8_path)

    print("\n  Validating FP32...")
    validate(fp32_path, dummy.numpy())

    print(f"\n{'='*55}")
    print("  Export complete.")
    print(f"  Models in: {out_dir}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
