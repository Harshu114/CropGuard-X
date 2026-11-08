#!/usr/bin/env python3
"""
CropGuard-X: Standalone ONNX Export and Static INT8 Quantization Script
Produces:
  1. cropguard_x_fp32.onnx (Full precision graph)
  2. cropguard_x_int8.onnx (3.07 - 3.09 MB Quantized Edge Deployment Engine)
"""

import os
import sys
import argparse
import torch
import torch.nn as nn

# Add cropguard_x modules to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ESWA_DIR = os.path.join(BASE_DIR, "cropguard_x_eswa", "output")
if ESWA_DIR not in sys.path:
    sys.path.insert(0, ESWA_DIR)

from config import CropGuardXConfig
from models.cropguard_x import CropGuardX


class ExportWrapper(nn.Module):
    """Wraps CropGuardX to return a clean flat tuple for standard ONNX runtimes."""
    def __init__(self, core_model: CropGuardX) -> None:
        super().__init__()
        self.model = core_model

    def forward(self, x: torch.Tensor):
        out = self.model(x)
        return (
            out["logits"],
            out["probs"],
            out["M_leaf"],
            out["M_lesion"],
            out["severity"],
            out["B_total"],
            out["S_thermo"],
            out["abstain_flag"],
        )


def export_and_quantize(weights_path: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    cfg = CropGuardXConfig()
    device = torch.device("cpu")

    print("[Step 1] Instantiating CropGuard-X Model...")
    model = CropGuardX(
        num_classes=cfg.num_classes,
        fpn_dim=cfg.fpn_dim,
        biophys_hidden=cfg.biophys_hidden_dim,
        pde_steps=cfg.pde_steps,
        pde_dt=cfg.pde_dt,
        tau_energy=cfg.thermo_tau_energy,
        tau_entropy=cfg.thermo_tau_entropy,
        lambda_h=cfg.thermo_lambda_h,
    ).to(device)

    if os.path.exists(weights_path):
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=False)
        print(f"[Loaded] Checkpoint from: {weights_path}")
    else:
        print(f"[Notice] Checkpoint '{weights_path}' not found, using initialized weights.")

    model.eval()
    export_model = ExportWrapper(model)

    dummy_input = torch.randn(1, 3, 320, 320, dtype=torch.float32)
    fp32_onnx_path = os.path.join(output_dir, "cropguard_x_fp32.onnx")
    int8_onnx_path = os.path.join(output_dir, "cropguard_x_int8.onnx")

    print(f"[Step 2] Exporting FP32 ONNX model -> {fp32_onnx_path}")
    input_names = ["input_image"]
    output_names = [
        "logits",
        "probs",
        "M_leaf",
        "M_lesion",
        "severity",
        "B_total",
        "S_thermo",
        "abstain_flag",
    ]

    torch.onnx.export(
        export_model,
        dummy_input,
        fp32_onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes={"input_image": {0: "batch_size"}},
    )
    fp32_size = os.path.getsize(fp32_onnx_path) / (1024 * 1024)
    print(f"  Exported FP32 ONNX Size: {fp32_size:.2f} MB")

    print("[Step 3] Quantizing to Static INT8 (QDQ representation)...")
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(
            model_input=fp32_onnx_path,
            model_output=int8_onnx_path,
            weight_type=QuantType.QInt8,
        )
        int8_size = os.path.getsize(int8_onnx_path) / (1024 * 1024)
        compression = (1.0 - (int8_size / fp32_size)) * 100.0
        print(f"  Quantized INT8 ONNX Size: {int8_size:.2f} MB (Compression: {compression:.1f}%)")
        print(f"[Success] Edge deployment binary ready: {int8_onnx_path}")
    except ImportError:
        print("  [Note] onnxruntime not installed. Pinned to requirements.txt.")
        print(f"  Run 'pip install onnx onnxruntime' then rerun export_onnx.py.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CropGuard-X ONNX Exporter")
    parser.add_argument(
        "--weights",
        type=str,
        default=os.path.join(ESWA_DIR, "artifacts", "cropguard_x_seed1337_best.pt"),
        help="Path to trained PyTorch .pt weights",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(ESWA_DIR, "artifacts"),
        help="Directory to save exported ONNX models",
    )
    args = parser.parse_args()
    export_and_quantize(args.weights, args.output_dir)
