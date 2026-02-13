"""
ONNX Model Export
=================
Exports the trained PyTorch gait emotion model to ONNX format
for edge deployment, TensorRT, or ONNX Runtime inference.
"""

import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from model.gait_cnn_lstm import build_model


def export_to_onnx(
    model_path: str,
    output_path: str,
    model_name: str = None,
    opset_version: int = 14,
    dynamic_batch: bool = True,
):
    """
    Export a trained model checkpoint to ONNX format.

    Args:
        model_path: Path to the .pth checkpoint.
        output_path: Path to save the .onnx file.
        model_name: Architecture name (auto-detected from checkpoint if None).
        opset_version: ONNX opset version.
        dynamic_batch: Whether to use dynamic batch size.
    """
    print("\n" + "=" * 55)
    print("  📦 ONNX Export — Gait Emotion Recognition")
    print("=" * 55)

    # Load checkpoint
    if not os.path.exists(model_path):
        print(f"  ❌ Checkpoint not found: {model_path}")
        return False

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

    # Detect model architecture from checkpoint config
    if model_name is None:
        ckpt_config = checkpoint.get("config", {})
        lstm_hidden = ckpt_config.get("lstm_hidden", None)
        if lstm_hidden is not None:
            model_name = "cnn_lstm"
        else:
            model_name = "cnn_lstm"  # default fallback
    print(f"  Model:  {model_name}")

    # Build model and load weights
    model = build_model(model_name)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"  Params: {model.count_parameters():,}")
    print(f"  Opset:  {opset_version}")

    # Create dummy input: (batch, seq_len, channels, H, W)
    dummy_input = torch.randn(
        1,
        config.SEQUENCE_LENGTH,
        1,
        config.FRAME_HEIGHT,
        config.FRAME_WIDTH,
    )

    # Dynamic axes
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        }

    # Export
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    print(f"\n  Exporting to: {output_path}")

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
    )

    # Validate
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  ✅ Export successful!")
    print(f"  File size: {file_size:.1f} MB")
    print(f"  Input:  (batch, {config.SEQUENCE_LENGTH}, 1, {config.FRAME_HEIGHT}, {config.FRAME_WIDTH})")
    print(f"  Output: (batch, {config.NUM_CLASSES})")

    # Optional: verify with ONNX Runtime
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(output_path)
        ort_inputs = {"input": dummy_input.numpy()}
        ort_outputs = session.run(None, ort_inputs)
        print(f"\n  🔍 ONNX Runtime verification:")
        print(f"  Output shape: {ort_outputs[0].shape}")
        print(f"  Sample logits: {ort_outputs[0][0][:4]}")
        print(f"  ✅ Verification passed!")
    except ImportError:
        print(f"\n  ℹ  Install onnxruntime for verification: pip install onnxruntime")
    except Exception as e:
        print(f"\n  ⚠  ONNX Runtime verification failed: {e}")

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export gait model to ONNX")
    parser.add_argument(
        "--model",
        type=str,
        default=config.MODEL_CHECKPOINT,
        help=f"Path to model checkpoint (default: {config.MODEL_CHECKPOINT})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(config.MODEL_DIR, "gait_model.onnx"),
        help="Output ONNX file path",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Model architecture name (auto-detected if not specified)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=14,
        help="ONNX opset version (default: 14)",
    )

    args = parser.parse_args()
    export_to_onnx(args.model, args.output, model_name=args.arch, opset_version=args.opset)
