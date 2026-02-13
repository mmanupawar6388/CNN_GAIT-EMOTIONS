"""
Training Script
===============
Main entry point to train the Gait Emotion Recognition model.
Supports multiple architectures: cnn_lstm, cnn_only, pose_mlp.
Can generate synthetic data if no real data is available.
"""

import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from model.gait_cnn_lstm import build_model, MODEL_REGISTRY
from model.train import Trainer
from preprocessing.data_pipeline import create_data_loaders
from scripts.generate_synthetic_data import generate_synthetic_dataset


ARCH_DESCRIPTIONS = {
    "cnn_lstm": "CNN-BiLSTM with Temporal Attention",
    "gait_cnn_lstm": "CNN-BiLSTM with Temporal Attention",  # alias
    "cnn_only": "CNN + 1D Temporal Conv (no LSTM)",
    "pose_mlp": "Pose-MLP Baseline (grid pooling + MLP)",
}


def main():
    parser = argparse.ArgumentParser(
        description="Train the Gait Emotion Recognition Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/run_training.py --model cnn_lstm --epochs 50\n"
            "  python scripts/run_training.py --model cnn_only --data dataset/processed_real --epochs 25\n"
            "  python scripts/run_training.py --model pose_mlp --data dataset/raw_videos --epochs 25\n"
            "  python scripts/run_training.py --generate-data --samples 30\n"
        ),
    )

    # ── Model selection ──
    parser.add_argument(
        "--model",
        type=str,
        default="cnn_lstm",
        help=f"Model architecture (default: cnn_lstm). "
             f"Options: {', '.join(MODEL_REGISTRY.keys())}",
    )

    # ── Data source ──
    parser.add_argument(
        "--data",
        type=str,
        default=config.PROCESSED_DIR,
        help="Path to processed data directory containing emotion subfolders "
             "with .npy files. If pointing to raw_videos, silhouettes will be "
             f"extracted first. (default: {config.PROCESSED_DIR})",
    )

    # ── Data generation ──
    parser.add_argument(
        "--generate-data",
        action="store_true",
        help="Generate synthetic training data before training",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=25,
        help="Samples per emotion class for synthetic data (default: 25)",
    )

    # ── Training hyperparameters ──
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS,
                        help=f"Training epochs (default: {config.NUM_EPOCHS})")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE,
                        help=f"Batch size (default: {config.BATCH_SIZE})")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE,
                        help=f"Learning rate (default: {config.LEARNING_RATE})")
    parser.add_argument("--patience", type=int, default=config.PATIENCE,
                        help=f"Early stopping patience (default: {config.PATIENCE})")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto, cpu, cuda (default: auto)",
    )
    parser.add_argument(
        "--use_attention",
        action="store_true",
        default=True,
        help="Use temporal attention (default: True, applies to cnn_lstm/gait_cnn_lstm)",
    )
    parser.add_argument(
        "--save_best",
        action="store_true",
        default=True,
        help="Save best model checkpoint (default: True)",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        default=False,
        help="Run evaluation only (skip training), requires --model_path",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=config.MODEL_CHECKPOINT,
        help=f"Path to model checkpoint for evaluation (default: {config.MODEL_CHECKPOINT})",
    )

    args = parser.parse_args()
    model_name = args.model.lower().replace("-", "_")
    data_dir = os.path.abspath(args.data)

    print("\n" + "=" * 60)
    print("  🧠 Emotional Gait Recognition — Training Pipeline")
    print("=" * 60)
    print(f"  Model:  {model_name}  ({ARCH_DESCRIPTIONS.get(model_name, '?')})")
    print(f"  Data:   {data_dir}")
    print(f"  Epochs: {args.epochs}  |  Batch: {args.batch_size}  |  LR: {args.lr}")

    # ── Step 1: Generate synthetic data if requested ──
    if args.generate_data:
        generate_synthetic_dataset(args.samples, data_dir)

    # ── Step 1b: Auto-extract silhouettes if pointing at raw videos ──
    # Detect whether data_dir contains video files instead of .npy
    has_npy = False
    has_videos = False
    for emotion in config.EMOTION_CLASSES:
        edir = os.path.join(data_dir, emotion)
        if not os.path.isdir(edir):
            continue
        for f in os.listdir(edir):
            if f.endswith(".npy"):
                has_npy = True
            if f.endswith((".mp4", ".avi", ".mov", ".mkv", ".wmv")):
                has_videos = True

    if has_videos and not has_npy:
        print("\n🎬 Raw videos detected — extracting silhouettes first...")
        from preprocessing.silhouette_extractor import SilhouetteExtractor
        extractor = SilhouetteExtractor()
        processed_dir = data_dir + "_processed"
        stats = extractor.process_dataset(data_dir, processed_dir)
        print(f"  Extracted {stats['total_frames']} frames from "
              f"{stats['successful']}/{stats['total_videos']} videos")
        data_dir = processed_dir
    elif not has_npy and not has_videos:
        print("\n⚠ No training data found!")
        print("  Options:")
        print("  1. Place videos in dataset/raw_videos/{happy,sad,angry,neutral}/")
        print("  2. Place .npy files in dataset/processed/{happy,sad,angry,neutral}/")
        print("  3. Run with --generate-data to create synthetic data")
        print(f"\n  Example: python scripts/run_training.py --generate-data --samples 25")
        return

    # ── Step 2: Create data loaders ──
    print("\n📦 Loading dataset...")
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dir=data_dir,
        batch_size=args.batch_size,
    )

    # ── Step 3: Build model ──
    print(f"\n🏗 Building model: {model_name}")
    model = build_model(model_name)
    arch_desc = ARCH_DESCRIPTIONS.get(model_name, model_name)
    print(f"  Architecture: {arch_desc}")
    if args.use_attention and model_name in ("cnn_lstm", "gait_cnn_lstm"):
        print(f"  Attention:    ✅ Temporal attention enabled")
    print(f"  Parameters:   {model.count_parameters():,}")

    # ── Step 4: Setup device ──
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # ── Evaluate-only mode ──
    if args.evaluate:
        print(f"\n📋 Evaluate-only mode")
        model_path = args.model_path
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            print(f"  Loaded: {model_path}")
        else:
            print(f"  ❌ Checkpoint not found: {model_path}")
            return

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
        )
        results = trainer.evaluate()

        print("\n" + "=" * 60)
        print("  ✅ Evaluation Complete!")
        print("=" * 60)
        return

    # ── Step 5: Train ──
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        lr=args.lr,
        num_epochs=args.epochs,
        patience=args.patience,
    )

    history = trainer.train()

    # ── Step 6: Evaluate ──
    results = trainer.evaluate()

    print("\n" + "=" * 60)
    print("  ✅ Training Pipeline Complete!")
    print("=" * 60)
    print(f"  Model:     {model_name}")
    print(f"  Saved to:  {config.MODEL_CHECKPOINT}")
    print(f"  Start API: python -m api.app")
    print(f"  Open docs: http://localhost:{config.API_PORT}/docs")


if __name__ == "__main__":
    main()
