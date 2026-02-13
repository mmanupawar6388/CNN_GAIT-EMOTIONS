"""
Model Comparison Script
=======================
Train and compare all available model architectures
on the same dataset, then produce a summary table.
"""

import os
import sys
import time
import json
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from model.gait_cnn_lstm import build_model, MODEL_REGISTRY
from model.train import Trainer
from preprocessing.data_pipeline import create_data_loaders


# Skip alias duplicates
UNIQUE_MODELS = {
    "cnn_lstm": "CNN-BiLSTM + Attention",
    "cnn_only": "CNN + 1D Temporal Conv",
    "pose_mlp": "Pose-MLP Baseline",
}


def compare_models(
    data_dir: str = config.PROCESSED_DIR,
    epochs: int = 20,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
    patience: int = 8,
):
    """
    Train each model architecture and collect results for comparison.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 65)
    print("  📊 Model Comparison — Emotional Gait Recognition")
    print("=" * 65)
    print(f"  Data:    {data_dir}")
    print(f"  Epochs:  {epochs}")
    print(f"  Device:  {device}")
    print(f"  Models:  {', '.join(UNIQUE_MODELS.keys())}")
    print()

    # Load data once
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dir=data_dir, batch_size=batch_size
    )

    results = {}

    for model_name, desc in UNIQUE_MODELS.items():
        print("\n" + "─" * 55)
        print(f"  🏗  Training: {model_name} ({desc})")
        print("─" * 55)

        model = build_model(model_name)
        param_count = model.count_parameters()

        start = time.time()

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            lr=lr,
            num_epochs=epochs,
            patience=patience,
            save_dir=os.path.join(config.MODEL_DIR, model_name),
        )

        history = trainer.train()
        eval_results = trainer.evaluate()
        elapsed = time.time() - start

        results[model_name] = {
            "description": desc,
            "parameters": param_count,
            "train_time_s": round(elapsed, 1),
            "best_val_acc": trainer.best_val_acc,
            "test_accuracy": eval_results.get("accuracy", 0),
            "classification_report": eval_results.get("classification_report", {}),
            "final_train_loss": history["train_loss"][-1] if history["train_loss"] else 0,
            "final_val_loss": history["val_loss"][-1] if history["val_loss"] else 0,
        }

    # ── Print comparison table ──
    print("\n\n" + "=" * 80)
    print("  📋 COMPARISON RESULTS")
    print("=" * 80)
    print(f"  {'Model':<15} {'Params':>10} {'Train Time':>12} {'Val Acc':>10} {'Test Acc':>10}")
    print("  " + "─" * 57)

    for name, r in results.items():
        params_str = f"{r['parameters']:,}"
        print(
            f"  {name:<15} {params_str:>10} {r['train_time_s']:>10.1f}s "
            f"{r['best_val_acc']:>9.2%} {r['test_accuracy']:>9.2%}"
        )

    # Determine best
    best_name = max(results, key=lambda k: results[k]["test_accuracy"])
    print(f"\n  🏆 Best model: {best_name} "
          f"(Test Accuracy: {results[best_name]['test_accuracy']:.2%})")

    # Save results
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    save_path = os.path.join(config.MODEL_DIR, "comparison_results.json")
    serializable = {}
    for k, v in results.items():
        serializable[k] = {key: val for key, val in v.items()
                           if key != "classification_report"}
    with open(save_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"  Results saved to: {save_path}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare all model architectures")
    parser.add_argument("--data", type=str, default=config.PROCESSED_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    compare_models(
        data_dir=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
    )
