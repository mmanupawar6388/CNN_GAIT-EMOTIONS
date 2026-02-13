"""
Helper Utilities
================
Common utility functions shared across the project.
"""

import os
import sys
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def plot_training_history(history_path: str = None, save_path: str = None):
    """
    Plot training/validation loss and accuracy curves.

    Args:
        history_path: Path to training_history.json
        save_path: Path to save the plot image
    """
    if history_path is None:
        history_path = os.path.join(config.MODEL_DIR, "training_history.json")

    if not os.path.exists(history_path):
        print(f"No training history found at {history_path}")
        return

    with open(history_path) as f:
        history = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    ax1.plot(history["train_loss"], label="Train", color="#667eea", linewidth=2)
    ax1.plot(history["val_loss"], label="Validation", color="#f093fb", linewidth=2)
    ax1.set_title("Loss", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(history["train_acc"], label="Train", color="#667eea", linewidth=2)
    ax2.plot(history["val_acc"], label="Validation", color="#f093fb", linewidth=2)
    ax2.set_title("Accuracy", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(config.MODEL_DIR, "training_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Training curves saved to {save_path}")
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray = None,
    results_path: str = None,
    save_path: str = None,
):
    """
    Plot confusion matrix heatmap.

    Args:
        cm: Confusion matrix array
        results_path: Path to evaluation_results.json
        save_path: Path to save the plot
    """
    if cm is None:
        if results_path is None:
            results_path = os.path.join(config.MODEL_DIR, "evaluation_results.json")
        if not os.path.exists(results_path):
            print("No evaluation results found.")
            return
        with open(results_path) as f:
            results = json.load(f)
        cm = np.array(results["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="RdPu",
        xticklabels=config.EMOTION_CLASSES,
        yticklabels=config.EMOTION_CLASSES,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(config.MODEL_DIR, "confusion_matrix.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Confusion matrix saved to {save_path}")
    plt.close()


def get_system_info() -> dict:
    """Get system and environment info for debugging."""
    info = {
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "num_gpus": torch.cuda.device_count(),
    }
    return info
