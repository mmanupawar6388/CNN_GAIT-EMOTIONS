"""
Training Pipeline
=================
Handles model training, validation, checkpointing, and evaluation.
Includes early stopping, learning rate scheduling, and TensorBoard logging.
"""

import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from typing import Optional, Tuple
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from model.gait_cnn_lstm import GaitEmotionCNNLSTM


class Trainer:
    """
    Training manager for the Gait Emotion CNN-LSTM model.
    """

    def __init__(
        self,
        model: GaitEmotionCNNLSTM,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None,
        lr: float = config.LEARNING_RATE,
        weight_decay: float = config.WEIGHT_DECAY,
        num_epochs: int = config.NUM_EPOCHS,
        patience: int = config.PATIENCE,
        save_dir: str = config.MODEL_DIR,
    ):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.num_epochs = num_epochs
        self.patience = patience
        self.save_dir = save_dir

        # Loss function with label smoothing
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )

        # TensorBoard
        os.makedirs(config.LOGS_DIR, exist_ok=True)
        self.writer = SummaryWriter(log_dir=config.LOGS_DIR)

        # Training state
        self.best_val_loss = float("inf")
        self.best_val_acc = 0.0
        self.epochs_without_improvement = 0
        self.history = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [],
        }

        print(f"[Trainer] Device: {self.device}")
        print(f"[Trainer] Model parameters: {model.count_parameters():,}")
        print(f"[Trainer] Epochs: {num_epochs} | Patience: {patience}")

    def _train_epoch(self, epoch: int) -> Tuple[float, float]:
        """Train for one epoch. Returns (avg_loss, accuracy)."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (sequences, labels) in enumerate(self.train_loader):
            sequences = sequences.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(sequences)
            loss = self.criterion(logits, labels)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        avg_loss = total_loss / max(len(self.train_loader), 1)
        accuracy = correct / max(total, 1)
        return avg_loss, accuracy

    @torch.no_grad()
    def _validate(self) -> Tuple[float, float]:
        """Validate the model. Returns (avg_loss, accuracy)."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for sequences, labels in self.val_loader:
            sequences = sequences.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(sequences)
            loss = self.criterion(logits, labels)

            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        avg_loss = total_loss / max(len(self.val_loader), 1)
        accuracy = correct / max(total, 1)
        return avg_loss, accuracy

    def _save_checkpoint(self, epoch: int, val_loss: float, val_acc: float):
        """Save model checkpoint."""
        os.makedirs(self.save_dir, exist_ok=True)
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "config": {
                "num_classes": config.NUM_CLASSES,
                "frame_height": config.FRAME_HEIGHT,
                "frame_width": config.FRAME_WIDTH,
                "sequence_length": config.SEQUENCE_LENGTH,
                "emotion_classes": config.EMOTION_CLASSES,
                "cnn_filters": config.CNN_FILTERS,
                "lstm_hidden": config.LSTM_HIDDEN_SIZE,
                "lstm_layers": config.LSTM_NUM_LAYERS,
            },
        }
        path = os.path.join(self.save_dir, "best_gait_model.pth")
        torch.save(checkpoint, path)
        print(f"  💾 Checkpoint saved: val_acc={val_acc:.4f}")

    def train(self) -> dict:
        """
        Full training loop with validation, early stopping, and logging.

        Returns:
            Training history dictionary.
        """
        print("\n" + "=" * 60)
        print("  🏃 Starting Training — Gait Emotion Recognition")
        print("=" * 60)

        start_time = time.time()

        for epoch in range(1, self.num_epochs + 1):
            epoch_start = time.time()

            # Train
            train_loss, train_acc = self._train_epoch(epoch)

            # Validate
            val_loss, val_acc = self._validate()

            # Update scheduler
            self.scheduler.step()

            # Log metrics
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            self.writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
            self.writer.add_scalars("Accuracy", {"train": train_acc, "val": val_acc}, epoch)
            self.writer.add_scalar("LR", self.optimizer.param_groups[0]["lr"], epoch)

            elapsed = time.time() - epoch_start
            print(
                f"  Epoch {epoch:3d}/{self.num_epochs} │ "
                f"Loss: {train_loss:.4f}/{val_loss:.4f} │ "
                f"Acc: {train_acc:.4f}/{val_acc:.4f} │ "
                f"LR: {self.optimizer.param_groups[0]['lr']:.2e} │ "
                f"{elapsed:.1f}s"
            )

            # Check for improvement
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch, val_loss, val_acc)
            else:
                self.epochs_without_improvement += 1
                if self.epochs_without_improvement >= self.patience:
                    print(f"\n  ⏹ Early stopping at epoch {epoch} (patience={self.patience})")
                    break

        total_time = time.time() - start_time
        print(f"\n  ✅ Training complete in {total_time:.1f}s")
        print(f"  Best val accuracy: {self.best_val_acc:.4f}")

        self.writer.close()

        # Save training history
        history_path = os.path.join(self.save_dir, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

        return self.history

    @torch.no_grad()
    def evaluate(self) -> dict:
        """
        Evaluate model on the test set.

        Returns:
            Dictionary with test metrics and classification report.
        """
        if self.test_loader is None:
            print("No test loader provided.")
            return {}

        # Load best model
        checkpoint_path = os.path.join(self.save_dir, "best_gait_model.pth")
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"Loaded best model from epoch {checkpoint['epoch']}")

        self.model.eval()
        all_preds = []
        all_labels = []

        for sequences, labels in self.test_loader:
            sequences = sequences.to(self.device)
            logits = self.model(sequences)
            _, predicted = torch.max(logits, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        # Classification report
        report = classification_report(
            all_labels, all_preds,
            target_names=config.EMOTION_CLASSES,
            output_dict=True,
        )
        cm = confusion_matrix(all_labels, all_preds)

        print("\n" + "=" * 50)
        print("  📊 Test Set Evaluation")
        print("=" * 50)
        print(classification_report(
            all_labels, all_preds,
            target_names=config.EMOTION_CLASSES,
        ))
        print("Confusion Matrix:")
        print(cm)

        results = {
            "accuracy": float(report["accuracy"]),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
        }

        # Save results
        results_path = os.path.join(self.save_dir, "evaluation_results.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)

        return results
