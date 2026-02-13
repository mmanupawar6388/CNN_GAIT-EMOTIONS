"""
Data Pipeline
=============
PyTorch Dataset and DataLoader for gait silhouette sequences.
Handles loading, padding/truncating to fixed sequence length,
and augmentation.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from typing import Tuple, Optional, List
import sys
import random
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class GaitDataset(Dataset):
    """
    PyTorch Dataset for gait silhouette sequences.

    Each sample is a sequence of binary silhouette frames
    with a corresponding emotion label.
    """

    def __init__(
        self,
        data_dir: str = config.PROCESSED_DIR,
        sequence_length: int = config.SEQUENCE_LENGTH,
        augment: bool = False,
    ):
        self.data_dir = data_dir
        self.sequence_length = sequence_length
        self.augment = augment
        self.samples: List[Tuple[str, int]] = []  # (file_path, label_idx)

        # Build sample list
        for label_idx, emotion in enumerate(config.EMOTION_CLASSES):
            emotion_dir = os.path.join(data_dir, emotion)
            if not os.path.exists(emotion_dir):
                continue
            for fname in os.listdir(emotion_dir):
                if fname.endswith(".npy"):
                    self.samples.append(
                        (os.path.join(emotion_dir, fname), label_idx)
                    )

        print(f"[GaitDataset] Loaded {len(self.samples)} samples from {data_dir}")
        for emotion in config.EMOTION_CLASSES:
            count = sum(1 for _, l in self.samples if l == config.EMOTION_CLASSES.index(emotion))
            print(f"  • {emotion}: {count}")

    def __len__(self) -> int:
        return len(self.samples)

    def _pad_or_truncate(self, frames: np.ndarray) -> np.ndarray:
        """Ensure sequence has exactly `sequence_length` frames."""
        n = len(frames)
        if n == self.sequence_length:
            return frames
        elif n > self.sequence_length:
            # Sample evenly spaced frames
            indices = np.linspace(0, n - 1, self.sequence_length, dtype=int)
            return frames[indices]
        else:
            # Repeat last frame to pad
            pad_count = self.sequence_length - n
            padding = np.repeat(frames[-1:], pad_count, axis=0)
            return np.concatenate([frames, padding], axis=0)

    def _augment(self, frames: np.ndarray) -> np.ndarray:
        """Apply data augmentation to frame sequence."""
        augmented = frames.copy()

        # Random horizontal flip
        if random.random() > 0.5:
            augmented = augmented[:, :, ::-1].copy()

        # Random temporal jitter (shift start position)
        if random.random() > 0.5 and len(augmented) > 3:
            shift = random.randint(0, min(3, len(augmented) - 1))
            augmented = np.roll(augmented, shift, axis=0)

        # Random brightness variation
        if random.random() > 0.5:
            factor = random.uniform(0.8, 1.2)
            augmented = np.clip(augmented * factor, 0, 255).astype(np.uint8)

        # Random slight rotation per frame
        if random.random() > 0.7:
            angle = random.uniform(-5, 5)
            h, w = augmented.shape[1], augmented.shape[2]
            M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
            for i in range(len(augmented)):
                augmented[i] = cv2.warpAffine(augmented[i], M, (w, h))

        return augmented

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        file_path, label = self.samples[idx]
        frames = np.load(file_path)  # Shape: (N, H, W)

        # Pad or truncate to fixed length
        frames = self._pad_or_truncate(frames)

        # Augment if training
        if self.augment:
            frames = self._augment(frames)

        # Normalize to [0, 1] and add channel dimension → (T, 1, H, W)
        frames = frames.astype(np.float32) / 255.0
        frames = np.expand_dims(frames, axis=1)

        return torch.tensor(frames, dtype=torch.float32), label


def create_data_loaders(
    data_dir: str = config.PROCESSED_DIR,
    batch_size: int = config.BATCH_SIZE,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test DataLoaders.

    Args:
        data_dir: Path to processed silhouette data.
        batch_size: Batch size for training.
        train_ratio: Fraction of data for training.
        val_ratio: Fraction of data for validation.
        num_workers: Number of data loading workers.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    full_dataset = GaitDataset(data_dir, augment=False)

    total = len(full_dataset)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    test_size = total - train_size - val_size

    train_set, val_set, test_set = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )

    # Enable augmentation for training set
    train_dataset_aug = GaitDataset(data_dir, augment=True)
    train_indices = train_set.indices
    train_subset = torch.utils.data.Subset(train_dataset_aug, train_indices)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        drop_last=True, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True,
    )

    print(f"\n[DataLoaders] Train: {train_size} | Val: {val_size} | Test: {test_size}")
    return train_loader, val_loader, test_loader
