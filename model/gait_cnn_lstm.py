"""
Gait Emotion CNN-LSTM Model
============================
Hybrid architecture combining:
  - CNN feature extractor (per-frame spatial features)
  - Bidirectional LSTM (temporal gait dynamics)
  - Fully connected classifier (emotion prediction)

Input:  (batch, seq_len, 1, H, W) — silhouette sequences
Output: (batch, num_classes) — emotion logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class CNNFeatureExtractor(nn.Module):
    """
    Per-frame CNN feature extractor.
    Processes each silhouette frame independently to extract spatial features.
    """

    def __init__(self, in_channels: int = 1, filters: list = None):
        super().__init__()
        if filters is None:
            filters = config.CNN_FILTERS

        layers = []
        prev_channels = in_channels
        for i, f in enumerate(filters):
            layers.extend([
                nn.Conv2d(prev_channels, f, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(f),
                nn.ReLU(inplace=True),
                nn.Conv2d(f, f, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(f),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Dropout2d(0.2 if i < len(filters) - 1 else 0.3),
            ])
            prev_channels = f

        self.features = nn.Sequential(*layers)

        # Compute output feature size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, config.FRAME_HEIGHT, config.FRAME_WIDTH)
            out = self.features(dummy)
            self.feature_size = out.view(1, -1).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(self.feature_size, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(config.DROPOUT_RATE),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, H, W)
        Returns:
            features: (batch, 256)
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class TemporalLSTM(nn.Module):
    """
    Bidirectional LSTM for capturing temporal dynamics of gait patterns.
    """

    def __init__(
        self,
        input_size: int = 256,
        hidden_size: int = config.LSTM_HIDDEN_SIZE,
        num_layers: int = config.LSTM_NUM_LAYERS,
        dropout: float = config.DROPOUT_RATE,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.layer_norm = nn.LayerNorm(hidden_size * 2)
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, 256)
        Returns:
            context: (batch, hidden_size * 2) — attention-weighted output
        """
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)
        lstm_out = self.layer_norm(lstm_out)

        # Temporal attention mechanism
        attn_weights = self.attention(lstm_out)  # (batch, seq_len, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)  # (batch, hidden*2)

        return context


class GaitEmotionCNNLSTM(nn.Module):
    """
    Complete CNN-LSTM model for gait-based emotion recognition.

    Architecture:
        Frame → CNN Feature Extractor → Sequence of features
        → Bidirectional LSTM with Attention → Classifier → Emotion
    """

    def __init__(
        self,
        num_classes: int = config.NUM_CLASSES,
        cnn_filters: list = None,
        lstm_hidden: int = config.LSTM_HIDDEN_SIZE,
        lstm_layers: int = config.LSTM_NUM_LAYERS,
        dropout: float = config.DROPOUT_RATE,
    ):
        super().__init__()
        self.cnn = CNNFeatureExtractor(in_channels=1, filters=cnn_filters)
        self.temporal = TemporalLSTM(
            input_size=256,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, num_classes),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Apply Kaiming initialization to conv/linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, 1, H, W) — silhouette sequence
        Returns:
            logits: (batch, num_classes)
        """
        batch_size, seq_len = x.shape[0], x.shape[1]

        # Process each frame through CNN
        x = x.view(batch_size * seq_len, 1, config.FRAME_HEIGHT, config.FRAME_WIDTH)
        cnn_features = self.cnn(x)  # (batch*seq, 256)
        cnn_features = cnn_features.view(batch_size, seq_len, -1)  # (batch, seq, 256)

        # Temporal modeling
        temporal_features = self.temporal(cnn_features)  # (batch, hidden*2)

        # Classification
        logits = self.classifier(temporal_features)  # (batch, num_classes)
        return logits

    def predict(self, x: torch.Tensor) -> tuple:
        """
        Predict emotion from a silhouette sequence.

        Returns:
            (predicted_class_idx, confidence, class_probabilities)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
            confidence, predicted = torch.max(probs, dim=1)
            return predicted.item(), confidence.item(), probs.squeeze().cpu().numpy()

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class GaitEmotionCNNOnly(nn.Module):
    """
    CNN-only model for gait-based emotion recognition (no LSTM).

    Architecture:
        Frame → CNN Feature Extractor → Temporal Average Pooling
        → 1D Conv Temporal Block → Classifier → Emotion

    Lighter and faster than CNN-LSTM; useful when temporal dynamics
    are less critical or for quicker experimentation.

    Input:  (batch, seq_len, 1, H, W) — silhouette sequences
    Output: (batch, num_classes) — emotion logits
    """

    def __init__(
        self,
        num_classes: int = config.NUM_CLASSES,
        cnn_filters: list = None,
        dropout: float = config.DROPOUT_RATE,
    ):
        super().__init__()
        self.cnn = CNNFeatureExtractor(in_channels=1, filters=cnn_filters)

        # Lightweight 1D temporal convolution block over the frame-feature sequence
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),                      # → (batch, 128, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, 1, H, W)
        Returns:
            logits: (batch, num_classes)
        """
        batch_size, seq_len = x.shape[0], x.shape[1]

        # Per-frame CNN features
        x = x.view(batch_size * seq_len, 1, config.FRAME_HEIGHT, config.FRAME_WIDTH)
        cnn_features = self.cnn(x)                            # (B*T, 256)
        cnn_features = cnn_features.view(batch_size, seq_len, -1)  # (B, T, 256)

        # 1D temporal conv expects (B, C, T)
        cnn_features = cnn_features.permute(0, 2, 1)         # (B, 256, T)
        temporal_out = self.temporal_conv(cnn_features)        # (B, 128, 1)
        temporal_out = temporal_out.squeeze(-1)                # (B, 128)

        logits = self.classifier(temporal_out)
        return logits

    def predict(self, x: torch.Tensor) -> tuple:
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
            confidence, predicted = torch.max(probs, dim=1)
            return predicted.item(), confidence.item(), probs.squeeze().cpu().numpy()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class GaitEmotionPoseMLP(nn.Module):
    """
    Pose-MLP baseline for gait-based emotion recognition.

    Architecture:
        Frame → Spatial Grid Pooling (pseudo-pose descriptor)
        → Per-frame MLP → Temporal Average → Classifier → Emotion

    The lightest model. Divides each silhouette into a grid and
    computes region-wise density features, mimicking coarse pose
    information without explicit pose estimation.

    Input:  (batch, seq_len, 1, H, W) — silhouette sequences
    Output: (batch, num_classes) — emotion logits
    """

    def __init__(
        self,
        num_classes: int = config.NUM_CLASSES,
        grid_h: int = 8,
        grid_w: int = 4,
        dropout: float = config.DROPOUT_RATE,
    ):
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.grid_features = grid_h * grid_w  # 32 spatial bins

        # Adaptive pool to fixed grid regardless of input resolution
        self.spatial_pool = nn.AdaptiveAvgPool2d((grid_h, grid_w))

        # Per-frame MLP: grid features → embedding
        self.frame_mlp = nn.Sequential(
            nn.Linear(self.grid_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )

        # Classifier on temporally-averaged embeddings
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, 1, H, W)
        Returns:
            logits: (batch, num_classes)
        """
        batch_size, seq_len = x.shape[0], x.shape[1]

        # Flatten batch and time
        x = x.view(batch_size * seq_len, 1, config.FRAME_HEIGHT, config.FRAME_WIDTH)

        # Spatial grid pooling → pseudo-pose descriptor
        grid = self.spatial_pool(x)                       # (B*T, 1, grid_h, grid_w)
        grid = grid.view(batch_size * seq_len, -1)        # (B*T, 32)

        # Per-frame MLP
        frame_emb = self.frame_mlp(grid)                  # (B*T, 64)
        frame_emb = frame_emb.view(batch_size, seq_len, -1)  # (B, T, 64)

        # Temporal average pooling
        temporal_avg = frame_emb.mean(dim=1)              # (B, 64)

        logits = self.classifier(temporal_avg)
        return logits

    def predict(self, x: torch.Tensor) -> tuple:
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
            confidence, predicted = torch.max(probs, dim=1)
            return predicted.item(), confidence.item(), probs.squeeze().cpu().numpy()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ──────────────────────────────────────────────
# Model Factory
# ──────────────────────────────────────────────

MODEL_REGISTRY = {
    "cnn_lstm": GaitEmotionCNNLSTM,
    "gait_cnn_lstm": GaitEmotionCNNLSTM,   # alias
    "cnn_only": GaitEmotionCNNOnly,
    "pose_mlp": GaitEmotionPoseMLP,
}


def build_model(name: str = "cnn_lstm", **kwargs) -> nn.Module:
    """
    Factory function to build a model by name.

    Args:
        name: One of 'cnn_lstm', 'cnn_only', 'pose_mlp'.
        **kwargs: Forwarded to the model constructor.

    Returns:
        Instantiated model.
    """
    name = name.lower().replace("-", "_")
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name](**kwargs)

