"""
Configuration settings for the Emotional Gait Recognition System.
"""
import os

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RAW_VIDEOS_DIR = os.path.join(DATASET_DIR, "raw_videos")
PROCESSED_DIR = os.path.join(DATASET_DIR, "processed")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# ──────────────────────────────────────────────
# Emotion Categories
# ──────────────────────────────────────────────
EMOTION_CLASSES = ["happy", "sad", "angry", "neutral"]
NUM_CLASSES = len(EMOTION_CLASSES)

# ──────────────────────────────────────────────
# Video / Frame Settings
# ──────────────────────────────────────────────
FRAME_HEIGHT = 128          # Resized frame height
FRAME_WIDTH = 64            # Resized frame width
SEQUENCE_LENGTH = 30        # Number of frames per gait sequence
FPS = 15                    # Frames per second for video capture

# ──────────────────────────────────────────────
# Silhouette Extraction
# ──────────────────────────────────────────────
BG_SUBTRACTOR = "MOG2"      # Background subtractor: MOG2 or KNN
MORPH_KERNEL_SIZE = 5       # Morphological kernel size
CONTOUR_AREA_THRESHOLD = 500  # Min contour area to keep

# ──────────────────────────────────────────────
# Model Hyperparameters
# ──────────────────────────────────────────────
CNN_FILTERS = [32, 64, 128]        # Conv layer filter counts
LSTM_HIDDEN_SIZE = 256             # LSTM hidden units
LSTM_NUM_LAYERS = 2                # LSTM layers
DROPOUT_RATE = 0.4                 # Dropout probability
LEARNING_RATE = 1e-3               # Adam learning rate
WEIGHT_DECAY = 1e-4                # L2 regularization
BATCH_SIZE = 8                     # Training batch size
NUM_EPOCHS = 50                    # Training epochs
PATIENCE = 10                      # Early stopping patience

# ──────────────────────────────────────────────
# API Settings
# ──────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
MODEL_CHECKPOINT = os.path.join(MODEL_DIR, "best_gait_model.pth")

# ──────────────────────────────────────────────
# Create directories
# ──────────────────────────────────────────────
for d in [DATASET_DIR, RAW_VIDEOS_DIR, PROCESSED_DIR, MODEL_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

for emotion in EMOTION_CLASSES:
    os.makedirs(os.path.join(RAW_VIDEOS_DIR, emotion), exist_ok=True)
