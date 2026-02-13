# 🧠 Emotional Gait Recognition System

> **CNN-LSTM powered real-time emotional gait recognition** — Classifies walking patterns into **Happy**, **Sad**, **Angry**, and **Neutral** emotions using silhouette-based deep learning.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?logo=opencv&logoColor=white)

---

## 📐 Architecture

```
Input Video → Silhouette Extraction (OpenCV) → Frame Sequences
    ↓
CNN Feature Extractor (per-frame spatial features)
    ↓
Bidirectional LSTM with Temporal Attention
    ↓
MLP Classifier → Emotion: {Happy, Sad, Angry, Neutral}
```

### Model Details
- **CNN Backbone**: 3-layer ConvNet (32→64→128 filters) with BatchNorm + MaxPool
- **Temporal Model**: 2-layer Bidirectional LSTM (256 hidden units) with attention
- **Classifier**: 3-layer MLP with dropout
- **Loss**: Cross-entropy with label smoothing (0.1)
- **Optimizer**: AdamW with cosine annealing warm restarts

---

## 📁 Project Structure

```
CNN/
├── config.py                    # Central configuration
├── requirements.txt             # Dependencies
├── README.md
│
├── preprocessing/               # Data pipeline
│   ├── silhouette_extractor.py  # OpenCV silhouette extraction
│   └── data_pipeline.py         # PyTorch Dataset & DataLoaders
│
├── model/                       # Deep learning model
│   ├── gait_cnn_lstm.py         # CNN-BiLSTM architecture
│   └── train.py                 # Training loop with early stopping
│
├── api/                         # REST API
│   ├── app.py                   # FastAPI application
│   └── inference.py             # Real-time prediction engine
│
├── frontend/                    # Web UI
│   ├── index.html               # Dashboard
│   ├── style.css                # Premium dark theme
│   └── app.js                   # Webcam & API integration
│
├── scripts/                     # Utilities
│   ├── generate_synthetic_data.py  # Synthetic data generator
│   └── run_training.py          # Training entry point
│
├── utils/                       # Helpers
│   └── helpers.py               # Plotting & system info
│
├── dataset/                     # Data directory (auto-created)
│   ├── raw_videos/              # Place your gait videos here
│   │   ├── happy/
│   │   ├── sad/
│   │   ├── angry/
│   │   └── neutral/
│   └── processed/               # Extracted silhouettes (.npy)
│
├── saved_models/                # Trained model checkpoints
└── logs/                        # TensorBoard logs
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Data & Train

```bash
# Generate synthetic walking data + train the model
python scripts/run_training.py --generate-data --samples 25 --epochs 50
```

### 3. Start the API Server

```bash
# Launch FastAPI with Uvicorn
python -m api.app
```

### 4. Open the Web UI

Navigate to **http://localhost:8000** in your browser.

- 📹 **Live Webcam**: Click the camera icon to start real-time gait analysis
- 📤 **Upload Video**: Upload a walking video for batch prediction
- 📊 **Swagger Docs**: Visit http://localhost:8000/docs for API documentation

---

## 🔌 REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict/video` | Upload a video for emotion prediction |
| `POST` | `/predict/frame` | Send base64 frame for real-time streaming |
| `POST` | `/predict/reset` | Reset frame buffer |
| `GET` | `/health` | Health check & model status |
| `GET` | `/model/info` | Architecture & config details |

### Example: Video Prediction

```bash
curl -X POST http://localhost:8000/predict/video \
  -F "file=@walking_sample.mp4"
```

### Example Response

```json
{
  "status": "predicted",
  "emotion": "happy",
  "confidence": 0.8742,
  "probabilities": {
    "happy": 0.8742,
    "sad": 0.0321,
    "angry": 0.0589,
    "neutral": 0.0348
  }
}
```

---

## 📊 Using Real Video Data

1. Place walking videos in `dataset/raw_videos/{emotion}/`:
   ```
   dataset/raw_videos/
   ├── happy/   ← happy walking videos (.mp4, .avi, .mov)
   ├── sad/
   ├── angry/
   └── neutral/
   ```

2. Extract silhouettes:
   ```python
   from preprocessing import SilhouetteExtractor
   extractor = SilhouetteExtractor()
   extractor.process_dataset("dataset/raw_videos", "dataset/processed")
   ```

3. Train on real data:
   ```bash
   python scripts/run_training.py --epochs 50
   ```

---

## ⚙️ Configuration

All settings are centralized in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `FRAME_HEIGHT` | 128 | Silhouette frame height |
| `FRAME_WIDTH` | 64 | Silhouette frame width |
| `SEQUENCE_LENGTH` | 30 | Frames per gait sequence |
| `CNN_FILTERS` | [32, 64, 128] | Conv layer filter counts |
| `LSTM_HIDDEN_SIZE` | 256 | LSTM hidden units |
| `LSTM_NUM_LAYERS` | 2 | LSTM layers |
| `LEARNING_RATE` | 1e-3 | Adam learning rate |
| `BATCH_SIZE` | 8 | Training batch size |
| `NUM_EPOCHS` | 50 | Training epochs |
| `PATIENCE` | 10 | Early stopping patience |

---

## 📈 TensorBoard

Monitor training progress:

```bash
tensorboard --logdir logs/
```

---

## 🛠 Tech Stack

- **Deep Learning**: PyTorch
- **Computer Vision**: OpenCV (background subtraction, morphological ops)
- **API**: FastAPI + Uvicorn
- **Frontend**: Vanilla HTML/CSS/JS with glassmorphism design
- **Visualization**: Matplotlib, Seaborn, TensorBoard

---

## 📄 License

This project is for educational and research purposes.
