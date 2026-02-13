"""
Inference Engine
================
Handles model loading and real-time prediction for the REST API.
Manages frame buffer for webcam streaming inference.
"""

import os
import sys
import torch
import numpy as np
import cv2
from collections import deque
from typing import Optional, Tuple, Dict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from model.gait_cnn_lstm import GaitEmotionCNNLSTM
from preprocessing.silhouette_extractor import SilhouetteExtractor


class GaitEmotionPredictor:
    """
    Real-time gait emotion prediction engine.

    Maintains a sliding window of silhouette frames
    and performs inference when enough frames are collected.
    """

    def __init__(self, model_path: str = config.MODEL_CHECKPOINT, device: str = None):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Load model
        self.model = GaitEmotionCNNLSTM()
        self.model_loaded = False

        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model_loaded = True
            print(f"[Predictor] Model loaded from {model_path}")
        else:
            print(f"[Predictor] ⚠ No model checkpoint found at {model_path}")
            print(f"[Predictor] Running in demo mode with random weights")

        self.model.to(self.device)
        self.model.eval()

        # Silhouette extractor
        self.extractor = SilhouetteExtractor()

        # Frame buffer for streaming inference
        self.frame_buffer = deque(maxlen=config.SEQUENCE_LENGTH)

        # Prediction smoothing
        self.prediction_history = deque(maxlen=5)

    def reset_buffer(self):
        """Clear the frame buffer and prediction history."""
        self.frame_buffer.clear()
        self.prediction_history.clear()
        # Reset background subtractor
        self.extractor = SilhouetteExtractor()

    def add_frame(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Add a camera frame to the buffer and predict if buffer is full.

        Args:
            frame: BGR camera frame (from OpenCV).

        Returns:
            Prediction dict if buffer is full, None otherwise.
        """
        silhouette = self.extractor.extract_from_camera(frame)

        if silhouette is not None:
            self.frame_buffer.append(silhouette)
        else:
            # Add blank frame if no person detected
            self.frame_buffer.append(
                np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH), dtype=np.uint8)
            )

        if len(self.frame_buffer) >= config.SEQUENCE_LENGTH:
            return self._predict_from_buffer()

        return {
            "status": "buffering",
            "frames_collected": len(self.frame_buffer),
            "frames_needed": config.SEQUENCE_LENGTH,
            "progress": len(self.frame_buffer) / config.SEQUENCE_LENGTH,
        }

    def _predict_from_buffer(self) -> Dict:
        """Run prediction on the current frame buffer."""
        frames = np.array(list(self.frame_buffer))  # (seq, H, W)
        frames = frames.astype(np.float32) / 255.0
        frames = np.expand_dims(frames, axis=1)      # (seq, 1, H, W)
        frames = np.expand_dims(frames, axis=0)      # (1, seq, 1, H, W)

        tensor = torch.tensor(frames, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        predicted_idx = int(np.argmax(probs))
        confidence = float(probs[predicted_idx])
        emotion = config.EMOTION_CLASSES[predicted_idx]

        # Smooth predictions
        self.prediction_history.append(predicted_idx)
        smoothed_idx = max(
            set(self.prediction_history), key=list(self.prediction_history).count
        )
        smoothed_emotion = config.EMOTION_CLASSES[smoothed_idx]

        return {
            "status": "predicted",
            "emotion": emotion,
            "smoothed_emotion": smoothed_emotion,
            "confidence": round(confidence, 4),
            "probabilities": {
                config.EMOTION_CLASSES[i]: round(float(probs[i]), 4)
                for i in range(len(config.EMOTION_CLASSES))
            },
            "model_loaded": self.model_loaded,
            "frames_in_buffer": len(self.frame_buffer),
        }

    def predict_video(self, video_path: str) -> Dict:
        """
        Predict emotion from a complete video file.

        Args:
            video_path: Path to the video file.

        Returns:
            Prediction results dictionary.
        """
        silhouettes = self.extractor.extract_from_video(video_path)

        if len(silhouettes) == 0:
            return {"status": "error", "message": "No silhouettes extracted from video"}

        # Pad or truncate
        if len(silhouettes) > config.SEQUENCE_LENGTH:
            indices = np.linspace(0, len(silhouettes) - 1, config.SEQUENCE_LENGTH, dtype=int)
            silhouettes = [silhouettes[i] for i in indices]
        elif len(silhouettes) < config.SEQUENCE_LENGTH:
            pad = config.SEQUENCE_LENGTH - len(silhouettes)
            silhouettes.extend([silhouettes[-1]] * pad)

        frames = np.array(silhouettes).astype(np.float32) / 255.0
        frames = np.expand_dims(frames, axis=1)      # (seq, 1, H, W)
        frames = np.expand_dims(frames, axis=0)      # (1, seq, 1, H, W)

        tensor = torch.tensor(frames, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        predicted_idx = int(np.argmax(probs))
        confidence = float(probs[predicted_idx])
        emotion = config.EMOTION_CLASSES[predicted_idx]

        return {
            "status": "predicted",
            "emotion": emotion,
            "confidence": round(confidence, 4),
            "probabilities": {
                config.EMOTION_CLASSES[i]: round(float(probs[i]), 4)
                for i in range(len(config.EMOTION_CLASSES))
            },
            "total_frames_extracted": len(silhouettes),
            "model_loaded": self.model_loaded,
        }

    def predict_frames(self, frames: np.ndarray) -> Dict:
        """
        Predict from pre-processed silhouette frames (numpy array).

        Args:
            frames: (seq_len, H, W) uint8 silhouette array.

        Returns:
            Prediction results dictionary.
        """
        # Pad or truncate
        if len(frames) > config.SEQUENCE_LENGTH:
            indices = np.linspace(0, len(frames) - 1, config.SEQUENCE_LENGTH, dtype=int)
            frames = frames[indices]
        elif len(frames) < config.SEQUENCE_LENGTH:
            pad = config.SEQUENCE_LENGTH - len(frames)
            padding = np.repeat(frames[-1:], pad, axis=0)
            frames = np.concatenate([frames, padding], axis=0)

        frames = frames.astype(np.float32) / 255.0
        frames = np.expand_dims(frames, axis=1)
        frames = np.expand_dims(frames, axis=0)

        tensor = torch.tensor(frames, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        predicted_idx = int(np.argmax(probs))
        confidence = float(probs[predicted_idx])
        emotion = config.EMOTION_CLASSES[predicted_idx]

        return {
            "status": "predicted",
            "emotion": emotion,
            "confidence": round(confidence, 4),
            "probabilities": {
                config.EMOTION_CLASSES[i]: round(float(probs[i]), 4)
                for i in range(len(config.EMOTION_CLASSES))
            },
            "model_loaded": self.model_loaded,
        }


# ──────────────────────────────────────────────
# CLI for standalone inference
# ──────────────────────────────────────────────

EMOTION_COLORS = {
    "happy":   (0, 220, 255),   # yellow/gold in BGR
    "sad":     (255, 140, 0),   # blue-ish in BGR
    "angry":   (0, 0, 255),     # red in BGR
    "neutral": (200, 200, 200), # grey in BGR
}


def run_webcam_inference(model_path: str = config.MODEL_CHECKPOINT):
    """Live webcam inference with OpenCV window."""
    predictor = GaitEmotionPredictor(model_path=model_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open webcam!")
        return

    print("\n" + "=" * 50)
    print("  📹 Live Webcam Inference")
    print("=" * 50)
    print("  Press 'q' to quit | 'r' to reset buffer")
    print()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Get prediction
        result = predictor.add_frame(frame)

        # Draw overlay
        display = frame.copy()

        if result["status"] == "buffering":
            progress = result["progress"]
            text = f"Buffering... {result['frames_collected']}/{result['frames_needed']}"
            cv2.putText(display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)
            # Progress bar
            bar_w = int(300 * progress)
            cv2.rectangle(display, (10, 45), (310, 60), (50, 50, 50), -1)
            cv2.rectangle(display, (10, 45), (10 + bar_w, 60), (102, 126, 234), -1)

        elif result["status"] == "predicted":
            emotion = result["smoothed_emotion"]
            confidence = result["confidence"]
            color = EMOTION_COLORS.get(emotion, (255, 255, 255))

            # Emotion label
            label = f"{emotion.upper()} ({confidence:.0%})"
            cv2.putText(display, label, (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, color, 2)

            # Probability bars
            y_start = 55
            for i, (emo, prob) in enumerate(result["probabilities"].items()):
                bar_w = int(200 * prob)
                emo_color = EMOTION_COLORS.get(emo, (200, 200, 200))
                cv2.rectangle(display, (10, y_start), (210, y_start + 18), (30, 30, 30), -1)
                cv2.rectangle(display, (10, y_start), (10 + bar_w, y_start + 18), emo_color, -1)
                cv2.putText(display, f"{emo}: {prob:.0%}", (220, y_start + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                y_start += 24

        # Status
        status = "Model ✅" if predictor.model_loaded else "Demo Mode"
        cv2.putText(display, status, (display.shape[1] - 150, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)

        cv2.imshow("Gait Emotion Recognition", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            predictor.reset_buffer()
            print("  🔄 Buffer reset")

    cap.release()
    cv2.destroyAllWindows()


def run_video_inference(video_path: str, model_path: str = config.MODEL_CHECKPOINT):
    """Inference on a video file."""
    predictor = GaitEmotionPredictor(model_path=model_path)
    result = predictor.predict_video(video_path)

    print("\n" + "=" * 50)
    print("  🎬 Video Inference Result")
    print("=" * 50)
    if result["status"] == "predicted":
        print(f"  Emotion:    {result['emotion'].upper()}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Frames:     {result['total_frames_extracted']}")
        print()
        for emo, prob in result["probabilities"].items():
            bar = "█" * int(prob * 30)
            print(f"    {emo:>8}: {bar} {prob:.2%}")
    else:
        print(f"  Error: {result.get('message', 'Unknown error')}")

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Gait Emotion Inference CLI")
    parser.add_argument(
        "--source",
        type=str,
        default="webcam",
        help="Input source: 'webcam' or path to a video file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=config.MODEL_CHECKPOINT,
        help=f"Model checkpoint path (default: {config.MODEL_CHECKPOINT})",
    )
    args = parser.parse_args()

    if args.source.lower() == "webcam":
        run_webcam_inference(model_path=args.model)
    else:
        if not os.path.exists(args.source):
            print(f"❌ File not found: {args.source}")
        else:
            run_video_inference(args.source, model_path=args.model)
