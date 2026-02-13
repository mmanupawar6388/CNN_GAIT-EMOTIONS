"""
Synthetic Gait Data Generator
===============================
Generates synthetic walking silhouette videos for each emotion class.
This allows testing the full pipeline without real video data.

Each emotion has distinct gait characteristics:
  - Happy:   Upright posture, wider stride, bouncy motion
  - Sad:     Slouched posture, shorter stride, slower
  - Angry:   Stiff posture, aggressive stride, fast
  - Neutral: Normal posture, regular stride
"""

import os
import sys
import cv2
import numpy as np
from typing import Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class SyntheticGaitGenerator:
    """Generate synthetic walking silhouette sequences for each emotion."""

    def __init__(
        self,
        frame_height: int = 256,
        frame_width: int = 192,
        num_frames: int = 60,
    ):
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.num_frames = num_frames

    def _draw_stick_figure(
        self,
        canvas: np.ndarray,
        phase: float,
        emotion: str,
        x_offset: int = 0,
    ) -> np.ndarray:
        """
        Draw a walking stick figure silhouette on the canvas.

        Args:
            canvas: Black canvas (H, W)
            phase: Walking cycle phase [0, 2π]
            emotion: Emotion type determining gait parameters
            x_offset: Horizontal offset for walking motion
        """
        cx = self.frame_width // 2 + x_offset
        color = 255

        # Emotion-specific gait parameters
        if emotion == "happy":
            head_radius = 18
            body_length = 60
            stride = 30
            bounce = int(8 * abs(np.sin(phase * 2)))
            arm_swing = 35
            lean = -3  # Slight backward lean (upright/confident)
            body_sway = int(3 * np.sin(phase))
            shoulder_width = 28
        elif emotion == "sad":
            head_radius = 16
            body_length = 55
            stride = 18
            bounce = int(2 * abs(np.sin(phase * 2)))
            arm_swing = 15
            lean = 8  # Forward lean (slouched)
            body_sway = int(1 * np.sin(phase))
            shoulder_width = 22
        elif emotion == "angry":
            head_radius = 17
            body_length = 62
            stride = 35
            bounce = int(4 * abs(np.sin(phase * 2)))
            arm_swing = 40
            lean = 5  # Forward aggressive lean
            body_sway = int(5 * np.sin(phase))
            shoulder_width = 32
        else:  # neutral
            head_radius = 17
            body_length = 58
            stride = 24
            bounce = int(5 * abs(np.sin(phase * 2)))
            arm_swing = 25
            lean = 0
            body_sway = int(2 * np.sin(phase))
            shoulder_width = 25

        # Key points
        head_y = 45 - bounce
        head_x = cx + body_sway

        neck_y = head_y + head_radius + 5
        neck_x = head_x

        hip_y = neck_y + body_length
        hip_x = neck_x + lean

        shoulder_y = neck_y + 8
        shoulder_lx = neck_x - shoulder_width // 2
        shoulder_rx = neck_x + shoulder_width // 2

        # Leg animation
        left_knee_x = hip_x + int(stride * 0.5 * np.sin(phase))
        left_knee_y = hip_y + 35
        left_foot_x = hip_x + int(stride * np.sin(phase))
        left_foot_y = hip_y + 70 - int(10 * max(0, np.sin(phase)))

        right_knee_x = hip_x + int(stride * 0.5 * np.sin(phase + np.pi))
        right_knee_y = hip_y + 35
        right_foot_x = hip_x + int(stride * np.sin(phase + np.pi))
        right_foot_y = hip_y + 70 - int(10 * max(0, np.sin(phase + np.pi)))

        # Arm animation
        left_elbow_x = shoulder_lx + int(arm_swing * 0.5 * np.sin(phase + np.pi))
        left_elbow_y = shoulder_y + 25
        left_hand_x = shoulder_lx + int(arm_swing * np.sin(phase + np.pi))
        left_hand_y = shoulder_y + 45

        right_elbow_x = shoulder_rx + int(arm_swing * 0.5 * np.sin(phase))
        right_elbow_y = shoulder_y + 25
        right_hand_x = shoulder_rx + int(arm_swing * np.sin(phase))
        right_hand_y = shoulder_y + 45

        # Draw the figure with thick lines (to create silhouette)
        thickness = 12

        # Head
        cv2.circle(canvas, (head_x, head_y), head_radius, color, -1)

        # Neck
        cv2.line(canvas, (neck_x, neck_y - 3), (neck_x, neck_y + 5), color, thickness - 2)

        # Torso
        cv2.line(canvas, (neck_x, neck_y), (hip_x, hip_y), color, thickness)

        # Shoulders
        cv2.line(canvas, (shoulder_lx, shoulder_y), (shoulder_rx, shoulder_y), color, thickness - 2)

        # Left arm
        cv2.line(canvas, (shoulder_lx, shoulder_y), (left_elbow_x, left_elbow_y), color, thickness - 4)
        cv2.line(canvas, (left_elbow_x, left_elbow_y), (left_hand_x, left_hand_y), color, thickness - 5)

        # Right arm
        cv2.line(canvas, (shoulder_rx, shoulder_y), (right_elbow_x, right_elbow_y), color, thickness - 4)
        cv2.line(canvas, (right_elbow_x, right_elbow_y), (right_hand_x, right_hand_y), color, thickness - 5)

        # Left leg
        cv2.line(canvas, (hip_x, hip_y), (left_knee_x, left_knee_y), color, thickness - 2)
        cv2.line(canvas, (left_knee_x, left_knee_y), (left_foot_x, left_foot_y), color, thickness - 3)

        # Right leg
        cv2.line(canvas, (hip_x, hip_y), (right_knee_x, right_knee_y), color, thickness - 2)
        cv2.line(canvas, (right_knee_x, right_knee_y), (right_foot_x, right_foot_y), color, thickness - 3)

        # Apply Gaussian blur to make silhouette smoother
        canvas = cv2.GaussianBlur(canvas, (5, 5), 0)
        _, canvas = cv2.threshold(canvas, 30, 255, cv2.THRESH_BINARY)

        return canvas

    def generate_sequence(self, emotion: str, speed_factor: float = 1.0) -> list:
        """
        Generate a full walking sequence for the given emotion.

        Returns:
            List of silhouette frames (H, W, uint8)
        """
        frames = []

        # Speed varies by emotion
        if emotion == "happy":
            speed = 0.18 * speed_factor
        elif emotion == "sad":
            speed = 0.10 * speed_factor
        elif emotion == "angry":
            speed = 0.22 * speed_factor
        else:
            speed = 0.14 * speed_factor

        for i in range(self.num_frames):
            canvas = np.zeros((self.frame_height, self.frame_width), dtype=np.uint8)
            phase = i * speed * 2 * np.pi

            # Add slight horizontal walking motion
            x_offset = int(10 * np.sin(i * 0.05))

            canvas = self._draw_stick_figure(canvas, phase, emotion, x_offset)
            frames.append(canvas)

        return frames

    def generate_video(
        self,
        emotion: str,
        output_path: str,
        fps: int = 15,
        speed_factor: float = 1.0,
    ):
        """
        Generate and save a synthetic gait video.

        Args:
            emotion: Emotion class.
            output_path: Path to save the video.
            fps: Frames per second.
            speed_factor: Speed multiplier.
        """
        frames = self.generate_sequence(emotion, speed_factor)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (self.frame_width, self.frame_height), False)

        for frame in frames:
            out.write(frame)

        out.release()

    def generate_npy(
        self,
        emotion: str,
        output_path: str,
        speed_factor: float = 1.0,
    ):
        """
        Generate and save silhouette sequence directly as .npy.

        Args:
            emotion: Emotion class.
            output_path: Path to save the .npy file.
            speed_factor: Speed multiplier.
        """
        frames = self.generate_sequence(emotion, speed_factor)

        # Resize frames to match config
        resized = []
        for f in frames:
            r = cv2.resize(f, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            resized.append(r)

        np.save(output_path, np.array(resized))


def generate_synthetic_dataset(
    num_samples_per_class: int = 25,
    output_dir: str = config.PROCESSED_DIR,
):
    """
    Generate a complete synthetic dataset for all emotion classes.

    Args:
        num_samples_per_class: Number of samples per emotion.
        output_dir: Directory to save processed .npy files.
    """
    generator = SyntheticGaitGenerator()

    print("\n" + "=" * 50)
    print("  🎬 Generating Synthetic Gait Dataset")
    print("=" * 50)

    total = 0
    for emotion in config.EMOTION_CLASSES:
        emotion_dir = os.path.join(output_dir, emotion)
        os.makedirs(emotion_dir, exist_ok=True)

        for i in range(num_samples_per_class):
            # Add variation with random speed factor
            speed = np.random.uniform(0.8, 1.3)

            output_path = os.path.join(emotion_dir, f"synthetic_{emotion}_{i:03d}.npy")
            generator.generate_npy(emotion, output_path, speed_factor=speed)
            total += 1

        print(f"  ✓ {emotion}: {num_samples_per_class} samples generated")

    print(f"\n  Total: {total} samples saved to {output_dir}")
    return total


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic gait data")
    parser.add_argument(
        "--samples",
        type=int,
        default=25,
        help="Number of samples per emotion class",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=config.PROCESSED_DIR,
        help="Output directory",
    )
    args = parser.parse_args()

    generate_synthetic_dataset(args.samples, args.output)
