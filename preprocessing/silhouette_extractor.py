"""
Silhouette Extractor
====================
Extracts human silhouettes from gait videos using OpenCV
background subtraction + morphological operations.
"""

import cv2
import numpy as np
import os
from typing import List, Optional, Tuple
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class SilhouetteExtractor:
    """
    Extract binary silhouettes from walking video sequences.

    Pipeline:
        1. Background subtraction (MOG2 / KNN)
        2. Morphological closing to fill gaps
        3. Contour filtering (remove noise)
        4. Bounding-box crop & resize to uniform dimensions
    """

    def __init__(
        self,
        method: str = config.BG_SUBTRACTOR,
        frame_height: int = config.FRAME_HEIGHT,
        frame_width: int = config.FRAME_WIDTH,
        morph_kernel: int = config.MORPH_KERNEL_SIZE,
        min_contour_area: int = config.CONTOUR_AREA_THRESHOLD,
    ):
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel)
        )
        self.min_contour_area = min_contour_area

        # Choose background subtractor
        if method == "MOG2":
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=50, detectShadows=True
            )
        else:
            self.bg_subtractor = cv2.createBackgroundSubtractorKNN(
                history=500, dist2Threshold=400.0, detectShadows=True
            )

    def _apply_morphology(self, mask: np.ndarray) -> np.ndarray:
        """Apply morphological operations to clean up the silhouette mask."""
        # Remove shadows (shadow pixels = 127 in MOG2)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        # Close small gaps
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_kernel, iterations=2)
        # Remove noise with opening
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel, iterations=1)
        # Dilate slightly to fill small holes
        mask = cv2.dilate(mask, self.morph_kernel, iterations=1)
        return mask

    def _get_person_bbox(self, mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Find the largest contour (person) and return bounding box."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        # Filter by area, keep the largest
        valid = [c for c in contours if cv2.contourArea(c) > self.min_contour_area]
        if not valid:
            return None

        largest = max(valid, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        return (x, y, w, h)

    def _crop_and_resize(self, mask: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Crop the silhouette region and resize to standard dimensions."""
        x, y, w, h = bbox
        cropped = mask[y : y + h, x : x + w]

        # Maintain aspect ratio with padding
        aspect = w / h
        target_aspect = self.frame_width / self.frame_height

        if aspect > target_aspect:
            new_w = self.frame_width
            new_h = int(new_w / aspect)
        else:
            new_h = self.frame_height
            new_w = int(new_h * aspect)

        resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Center on canvas
        canvas = np.zeros((self.frame_height, self.frame_width), dtype=np.uint8)
        y_offset = (self.frame_height - new_h) // 2
        x_offset = (self.frame_width - new_w) // 2
        canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

        return canvas

    def extract_from_video(self, video_path: str) -> List[np.ndarray]:
        """
        Extract silhouette frames from a video file.

        Args:
            video_path: Path to the input video.

        Returns:
            List of binary silhouette frames (H x W, uint8).
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        # Reset background subtractor
        if config.BG_SUBTRACTOR == "MOG2":
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=50, detectShadows=True
            )
        else:
            self.bg_subtractor = cv2.createBackgroundSubtractorKNN(
                history=500, dist2Threshold=400.0, detectShadows=True
            )

        silhouettes = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Apply background subtraction
            fg_mask = self.bg_subtractor.apply(frame)

            # Clean up mask
            clean_mask = self._apply_morphology(fg_mask)

            # Get person bounding box
            bbox = self._get_person_bbox(clean_mask)
            if bbox is None:
                # Use a blank frame if no person detected
                silhouettes.append(
                    np.zeros((self.frame_height, self.frame_width), dtype=np.uint8)
                )
                continue

            # Crop and resize
            silhouette = self._crop_and_resize(clean_mask, bbox)
            silhouettes.append(silhouette)

        cap.release()
        return silhouettes

    def extract_from_camera(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract silhouette from a single camera frame (for real-time inference).

        Args:
            frame: BGR camera frame.

        Returns:
            Binary silhouette frame or None if no person detected.
        """
        fg_mask = self.bg_subtractor.apply(frame)
        clean_mask = self._apply_morphology(fg_mask)
        bbox = self._get_person_bbox(clean_mask)

        if bbox is None:
            return None

        return self._crop_and_resize(clean_mask, bbox)

    def process_dataset(self, input_dir: str, output_dir: str) -> dict:
        """
        Process entire dataset: extract silhouettes from all videos.

        Args:
            input_dir: Directory with emotion subfolders containing videos.
            output_dir: Directory to save processed silhouette sequences.

        Returns:
            Dictionary with processing statistics.
        """
        stats = {"total_videos": 0, "successful": 0, "failed": 0, "total_frames": 0}

        for emotion in config.EMOTION_CLASSES:
            emotion_input = os.path.join(input_dir, emotion)
            emotion_output = os.path.join(output_dir, emotion)
            os.makedirs(emotion_output, exist_ok=True)

            if not os.path.exists(emotion_input):
                continue

            video_files = [
                f
                for f in os.listdir(emotion_input)
                if f.endswith((".mp4", ".avi", ".mov", ".mkv", ".wmv"))
            ]

            for video_file in video_files:
                stats["total_videos"] += 1
                video_path = os.path.join(emotion_input, video_file)
                try:
                    silhouettes = self.extract_from_video(video_path)
                    if len(silhouettes) == 0:
                        stats["failed"] += 1
                        continue

                    # Save as numpy array
                    name = os.path.splitext(video_file)[0]
                    save_path = os.path.join(emotion_output, f"{name}.npy")
                    np.save(save_path, np.array(silhouettes))

                    stats["successful"] += 1
                    stats["total_frames"] += len(silhouettes)
                    print(f"  ✓ {emotion}/{video_file} → {len(silhouettes)} frames")
                except Exception as e:
                    stats["failed"] += 1
                    print(f"  ✗ {emotion}/{video_file} → Error: {e}")

        return stats


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Extract silhouettes from gait videos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  python preprocessing/silhouette_extractor.py \\\n"
            "    --input dataset/raw_videos \\\n"
            "    --output dataset/processed_real \\\n"
            "    --fps 10\n"
        ),
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=config.RAW_VIDEOS_DIR,
        help="Input directory with emotion subfolders containing videos "
             f"(default: {config.RAW_VIDEOS_DIR})",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=config.PROCESSED_DIR,
        help="Output directory for processed .npy silhouette sequences "
             f"(default: {config.PROCESSED_DIR})",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Sub-sample videos to this FPS before extraction. "
             "If not set, all frames are used.",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["MOG2", "KNN"],
        default=config.BG_SUBTRACTOR,
        help=f"Background subtraction method (default: {config.BG_SUBTRACTOR})",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=config.CONTOUR_AREA_THRESHOLD,
        help=f"Minimum contour area to keep (default: {config.CONTOUR_AREA_THRESHOLD})",
    )

    args = parser.parse_args()

    print("\n" + "=" * 55)
    print("  🎯 Silhouette Extractor — Gait Video Processing")
    print("=" * 55)
    print(f"  Input:      {args.input}")
    print(f"  Output:     {args.output}")
    print(f"  FPS:        {args.fps or 'all frames'}")
    print(f"  Method:     {args.method}")
    print(f"  Min area:   {args.min_area}")
    print()

    # If --fps is specified, override extract_from_video to sub-sample
    extractor = SilhouetteExtractor(
        method=args.method,
        min_contour_area=args.min_area,
    )

    if args.fps is not None:
        _original_extract = extractor.extract_from_video

        def _extract_with_fps(video_path: str) -> List[np.ndarray]:
            """Extract with FPS sub-sampling."""
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise FileNotFoundError(f"Cannot open video: {video_path}")

            source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_interval = max(1, int(round(source_fps / args.fps)))
            cap.release()

            all_frames = _original_extract(video_path)
            sampled = [all_frames[i] for i in range(0, len(all_frames), frame_interval)]
            return sampled

        extractor.extract_from_video = _extract_with_fps

    os.makedirs(args.output, exist_ok=True)
    stats = extractor.process_dataset(args.input, args.output)

    print("\n" + "-" * 40)
    print("  📊 Processing Summary")
    print("-" * 40)
    print(f"  Total videos:   {stats['total_videos']}")
    print(f"  Successful:     {stats['successful']}")
    print(f"  Failed:         {stats['failed']}")
    print(f"  Total frames:   {stats['total_frames']}")
    print()

    # Save stats
    stats_path = os.path.join(args.output, "extraction_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Stats saved to: {stats_path}")
