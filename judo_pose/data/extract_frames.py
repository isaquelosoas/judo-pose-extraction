"""Extract frames from judo match videos for annotation and training."""

from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


class FrameExtractor:
    """Extract frames from video files at configurable intervals.

    Supports multiple extraction strategies:
    - Fixed FPS sampling
    - Scene change detection (for key moments in throws)
    - Motion-based extraction (high motion = likely throw)
    """

    def __init__(
        self,
        target_fps: float = 5.0,
        min_motion_threshold: float = 30.0,
        output_size: tuple[int, int] | None = (640, 640),
    ):
        """Initialize the frame extractor.

        Args:
            target_fps: Target frames per second to extract.
            min_motion_threshold: Minimum motion score to consider a frame interesting.
            output_size: Resize frames to this (width, height). None to keep original.
        """
        self.target_fps = target_fps
        self.min_motion_threshold = min_motion_threshold
        self.output_size = output_size

    def extract_uniform(
        self,
        video_path: str | Path,
        output_dir: str | Path,
        max_frames: int | None = None,
    ) -> list[Path]:
        """Extract frames at uniform intervals based on target_fps.

        Args:
            video_path: Path to the input video file.
            output_dir: Directory to save extracted frames.
            max_frames: Maximum number of frames to extract.

        Returns:
            List of paths to extracted frame images.
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_interval = max(1, int(video_fps / self.target_fps))

        extracted_paths: list[Path] = []
        frame_idx = 0
        extract_count = 0

        pbar = tqdm(total=total_frames, desc=f"Extracting from {video_path.name}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                if max_frames is not None and extract_count >= max_frames:
                    break

                if self.output_size is not None:
                    frame = cv2.resize(frame, self.output_size)

                filename = f"{video_path.stem}_{extract_count:06d}.jpg"
                output_path = output_dir / filename
                cv2.imwrite(str(output_path), frame)
                extracted_paths.append(output_path)
                extract_count += 1

            frame_idx += 1
            pbar.update(1)

        pbar.close()
        cap.release()
        print(f"Extracted {extract_count} frames from {video_path.name}")
        return extracted_paths

    def extract_motion_based(
        self,
        video_path: str | Path,
        output_dir: str | Path,
        max_frames: int | None = None,
    ) -> list[Path]:
        """Extract frames where significant motion is detected (likely throw moments).

        Uses frame differencing to detect high-motion moments, which correlate
        with throws, sweeps, and dynamic movements in judo.

        Args:
            video_path: Path to the input video file.
            output_dir: Directory to save extracted frames.
            max_frames: Maximum number of frames to extract.

        Returns:
            List of paths to extracted frame images.
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        extracted_paths: list[Path] = []
        prev_gray: np.ndarray | None = None
        frame_idx = 0
        extract_count = 0

        pbar = tqdm(total=total_frames, desc=f"Motion extraction from {video_path.name}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)

            if prev_gray is not None:
                frame_diff = cv2.absdiff(prev_gray, gray)
                motion_score = float(np.mean(frame_diff))

                if motion_score >= self.min_motion_threshold:
                    if max_frames is not None and extract_count >= max_frames:
                        break

                    if self.output_size is not None:
                        frame = cv2.resize(frame, self.output_size)

                    filename = f"{video_path.stem}_motion_{extract_count:06d}.jpg"
                    output_path = output_dir / filename
                    cv2.imwrite(str(output_path), frame)
                    extracted_paths.append(output_path)
                    extract_count += 1

            prev_gray = gray
            frame_idx += 1
            pbar.update(1)

        pbar.close()
        cap.release()
        print(f"Extracted {extract_count} high-motion frames from {video_path.name}")
        return extracted_paths

    def extract_from_directory(
        self,
        video_dir: str | Path,
        output_dir: str | Path,
        mode: str = "uniform",
        extensions: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv"),
        max_frames_per_video: int | None = None,
    ) -> list[Path]:
        """Extract frames from all videos in a directory.

        Args:
            video_dir: Directory containing video files.
            output_dir: Directory to save extracted frames.
            mode: Extraction mode — 'uniform' or 'motion'.
            extensions: Video file extensions to process.
            max_frames_per_video: Max frames to extract per video.

        Returns:
            List of all extracted frame paths.
        """
        video_dir = Path(video_dir)
        output_dir = Path(output_dir)

        video_files = sorted(
            f for f in video_dir.iterdir() if f.suffix.lower() in extensions
        )

        if not video_files:
            print(f"No video files found in {video_dir}")
            return []

        print(f"Found {len(video_files)} videos in {video_dir}")

        all_paths: list[Path] = []
        extract_fn = self.extract_uniform if mode == "uniform" else self.extract_motion_based

        for video_file in video_files:
            paths = extract_fn(video_file, output_dir, max_frames=max_frames_per_video)
            all_paths.extend(paths)

        print(f"Total frames extracted: {len(all_paths)}")
        return all_paths
