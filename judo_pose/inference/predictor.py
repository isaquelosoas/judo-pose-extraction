"""Inference engine for judo pose estimation on images and video."""

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from judo_pose.utils.keypoints import NUM_KEYPOINTS, KeypointData


class JudoPosePredictor:
    """Run pose estimation on images and videos.

    Supports:
    - Single image inference
    - Batch image inference
    - Video inference with frame-by-frame processing
    - Temporal smoothing for video stability
    """

    def __init__(
        self,
        model_path: str = "yolov8x-pose.pt",
        confidence_threshold: float = 0.3,
        iou_threshold: float = 0.5,
        device: str = "auto",
        max_detections: int = 2,
    ):
        """Initialize the predictor.

        Args:
            model_path: Path to YOLO pose model (pretrained or fine-tuned).
            confidence_threshold: Minimum detection confidence.
            iou_threshold: NMS IoU threshold.
            device: Device string ('auto', 'cpu', 'cuda', '0', etc.).
            max_detections: Maximum detections per image (2 for judo).
        """
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.max_detections = max_detections

    def predict_image(self, image: np.ndarray | str | Path) -> list[KeypointData]:
        """Run pose estimation on a single image.

        Args:
            image: Input image as numpy array (BGR) or path to image file.

        Returns:
            List of KeypointData for each detected person.
        """
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            if image is None:
                raise ValueError(f"Cannot read image: {image}")

        results = self.model(
            image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            device=self.device if self.device != "auto" else None,
            verbose=False,
        )

        detections: list[KeypointData] = []

        for result in results:
            if result.keypoints is None or result.boxes is None:
                continue

            for box, kps in zip(result.boxes, result.keypoints):
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0].cpu().numpy())

                kp_data = kps.data[0].cpu().numpy()
                keypoints: list[list[float]] = []

                for kp in kp_data:
                    x, y = float(kp[0]), float(kp[1])
                    v = float(kp[2]) if len(kp) > 2 else 0.0
                    keypoints.append([x, y, v])

                # Pad if fewer keypoints than expected
                while len(keypoints) < NUM_KEYPOINTS:
                    keypoints.append([0.0, 0.0, 0.0])

                detections.append(
                    KeypointData(
                        keypoints=keypoints,
                        bbox=xyxy,
                        person_confidence=conf,
                    )
                )

        return detections

    def predict_batch(
        self,
        images: list[np.ndarray | str | Path],
    ) -> list[list[KeypointData]]:
        """Run pose estimation on a batch of images.

        Args:
            images: List of images (numpy arrays or paths).

        Returns:
            List of detection lists, one per image.
        """
        return [self.predict_image(img) for img in images]

    def predict_video(
        self,
        video_path: str | Path,
        temporal_smoothing: bool = True,
        smoothing_window: int = 5,
    ) -> Iterator[tuple[int, np.ndarray, list[KeypointData]]]:
        """Run pose estimation on a video file, yielding frame-by-frame results.

        Args:
            video_path: Path to the input video file.
            temporal_smoothing: Apply temporal smoothing to keypoints.
            smoothing_window: Number of frames for smoothing window.

        Yields:
            Tuples of (frame_index, frame_image, detections).
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        history: list[list[KeypointData]] = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            detections = self.predict_image(frame)

            if temporal_smoothing and len(history) > 0:
                detections = self._apply_temporal_smoothing(
                    detections, history, smoothing_window
                )

            history.append(detections)
            if len(history) > smoothing_window:
                history.pop(0)

            yield frame_idx, frame, detections
            frame_idx += 1

        cap.release()

    def process_video(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        show: bool = False,
        temporal_smoothing: bool = True,
    ) -> list[list[KeypointData]]:
        """Process an entire video and optionally save annotated output.

        Args:
            video_path: Path to input video.
            output_path: Path to save annotated video. None to skip saving.
            show: Display frames in a window during processing.
            temporal_smoothing: Apply temporal smoothing.

        Returns:
            List of detections for each frame.
        """
        from judo_pose.inference.visualizer import PoseVisualizer

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        writer = None
        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

        visualizer = PoseVisualizer()
        all_detections: list[list[KeypointData]] = []

        for frame_idx, frame, detections in self.predict_video(
            video_path, temporal_smoothing=temporal_smoothing
        ):
            all_detections.append(detections)

            if writer is not None or show:
                annotated = visualizer.draw_poses(frame, detections)

                if writer is not None:
                    writer.write(annotated)

                if show:
                    cv2.imshow("Judo Pose Estimation", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        if writer is not None:
            writer.release()
            print(f"Saved annotated video to {output_path}")

        if show:
            cv2.destroyAllWindows()

        return all_detections

    def _apply_temporal_smoothing(
        self,
        current: list[KeypointData],
        history: list[list[KeypointData]],
        window: int,
    ) -> list[KeypointData]:
        """Apply exponential moving average smoothing to keypoints.

        Only smooths keypoints that are consistently detected across frames.
        """
        if not current or not history:
            return current

        alpha = 2.0 / (window + 1)
        smoothed: list[KeypointData] = []

        for det_idx, det in enumerate(current):
            new_keypoints: list[list[float]] = []

            for kp_idx in range(len(det.keypoints)):
                kp = det.keypoints[kp_idx]

                if kp[2] < 0.3:
                    new_keypoints.append(kp)
                    continue

                # Collect history for this keypoint at this detection index
                prev_values: list[list[float]] = []
                for prev_dets in history[-window:]:
                    if det_idx < len(prev_dets):
                        prev_kp = prev_dets[det_idx].keypoints[kp_idx]
                        if prev_kp[2] > 0.3:
                            prev_values.append(prev_kp)

                if prev_values:
                    # EMA smoothing
                    avg_x = sum(p[0] for p in prev_values) / len(prev_values)
                    avg_y = sum(p[1] for p in prev_values) / len(prev_values)
                    smoothed_x = alpha * kp[0] + (1 - alpha) * avg_x
                    smoothed_y = alpha * kp[1] + (1 - alpha) * avg_y
                    new_keypoints.append([smoothed_x, smoothed_y, kp[2]])
                else:
                    new_keypoints.append(kp)

            smoothed.append(
                KeypointData(
                    keypoints=new_keypoints,
                    bbox=det.bbox,
                    person_confidence=det.person_confidence,
                    role=det.role,
                )
            )

        return smoothed
