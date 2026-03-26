"""Bootstrap annotation: use a pretrained model to generate initial pose predictions.

This semi-supervised approach dramatically speeds up manual annotation
by providing initial keypoint estimates that annotators only need to correct.
"""

from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO


class BootstrapAnnotator:
    """Generate initial keypoint annotations using a pretrained COCO model.

    The workflow:
    1. Run pretrained YOLOv8-pose on your judo images
    2. Export predictions as YOLO label files
    3. Load these in CVAT/Roboflow/LabelMe and correct them
    4. Use corrected labels for fine-tuning

    This is typically 3-5x faster than annotating from scratch.
    """

    def __init__(
        self,
        model_name: str = "yolov8x-pose.pt",
        confidence_threshold: float = 0.3,
        device: str = "auto",
    ):
        """Initialize with a pretrained pose model.

        Args:
            model_name: Pretrained YOLO pose model name or path.
            confidence_threshold: Minimum detection confidence.
            device: Device to run inference on ('auto', 'cpu', 'cuda', '0', etc.).
        """
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold
        self.device = device

    def generate_labels(
        self,
        images_dir: str | Path,
        output_dir: str | Path,
        image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
    ) -> tuple[int, int]:
        """Generate YOLO pose labels for all images in a directory.

        Args:
            images_dir: Directory containing images to annotate.
            output_dir: Directory to save generated label files.
            image_extensions: File extensions to process.

        Returns:
            Tuple of (total_images, total_detections).
        """
        images_dir = Path(images_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image_files = sorted(
            f
            for f in images_dir.iterdir()
            if f.suffix.lower() in image_extensions
        )

        if not image_files:
            print(f"No images found in {images_dir}")
            return 0, 0

        total_detections = 0

        for img_path in tqdm(image_files, desc="Generating bootstrap labels"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            results = self.model(
                img,
                conf=self.confidence_threshold,
                device=self.device,
                verbose=False,
            )

            label_path = output_dir / f"{img_path.stem}.txt"
            lines: list[str] = []

            for result in results:
                if result.keypoints is None or result.boxes is None:
                    continue

                img_h, img_w = result.orig_shape

                for box, kps in zip(result.boxes, result.keypoints):
                    # Bounding box in YOLO format
                    xyxy = box.xyxy[0].cpu().numpy()
                    cx = ((xyxy[0] + xyxy[2]) / 2) / img_w
                    cy = ((xyxy[1] + xyxy[3]) / 2) / img_h
                    bw = (xyxy[2] - xyxy[0]) / img_w
                    bh = (xyxy[3] - xyxy[1]) / img_h

                    # Keypoints
                    kp_data = kps.data[0].cpu().numpy()  # [17, 3] or [17, 2]
                    kp_parts: list[str] = []

                    for kp in kp_data:
                        kx = float(kp[0]) / img_w
                        ky = float(kp[1]) / img_h
                        kv = 2 if len(kp) > 2 and float(kp[2]) > 0.5 else 0
                        kp_parts.extend([f"{kx:.6f}", f"{ky:.6f}", str(kv)])

                    line = f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} " + " ".join(kp_parts)
                    lines.append(line)
                    total_detections += 1

            with open(label_path, "w") as f:
                f.write("\n".join(lines))

        print(f"Generated labels for {len(image_files)} images ({total_detections} detections)")
        return len(image_files), total_detections

    def generate_visualization(
        self,
        images_dir: str | Path,
        output_dir: str | Path,
        image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
    ) -> int:
        """Generate visualizations of bootstrap predictions for review.

        Creates annotated images showing detected poses so you can quickly
        assess which images need the most correction.

        Args:
            images_dir: Directory containing images.
            output_dir: Directory to save visualization images.
            image_extensions: File extensions to process.

        Returns:
            Number of images processed.
        """
        images_dir = Path(images_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image_files = sorted(
            f
            for f in images_dir.iterdir()
            if f.suffix.lower() in image_extensions
        )

        for img_path in tqdm(image_files, desc="Generating visualizations"):
            results = self.model(
                str(img_path),
                conf=self.confidence_threshold,
                device=self.device,
                verbose=False,
            )

            for result in results:
                annotated = result.plot()
                out_path = output_dir / f"viz_{img_path.name}"
                cv2.imwrite(str(out_path), annotated)

        return len(image_files)

    def evaluate_predictions(
        self,
        images_dir: str | Path,
        image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
    ) -> dict[str, float]:
        """Quick quality assessment of bootstrap predictions.

        Reports statistics useful for deciding which images need correction.

        Args:
            images_dir: Directory containing images.
            image_extensions: File extensions to process.

        Returns:
            Dictionary with quality metrics.
        """
        images_dir = Path(images_dir)
        image_files = sorted(
            f for f in images_dir.iterdir() if f.suffix.lower() in image_extensions
        )

        detection_counts: list[int] = []
        avg_confidences: list[float] = []
        keypoint_visibilities: list[float] = []

        for img_path in tqdm(image_files, desc="Evaluating predictions"):
            results = self.model(
                str(img_path),
                conf=self.confidence_threshold,
                device=self.device,
                verbose=False,
            )

            for result in results:
                n_detections = len(result.boxes) if result.boxes is not None else 0
                detection_counts.append(n_detections)

                if result.boxes is not None and len(result.boxes) > 0:
                    confs = result.boxes.conf.cpu().numpy()
                    avg_confidences.append(float(np.mean(confs)))

                if result.keypoints is not None and len(result.keypoints) > 0:
                    kp_data = result.keypoints.data.cpu().numpy()
                    if kp_data.shape[-1] >= 3:
                        visible_ratio = float(np.mean(kp_data[:, :, 2] > 0.5))
                        keypoint_visibilities.append(visible_ratio)

        detection_arr = np.array(detection_counts)

        return {
            "total_images": len(image_files),
            "avg_detections_per_image": (
                float(np.mean(detection_arr)) if len(detection_arr) > 0 else 0
            ),
            "images_with_2_detections": int(np.sum(detection_arr == 2)),
            "images_with_0_detections": int(np.sum(detection_arr == 0)),
            "avg_confidence": float(np.mean(avg_confidences)) if avg_confidences else 0,
            "avg_keypoint_visibility": (
                float(np.mean(keypoint_visibilities)) if keypoint_visibilities else 0
            ),
        }
