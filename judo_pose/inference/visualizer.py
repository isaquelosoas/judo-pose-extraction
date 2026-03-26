"""Visualization utilities for judo pose estimation results."""

import cv2
import numpy as np

from judo_pose.utils.keypoints import (
    JUDOKA_COLORS,
    LIMB_COLORS,
    SKELETON_CONNECTIONS,
    KeypointData,
)


class PoseVisualizer:
    """Draw pose estimation results on images with judo-specific styling.

    Features:
    - Color-coded skeletons for tori (attacker) and uke (defender)
    - Confidence-based keypoint sizing
    - Bounding box with role labels
    - Side-by-side comparison mode
    """

    def __init__(
        self,
        keypoint_radius: int = 5,
        line_thickness: int = 2,
        font_scale: float = 0.6,
        show_confidence: bool = True,
        show_bbox: bool = True,
        show_labels: bool = True,
    ):
        """Initialize the visualizer.

        Args:
            keypoint_radius: Radius of keypoint circles.
            line_thickness: Thickness of skeleton lines.
            font_scale: Font scale for text labels.
            show_confidence: Show confidence scores on keypoints.
            show_bbox: Draw bounding boxes.
            show_labels: Show role labels.
        """
        self.keypoint_radius = keypoint_radius
        self.line_thickness = line_thickness
        self.font_scale = font_scale
        self.show_confidence = show_confidence
        self.show_bbox = show_bbox
        self.show_labels = show_labels

    def draw_poses(
        self,
        image: np.ndarray,
        detections: list[KeypointData],
        copy: bool = True,
    ) -> np.ndarray:
        """Draw all detected poses on an image.

        Args:
            image: Input image (BGR, uint8).
            detections: List of detected poses.
            copy: Whether to copy the image before drawing.

        Returns:
            Annotated image.
        """
        canvas = image.copy() if copy else image

        for det in detections:
            color = JUDOKA_COLORS.get(det.role, JUDOKA_COLORS["unknown"])
            self._draw_skeleton(canvas, det, color)
            self._draw_keypoints(canvas, det, color)

            if self.show_bbox:
                self._draw_bbox(canvas, det, color)

        return canvas

    def _draw_skeleton(
        self,
        image: np.ndarray,
        detection: KeypointData,
        color: tuple[int, int, int],
    ) -> None:
        """Draw skeleton connections between keypoints."""
        kps = detection.keypoints

        for idx, (i, j) in enumerate(SKELETON_CONNECTIONS):
            if i >= len(kps) or j >= len(kps):
                continue

            kp1, kp2 = kps[i], kps[j]

            # Only draw if both keypoints are visible
            if kp1[2] < 0.3 or kp2[2] < 0.3:
                continue

            pt1 = (int(kp1[0]), int(kp1[1]))
            pt2 = (int(kp2[0]), int(kp2[1]))

            limb_color = LIMB_COLORS[idx] if idx < len(LIMB_COLORS) else color
            cv2.line(image, pt1, pt2, limb_color, self.line_thickness, cv2.LINE_AA)

    def _draw_keypoints(
        self,
        image: np.ndarray,
        detection: KeypointData,
        color: tuple[int, int, int],
    ) -> None:
        """Draw keypoint circles with confidence-based sizing."""
        for kp in detection.keypoints:
            if kp[2] < 0.3:
                continue

            center = (int(kp[0]), int(kp[1]))
            confidence = kp[2]

            # Scale radius by confidence
            radius = max(2, int(self.keypoint_radius * confidence))

            cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)
            cv2.circle(image, center, radius, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_bbox(
        self,
        image: np.ndarray,
        detection: KeypointData,
        color: tuple[int, int, int],
    ) -> None:
        """Draw bounding box with role label."""
        bbox = detection.bbox
        pt1 = (int(bbox[0]), int(bbox[1]))
        pt2 = (int(bbox[2]), int(bbox[3]))

        cv2.rectangle(image, pt1, pt2, color, self.line_thickness, cv2.LINE_AA)

        if self.show_labels:
            label = detection.role.upper()
            if self.show_confidence:
                label += f" {detection.person_confidence:.2f}"

            # Background for text
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1
            )
            cv2.rectangle(
                image,
                (pt1[0], pt1[1] - text_h - baseline - 4),
                (pt1[0] + text_w, pt1[1]),
                color,
                -1,
            )
            cv2.putText(
                image,
                label,
                (pt1[0], pt1[1] - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    def create_comparison(
        self,
        image: np.ndarray,
        detections_a: list[KeypointData],
        detections_b: list[KeypointData],
        label_a: str = "MediaPipe",
        label_b: str = "Custom Model",
    ) -> np.ndarray:
        """Create a side-by-side comparison of two pose estimation results.

        Useful for comparing MediaPipe vs your fine-tuned model.

        Args:
            image: Original image.
            detections_a: Detections from model A.
            detections_b: Detections from model B.
            label_a: Label for model A.
            label_b: Label for model B.

        Returns:
            Side-by-side comparison image.
        """
        vis_a = self.draw_poses(image, detections_a)
        vis_b = self.draw_poses(image, detections_b)

        # Add labels
        h = image.shape[0]
        cv2.putText(vis_a, label_a, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(vis_b, label_b, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        return np.hstack([vis_a, vis_b])

    @staticmethod
    def save_image(image: np.ndarray, path: str) -> None:
        """Save an annotated image to disk."""
        cv2.imwrite(path, image)

    @staticmethod
    def create_keypoint_heatmap(
        image: np.ndarray,
        detections: list[KeypointData],
        sigma: int = 20,
    ) -> np.ndarray:
        """Create a heatmap overlay showing keypoint confidence distributions.

        Args:
            image: Original image.
            detections: List of detected poses.
            sigma: Gaussian sigma for heatmap.

        Returns:
            Image with heatmap overlay.
        """
        h, w = image.shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)

        for det in detections:
            for kp in det.keypoints:
                if kp[2] < 0.3:
                    continue
                x, y, conf = int(kp[0]), int(kp[1]), kp[2]
                if 0 <= x < w and 0 <= y < h:
                    # Add Gaussian blob
                    y_coords, x_coords = np.ogrid[
                        max(0, y - 3 * sigma): min(h, y + 3 * sigma),
                        max(0, x - 3 * sigma): min(w, x + 3 * sigma),
                    ]
                    gaussian = np.exp(
                        -((x_coords - x) ** 2 + (y_coords - y) ** 2) / (2 * sigma ** 2)
                    )
                    slice_y = slice(max(0, y - 3 * sigma), min(h, y + 3 * sigma))
                    slice_x = slice(max(0, x - 3 * sigma), min(w, x + 3 * sigma))
                    heatmap[slice_y, slice_x] += gaussian * conf

        # Normalize and colorize
        if heatmap.max() > 0:
            heatmap = (heatmap / heatmap.max() * 255).astype(np.uint8)
        else:
            heatmap = heatmap.astype(np.uint8)

        colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image, 0.6, colored, 0.4, 0)
        return overlay
