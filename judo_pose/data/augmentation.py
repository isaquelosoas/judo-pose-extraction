"""Judo-specific data augmentation pipeline using Albumentations."""

from typing import Any

import albumentations as albu
import cv2
import numpy as np


class JudoAugmentation:
    """Data augmentation pipeline optimized for judo pose estimation.

    Handles judo-specific challenges:
    - Heavy occlusion between fighters
    - Motion blur from fast throws
    - Varying camera angles and lighting
    - Gi (uniform) textures and colors
    """

    def __init__(
        self,
        image_size: int = 640,
        difficulty: str = "medium",
    ):
        """Initialize the augmentation pipeline.

        Args:
            image_size: Target image size (square).
            difficulty: Augmentation difficulty — 'light', 'medium', or 'heavy'.
        """
        self.image_size = image_size
        self.difficulty = difficulty
        self.transform = self._build_transform()

    def _build_transform(self) -> albu.Compose:
        """Build the augmentation pipeline based on difficulty level."""
        base_transforms = [
            albu.Resize(self.image_size, self.image_size),
        ]

        if self.difficulty == "light":
            aug_transforms = [
                albu.HorizontalFlip(p=0.5),
                albu.RandomBrightnessContrast(
                    brightness_limit=0.1, contrast_limit=0.1, p=0.3
                ),
                albu.GaussNoise(p=0.1),
            ]
        elif self.difficulty == "medium":
            aug_transforms = [
                albu.HorizontalFlip(p=0.5),
                albu.ShiftScaleRotate(
                    shift_limit=0.05, scale_limit=0.15, rotate_limit=15, p=0.5
                ),
                albu.RandomBrightnessContrast(
                    brightness_limit=0.2, contrast_limit=0.2, p=0.4
                ),
                albu.GaussNoise(p=0.2),
                albu.MotionBlur(blur_limit=7, p=0.3),
                albu.CLAHE(clip_limit=2.0, p=0.2),
                albu.HueSaturationValue(
                    hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=15, p=0.3
                ),
            ]
        else:  # heavy
            aug_transforms = [
                albu.HorizontalFlip(p=0.5),
                albu.ShiftScaleRotate(
                    shift_limit=0.1, scale_limit=0.25, rotate_limit=30, p=0.7
                ),
                albu.RandomBrightnessContrast(
                    brightness_limit=0.3, contrast_limit=0.3, p=0.5
                ),
                albu.GaussNoise(p=0.3),
                albu.MotionBlur(blur_limit=15, p=0.5),
                albu.GaussianBlur(blur_limit=7, p=0.3),
                albu.CLAHE(clip_limit=4.0, p=0.3),
                albu.HueSaturationValue(
                    hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=25, p=0.4
                ),
                albu.CoarseDropout(
                    max_holes=3,
                    max_height=int(self.image_size * 0.15),
                    max_width=int(self.image_size * 0.15),
                    min_holes=1,
                    fill_value=0,
                    p=0.3,
                ),
                albu.RandomShadow(p=0.2),
                albu.Perspective(scale=(0.02, 0.08), p=0.3),
            ]

        return albu.Compose(
            base_transforms + aug_transforms,
            keypoint_params=albu.KeypointParams(
                format="xy",
                remove_invisible=False,
                angle_in_degrees=True,
            ),
            bbox_params=albu.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
            ),
        )

    def __call__(
        self,
        image: np.ndarray,
        keypoints: list[tuple[float, float]] | None = None,
        bboxes: list[list[float]] | None = None,
        class_labels: list[int] | None = None,
    ) -> dict[str, Any]:
        """Apply augmentation to an image with optional annotations.

        Args:
            image: Input image (BGR, uint8).
            keypoints: List of (x, y) tuples.
            bboxes: List of [cx, cy, w, h] in YOLO normalized format.
            class_labels: List of class IDs for each bbox.

        Returns:
            Dictionary with augmented 'image', 'keypoints', 'bboxes'.
        """
        params: dict[str, Any] = {"image": image}

        if keypoints is not None:
            params["keypoints"] = keypoints
        else:
            params["keypoints"] = []

        if bboxes is not None:
            params["bboxes"] = bboxes
            params["class_labels"] = class_labels or [0] * len(bboxes)
        else:
            params["bboxes"] = []
            params["class_labels"] = []

        result = self.transform(**params)
        return result

    @staticmethod
    def simulate_occlusion(
        image: np.ndarray,
        occlusion_ratio: float = 0.3,
        num_regions: int = 2,
    ) -> np.ndarray:
        """Simulate body occlusion by adding random rectangles.

        This helps the model learn to handle partially visible judokas
        during throws and ground work.

        Args:
            image: Input image (BGR, uint8).
            occlusion_ratio: Max ratio of image area each rectangle can cover.
            num_regions: Number of occlusion rectangles.

        Returns:
            Image with simulated occlusions.
        """
        h, w = image.shape[:2]
        result = image.copy()

        for _ in range(num_regions):
            rect_w = int(w * np.random.uniform(0.05, occlusion_ratio))
            rect_h = int(h * np.random.uniform(0.05, occlusion_ratio))
            x = np.random.randint(0, max(1, w - rect_w))
            y = np.random.randint(0, max(1, h - rect_h))

            # Use a random solid color or the mean color of the region
            color = tuple(int(c) for c in np.random.randint(0, 255, 3))
            cv2.rectangle(result, (x, y), (x + rect_w, y + rect_h), color, -1)

        return result

    @staticmethod
    def simulate_motion_blur(
        image: np.ndarray,
        kernel_size: int = 15,
        angle: float | None = None,
    ) -> np.ndarray:
        """Apply directional motion blur to simulate fast movements.

        Args:
            image: Input image (BGR, uint8).
            kernel_size: Size of the blur kernel.
            angle: Direction of blur in degrees. Random if None.

        Returns:
            Motion-blurred image.
        """
        if angle is None:
            angle = np.random.uniform(0, 360)

        # Create motion blur kernel
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        center = kernel_size // 2
        cos_val = np.cos(np.radians(angle))
        sin_val = np.sin(np.radians(angle))

        for i in range(kernel_size):
            offset = i - center
            x = int(center + offset * cos_val)
            y = int(center + offset * sin_val)
            if 0 <= x < kernel_size and 0 <= y < kernel_size:
                kernel[y, x] = 1.0

        kernel /= kernel.sum() + 1e-7
        return cv2.filter2D(image, -1, kernel)
