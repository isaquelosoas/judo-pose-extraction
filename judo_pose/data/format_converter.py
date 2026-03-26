"""Convert between annotation formats (COCO JSON <-> YOLO pose format)."""

import json
from pathlib import Path

import numpy as np


class COCOToYOLOConverter:
    """Convert COCO keypoint annotations to YOLO pose format and vice versa.

    YOLO pose format (per line in .txt label file):
        class_id cx cy w h kp1_x kp1_y kp1_v kp2_x kp2_y kp2_v ...

    Where all coordinates are normalized [0, 1] and kp_v is visibility:
        0 = not labeled, 1 = labeled but occluded, 2 = labeled and visible
    """

    def __init__(self, num_keypoints: int = 17):
        self.num_keypoints = num_keypoints

    def coco_to_yolo(
        self,
        coco_json_path: str | Path,
        output_dir: str | Path,
        images_dir: str | Path | None = None,
    ) -> Path:
        """Convert a COCO keypoint JSON file to YOLO pose format labels.

        Args:
            coco_json_path: Path to the COCO JSON annotation file.
            output_dir: Directory to write YOLO .txt label files.
            images_dir: If provided, creates a dataset.yaml config file.

        Returns:
            Path to the output directory containing label files.
        """
        coco_json_path = Path(coco_json_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(coco_json_path) as f:
            coco_data = json.load(f)

        # Build image lookup
        images = {img["id"]: img for img in coco_data["images"]}

        # Group annotations by image
        annotations_by_image: dict[int, list[dict]] = {}
        for ann in coco_data["annotations"]:
            image_id = ann["image_id"]
            if image_id not in annotations_by_image:
                annotations_by_image[image_id] = []
            annotations_by_image[image_id].append(ann)

        converted_count = 0

        for image_id, image_info in images.items():
            img_w = image_info["width"]
            img_h = image_info["height"]
            filename = Path(image_info["file_name"]).stem

            label_path = output_dir / f"{filename}.txt"
            lines: list[str] = []

            for ann in annotations_by_image.get(image_id, []):
                if "keypoints" not in ann or "bbox" not in ann:
                    continue

                # Convert COCO bbox [x, y, w, h] to YOLO [cx, cy, w, h] normalized
                bx, by, bw, bh = ann["bbox"]
                cx = (bx + bw / 2) / img_w
                cy = (by + bh / 2) / img_h
                nw = bw / img_w
                nh = bh / img_h

                # Convert keypoints
                kps = ann["keypoints"]
                kp_parts: list[str] = []
                for i in range(0, len(kps), 3):
                    kx = kps[i] / img_w
                    ky = kps[i + 1] / img_h
                    kv = int(kps[i + 2])
                    kp_parts.extend([f"{kx:.6f}", f"{ky:.6f}", str(kv)])

                # class_id = 0 (person/judoka)
                line = f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f} " + " ".join(kp_parts)
                lines.append(line)

            with open(label_path, "w") as f:
                f.write("\n".join(lines))

            converted_count += 1

        print(f"Converted {converted_count} images from COCO to YOLO format")

        # Create dataset.yaml if images_dir is provided
        if images_dir is not None:
            self._create_dataset_yaml(output_dir.parent, images_dir, output_dir)

        return output_dir

    def yolo_to_coco(
        self,
        labels_dir: str | Path,
        images_dir: str | Path,
        output_path: str | Path,
    ) -> Path:
        """Convert YOLO pose format labels back to COCO JSON.

        Args:
            labels_dir: Directory containing YOLO .txt label files.
            images_dir: Directory containing the corresponding images.
            output_path: Path for the output COCO JSON file.

        Returns:
            Path to the output COCO JSON file.
        """
        import cv2

        labels_dir = Path(labels_dir)
        images_dir = Path(images_dir)
        output_path = Path(output_path)

        coco_data: dict = {
            "images": [],
            "annotations": [],
            "categories": [
                {
                    "id": 1,
                    "name": "judoka",
                    "supercategory": "person",
                    "keypoints": [
                        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
                        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                        "left_wrist", "right_wrist", "left_hip", "right_hip",
                        "left_knee", "right_knee", "left_ankle", "right_ankle",
                    ],
                    "skeleton": [
                        [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
                        [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
                        [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],
                        [2, 4], [3, 5],
                    ],
                }
            ],
        }

        image_id = 0
        annotation_id = 0

        for label_file in sorted(labels_dir.glob("*.txt")):
            # Find corresponding image
            img_path = None
            for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                candidate = images_dir / f"{label_file.stem}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break

            if img_path is None:
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue

            img_h, img_w = img.shape[:2]

            coco_data["images"].append({
                "id": image_id,
                "file_name": img_path.name,
                "width": img_w,
                "height": img_h,
            })

            with open(label_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5 + self.num_keypoints * 3:
                        continue

                    # Parse bbox
                    cx = float(parts[1]) * img_w
                    cy = float(parts[2]) * img_h
                    bw = float(parts[3]) * img_w
                    bh = float(parts[4]) * img_h

                    bbox = [cx - bw / 2, cy - bh / 2, bw, bh]

                    # Parse keypoints
                    keypoints: list[float] = []
                    for i in range(self.num_keypoints):
                        base = 5 + i * 3
                        kx = float(parts[base]) * img_w
                        ky = float(parts[base + 1]) * img_h
                        kv = int(parts[base + 2])
                        keypoints.extend([kx, ky, kv])

                    num_visible = sum(
                        1 for i in range(2, len(keypoints), 3) if keypoints[i] > 0
                    )

                    coco_data["annotations"].append({
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": bbox,
                        "area": bw * bh,
                        "keypoints": keypoints,
                        "num_keypoints": num_visible,
                        "iscrowd": 0,
                    })
                    annotation_id += 1

            image_id += 1

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(coco_data, f, indent=2)

        print(f"Converted {image_id} images to COCO format at {output_path}")
        return output_path

    def _create_dataset_yaml(
        self,
        dataset_root: Path,
        images_dir: str | Path,
        labels_dir: Path,
    ) -> Path:
        """Create a dataset.yaml configuration file for YOLO training."""
        import yaml

        config = {
            "path": str(dataset_root.resolve()),
            "train": str(Path(images_dir).resolve()),
            "val": str(Path(images_dir).resolve()),
            "kpt_shape": [self.num_keypoints, 3],
            "names": {0: "judoka"},
        }

        yaml_path = dataset_root / "dataset.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)

        print(f"Created dataset config at {yaml_path}")
        return yaml_path


def create_empty_dataset_structure(root_dir: str | Path) -> dict[str, Path]:
    """Create an empty dataset directory structure for YOLO training.

    Structure:
        root_dir/
            images/
                train/
                val/
            labels/
                train/
                val/
            dataset.yaml

    Returns:
        Dictionary with paths to each directory.
    """
    root_dir = Path(root_dir)
    paths = {
        "images_train": root_dir / "images" / "train",
        "images_val": root_dir / "images" / "val",
        "labels_train": root_dir / "labels" / "train",
        "labels_val": root_dir / "labels" / "val",
    }

    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    print(f"Created dataset structure at {root_dir}")
    return paths


def split_dataset(
    images_dir: str | Path,
    labels_dir: str | Path,
    output_dir: str | Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, Path]:
    """Split a flat dataset into train/val sets.

    Args:
        images_dir: Directory containing all images.
        labels_dir: Directory containing all YOLO label files.
        output_dir: Root directory for the split dataset.
        val_ratio: Fraction of data for validation.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary with paths to the split directories.
    """
    import shutil

    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)

    # Get matched image-label pairs
    image_files = sorted(images_dir.glob("*"))
    image_files = [f for f in image_files if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]

    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(image_files))
    n_val = max(1, int(len(image_files) * val_ratio))

    val_indices = set(indices[:n_val].tolist())

    paths = create_empty_dataset_structure(output_dir)

    for i, img_file in enumerate(image_files):
        label_file = labels_dir / f"{img_file.stem}.txt"

        if i in val_indices:
            dest_img = paths["images_val"]
            dest_lbl = paths["labels_val"]
        else:
            dest_img = paths["images_train"]
            dest_lbl = paths["labels_train"]

        shutil.copy2(img_file, dest_img / img_file.name)
        if label_file.exists():
            shutil.copy2(label_file, dest_lbl / label_file.name)

    n_train = len(image_files) - n_val
    print(f"Split dataset: {n_train} train, {n_val} val")
    return paths
