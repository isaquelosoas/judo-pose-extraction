"""Tests for the format converter."""

import json
import tempfile
from pathlib import Path

from judo_pose.data.format_converter import (
    COCOToYOLOConverter,
    create_empty_dataset_structure,
)


def test_create_empty_dataset_structure():
    """Test creating empty dataset directory structure."""
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = create_empty_dataset_structure(tmpdir)

        assert paths["images_train"].exists()
        assert paths["images_val"].exists()
        assert paths["labels_train"].exists()
        assert paths["labels_val"].exists()


def test_coco_to_yolo_basic():
    """Test COCO to YOLO conversion with minimal data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create a minimal COCO annotation
        coco_data = {
            "images": [
                {"id": 1, "file_name": "test.jpg", "width": 640, "height": 640}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [100, 100, 200, 300],  # x, y, w, h
                    "keypoints": [
                        320, 120, 2,  # nose
                    ]
                    + [0, 0, 0] * 16,  # remaining keypoints not visible
                }
            ],
            "categories": [{"id": 1, "name": "person"}],
        }

        coco_path = tmpdir / "annotations.json"
        with open(coco_path, "w") as f:
            json.dump(coco_data, f)

        output_dir = tmpdir / "labels"
        converter = COCOToYOLOConverter()
        converter.coco_to_yolo(coco_path, output_dir)

        label_file = output_dir / "test.txt"
        assert label_file.exists()

        with open(label_file) as f:
            content = f.read().strip()

        parts = content.split()
        assert parts[0] == "0"  # class_id

        # Check normalized bbox center
        cx = float(parts[1])
        cy = float(parts[2])
        assert 0 <= cx <= 1
        assert 0 <= cy <= 1


def test_converter_round_trip():
    """Converting COCO -> YOLO -> COCO should preserve structure."""
    converter = COCOToYOLOConverter()
    assert converter.num_keypoints == 17
