"""Training configuration for judo pose estimation."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class TrainingConfig:
    """Configuration for training a YOLOv8-pose model on judo data.

    Attributes:
        model_name: Base YOLO model to fine-tune.
        dataset_yaml: Path to the dataset.yaml configuration file.
        epochs: Number of training epochs.
        image_size: Input image size (square).
        batch_size: Training batch size. Use -1 for auto-batch.
        learning_rate: Initial learning rate.
        optimizer: Optimizer name ('SGD', 'Adam', 'AdamW').
        patience: Early stopping patience (epochs).
        freeze_layers: Number of backbone layers to freeze (0 = train all).
        augment: Enable built-in YOLO augmentation.
        mosaic: Mosaic augmentation probability.
        mixup: Mixup augmentation probability.
        device: Device string ('auto', 'cpu', '0', '0,1', etc.).
        project: Project directory for saving runs.
        name: Experiment name.
        resume: Path to checkpoint to resume from, or False.
        workers: Number of dataloader workers.
        seed: Random seed for reproducibility.
        cos_lr: Use cosine learning rate scheduler.
        warmup_epochs: Number of warmup epochs.
        weight_decay: Weight decay for regularization.
        box_loss_gain: Box loss gain multiplier.
        pose_loss_gain: Pose/keypoint loss gain multiplier.
        kobj_loss_gain: Keypoint objectness loss gain.
        close_mosaic: Disable mosaic for last N epochs.
    """

    # Model
    model_name: str = "yolov8x-pose.pt"
    dataset_yaml: str = "dataset.yaml"

    # Training
    epochs: int = 100
    image_size: int = 640
    batch_size: int = 16
    learning_rate: float = 0.01
    optimizer: str = "AdamW"
    patience: int = 20
    freeze_layers: int = 0
    seed: int = 42

    # Augmentation
    augment: bool = True
    mosaic: float = 1.0
    mixup: float = 0.1
    close_mosaic: int = 10

    # Learning rate schedule
    cos_lr: bool = True
    warmup_epochs: float = 3.0
    weight_decay: float = 0.0005

    # Loss weights (tuned for judo — higher pose loss for keypoint accuracy)
    box_loss_gain: float = 7.5
    pose_loss_gain: float = 14.0
    kobj_loss_gain: float = 2.0

    # System
    device: str = "auto"
    project: str = "runs/judo-pose"
    name: str = "train"
    resume: str | bool = False
    workers: int = 8

    # Validation
    val_interval: int = 1

    # Extra YOLO training args
    extra_args: dict = field(default_factory=dict)

    def to_yolo_args(self) -> dict:
        """Convert to a dictionary of YOLO training arguments."""
        args = {
            "data": self.dataset_yaml,
            "epochs": self.epochs,
            "imgsz": self.image_size,
            "batch": self.batch_size,
            "lr0": self.learning_rate,
            "optimizer": self.optimizer,
            "patience": self.patience,
            "freeze": self.freeze_layers if self.freeze_layers > 0 else None,
            "augment": self.augment,
            "mosaic": self.mosaic,
            "mixup": self.mixup,
            "close_mosaic": self.close_mosaic,
            "cos_lr": self.cos_lr,
            "warmup_epochs": self.warmup_epochs,
            "weight_decay": self.weight_decay,
            "box": self.box_loss_gain,
            "pose": self.pose_loss_gain,
            "kobj": self.kobj_loss_gain,
            "device": self.device if self.device != "auto" else None,
            "project": self.project,
            "name": self.name,
            "resume": self.resume if self.resume else False,
            "workers": self.workers,
            "seed": self.seed,
            "val": True,
        }
        # Remove None values
        args = {k: v for k, v in args.items() if v is not None}
        args.update(self.extra_args)
        return args

    def save(self, path: str | Path) -> None:
        """Save config to a YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            k: v
            for k, v in self.__dict__.items()
            if not k.startswith("_")
        }

        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> "TrainingConfig":
        """Load config from a YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)

    @classmethod
    def for_small_dataset(cls, dataset_yaml: str = "dataset.yaml") -> "TrainingConfig":
        """Preset for small datasets (< 200 images).

        Uses aggressive augmentation, lower LR, and longer training.
        """
        return cls(
            dataset_yaml=dataset_yaml,
            epochs=200,
            batch_size=8,
            learning_rate=0.001,
            patience=30,
            freeze_layers=10,  # Freeze most of the backbone
            mosaic=1.0,
            mixup=0.3,
            close_mosaic=20,
            warmup_epochs=5.0,
            pose_loss_gain=16.0,
            name="train-small-dataset",
        )

    @classmethod
    def for_medium_dataset(cls, dataset_yaml: str = "dataset.yaml") -> "TrainingConfig":
        """Preset for medium datasets (200-1000 images)."""
        return cls(
            dataset_yaml=dataset_yaml,
            epochs=150,
            batch_size=16,
            learning_rate=0.005,
            patience=25,
            freeze_layers=5,
            pose_loss_gain=14.0,
            name="train-medium-dataset",
        )

    @classmethod
    def for_large_dataset(cls, dataset_yaml: str = "dataset.yaml") -> "TrainingConfig":
        """Preset for large datasets (1000+ images)."""
        return cls(
            dataset_yaml=dataset_yaml,
            epochs=100,
            batch_size=32,
            learning_rate=0.01,
            patience=20,
            freeze_layers=0,
            pose_loss_gain=12.0,
            name="train-large-dataset",
        )
