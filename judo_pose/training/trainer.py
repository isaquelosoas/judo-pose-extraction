"""Training pipeline for fine-tuning YOLOv8-pose on judo data."""

from pathlib import Path

from ultralytics import YOLO

from judo_pose.training.config import TrainingConfig


class JudoPoseTrainer:
    """Fine-tune YOLOv8-pose models for judo-specific pose estimation.

    This trainer wraps the Ultralytics training API with judo-specific
    defaults and convenience methods.

    Usage:
        config = TrainingConfig.for_small_dataset("path/to/dataset.yaml")
        trainer = JudoPoseTrainer(config)
        results = trainer.train()
        metrics = trainer.validate()
        trainer.export("onnx")
    """

    def __init__(self, config: TrainingConfig):
        """Initialize the trainer.

        Args:
            config: Training configuration.
        """
        self.config = config
        self.model = YOLO(config.model_name)
        self.results = None

    def train(self) -> object:
        """Run training with the configured parameters.

        Returns:
            Training results object from Ultralytics.
        """
        print(f"Starting training with model: {self.config.model_name}")
        print(f"Dataset: {self.config.dataset_yaml}")
        print(f"Epochs: {self.config.epochs}, Batch size: {self.config.batch_size}")
        print(f"Image size: {self.config.image_size}")
        print(f"Pose loss gain: {self.config.pose_loss_gain}")

        args = self.config.to_yolo_args()
        self.results = self.model.train(**args)
        return self.results

    def validate(self, data: str | None = None) -> object:
        """Run validation on the trained model.

        Args:
            data: Override dataset path for validation. Uses training data if None.

        Returns:
            Validation metrics object.
        """
        val_args: dict = {
            "imgsz": self.config.image_size,
        }
        if data is not None:
            val_args["data"] = data

        return self.model.val(**val_args)

    def export(
        self,
        format: str = "onnx",
        simplify: bool = True,
        dynamic: bool = False,
        half: bool = False,
    ) -> str:
        """Export the trained model to a deployment format.

        Args:
            format: Export format ('onnx', 'torchscript', 'tflite', 'engine', etc.).
            simplify: Simplify the ONNX model graph.
            dynamic: Enable dynamic input shapes.
            half: Export in FP16 precision.

        Returns:
            Path to the exported model file.
        """
        return self.model.export(
            format=format,
            simplify=simplify,
            dynamic=dynamic,
            half=half,
            imgsz=self.config.image_size,
        )

    def get_best_model_path(self) -> Path | None:
        """Get the path to the best model checkpoint from training.

        Returns:
            Path to best.pt, or None if training hasn't been run.
        """
        best_path = Path(self.config.project) / self.config.name / "weights" / "best.pt"
        if best_path.exists():
            return best_path
        return None

    def load_best_model(self) -> YOLO | None:
        """Load the best model checkpoint.

        Returns:
            YOLO model loaded from best.pt, or None if not found.
        """
        best_path = self.get_best_model_path()
        if best_path is not None:
            self.model = YOLO(str(best_path))
            return self.model
        return None

    def resume_training(self) -> object:
        """Resume training from the last checkpoint.

        Returns:
            Training results.
        """
        last_path = Path(self.config.project) / self.config.name / "weights" / "last.pt"
        if not last_path.exists():
            raise FileNotFoundError(f"No checkpoint found at {last_path}")

        self.model = YOLO(str(last_path))
        self.config.resume = str(last_path)
        return self.train()

    @classmethod
    def from_config_file(cls, config_path: str | Path) -> "JudoPoseTrainer":
        """Create a trainer from a YAML config file.

        Args:
            config_path: Path to the training config YAML file.

        Returns:
            Configured JudoPoseTrainer instance.
        """
        config = TrainingConfig.load(config_path)
        return cls(config)

    @classmethod
    def quick_train(
        cls,
        dataset_yaml: str,
        epochs: int = 50,
        model_name: str = "yolov8m-pose.pt",
    ) -> "JudoPoseTrainer":
        """Quick training with minimal configuration.

        Good for testing your dataset before a full training run.

        Args:
            dataset_yaml: Path to dataset.yaml.
            epochs: Number of epochs (default 50 for quick test).
            model_name: Base model (default medium for speed).

        Returns:
            Trained JudoPoseTrainer instance.
        """
        config = TrainingConfig(
            model_name=model_name,
            dataset_yaml=dataset_yaml,
            epochs=epochs,
            batch_size=8,
            image_size=640,
            name="quick-train",
        )
        trainer = cls(config)
        trainer.train()
        return trainer
