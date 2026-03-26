"""Training pipeline for judo pose estimation models."""

from judo_pose.training.config import TrainingConfig
from judo_pose.training.trainer import JudoPoseTrainer

__all__ = ["JudoPoseTrainer", "TrainingConfig"]
