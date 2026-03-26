# Judo Pose Estimation

Custom pose estimation system for judo, designed to accurately detect and analyze two interacting judokas during throws, grappling, and transitions — where generic models like MediaPipe fail.

## Why Not MediaPipe?

MediaPipe struggles with judo because:
- **Body occlusion**: During throws, two bodies overlap and intertwine
- **Unusual poses**: Mid-throw positions are outside its training distribution
- **Two-person tracking**: Identity tracking breaks when bodies are close
- **Fast motion**: Throws cause blur and keypoint jitter

This project solves these problems by fine-tuning YOLOv8-pose on judo-specific data with a semi-supervised annotation workflow.

## Architecture

```
Input Image/Video
       │
       ▼
┌──────────────────────┐
│  YOLOv8-pose         │  Fine-tuned on judo data
│  (Detection + Pose)  │  Detects 2 judokas + 17 keypoints each
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Post-processing     │  Temporal smoothing (video)
│  & Role Detection    │  Tori/Uke classification
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Judo Analysis       │  Joint angles, throw phase detection
│                      │  (kuzushi → tsukuri → kake)
└──────────────────────┘
```

## Installation

```bash
# Clone the repository
git clone https://github.com/isaquelosoas/judo-pose-estimation.git
cd judo-pose-estimation

# Install with pip
pip install -e ".[dev]"
```

## Quick Start

### 1. Extract Frames from Video

```bash
# Extract at 5 FPS
judo-pose extract match_video.mp4 -o data/frames --fps 5

# Extract high-motion frames (likely throw moments)
judo-pose extract match_video.mp4 -o data/frames --mode motion
```

### 2. Bootstrap Annotations (Semi-Supervised)

Instead of annotating from scratch, generate initial predictions with a pretrained model, then correct them:

```bash
# Generate initial labels using pretrained COCO model
judo-pose bootstrap data/frames -o data/labels --visualize

# Review visualizations in data/labels/visualizations/
# Then correct labels in CVAT, Roboflow, or Label Studio
```

### 3. Prepare Dataset

```bash
# Split into train/val
judo-pose split data/frames data/labels -o data/dataset --val-ratio 0.2
```

### 4. Train

```bash
# Quick test (50 epochs, medium model)
judo-pose train data/dataset/dataset.yaml --epochs 50 --model yolov8m-pose.pt

# Full training with small dataset preset (< 200 images)
judo-pose train data/dataset/dataset.yaml --preset small

# Custom training with config file
judo-pose train data/dataset/dataset.yaml --config configs/small_dataset.yaml
```

### 5. Run Inference

```bash
# On a single image
judo-pose predict photo.jpg -o result.jpg --model runs/judo-pose/train/weights/best.pt

# On a video with temporal smoothing
judo-pose predict match.mp4 -o result.mp4 --model best.pt --smooth

# With judo analysis (joint angles, roles)
judo-pose predict photo.jpg --analyze --model best.pt
```

### 6. Analyze Throws

```bash
# Full throw analysis on a video
judo-pose analyze match.mp4 --model best.pt -o report.json
```

## Python API

```python
from judo_pose.inference import JudoPosePredictor, PoseVisualizer
from judo_pose.analysis import RoleClassifier, JointAngleCalculator, ThrowPhaseDetector

# Initialize
predictor = JudoPosePredictor("runs/judo-pose/train/weights/best.pt")
visualizer = PoseVisualizer()
role_classifier = RoleClassifier()
angle_calculator = JointAngleCalculator()

# Predict on image
detections = predictor.predict_image("judo_throw.jpg")

# Classify tori (attacker) vs uke (defender)
role_classifier.classify(detections)

# Compute joint angles
for det in detections:
    angles = angle_calculator.compute_all_angles(det)
    metrics = angle_calculator.get_technique_metrics(det)
    print(f"{det.role}: knee bend = {metrics['avg_knee_bend']}")

# Visualize
import cv2
img = cv2.imread("judo_throw.jpg")
result = visualizer.draw_poses(img, detections)
cv2.imwrite("result.jpg", result)
```

### Video Processing

```python
# Process video with throw detection
predictor = JudoPosePredictor("best.pt")
throw_detector = ThrowPhaseDetector()

all_detections = predictor.process_video(
    "match.mp4",
    output_path="annotated.mp4",
    temporal_smoothing=True,
)

throws = throw_detector.detect_throws_in_sequence(all_detections)
for throw in throws:
    print(f"Throw at frames {throw.start_frame}-{throw.end_frame}: {throw.throw_type}")
```

### Training API

```python
from judo_pose.training import JudoPoseTrainer, TrainingConfig

# Quick train
trainer = JudoPoseTrainer.quick_train("dataset.yaml", epochs=50)

# Or with full config
config = TrainingConfig.for_small_dataset("dataset.yaml")
config.epochs = 200
config.pose_loss_gain = 16.0  # Higher = more focus on keypoint accuracy

trainer = JudoPoseTrainer(config)
trainer.train()
trainer.export("onnx")  # Export for deployment
```

## Dataset Preparation Guide

### Annotation Workflow

1. **Extract frames**: Use `judo-pose extract` to pull frames from match videos
2. **Bootstrap**: Use `judo-pose bootstrap` to generate initial predictions
3. **Correct**: Load the images + bootstrap labels into an annotation tool:
   - [CVAT](https://cvat.ai) (free, open source)
   - [Roboflow](https://roboflow.com) (free tier available)
   - [Label Studio](https://labelstud.io) (free, open source)
4. **Convert**: Use `judo-pose convert` if your tool exports COCO format
5. **Split**: Use `judo-pose split` to create train/val sets

### How Many Images Do I Need?

| Dataset Size | Expected Quality | Notes |
|-------------|-----------------|-------|
| 50-100 | Basic | Noticeable improvement over MediaPipe |
| 200-300 | Good | Reliable for common throws |
| 500+ | Very good | Handles edge cases well |
| 1000+ | Production | Near-expert level accuracy |

### Tips for Labeling

- Focus on **throw moments** — these are where MediaPipe fails most
- Include both **standing** and **ground** positions
- Label **occluded keypoints** as visibility=1 (not 0) to teach the model about occlusion
- Include frames from **different camera angles** if possible
- Vary **gi colors** (white vs blue) in your training data

## Project Structure

```
judo-pose-estimation/
├── judo_pose/
│   ├── data/              # Data preparation & augmentation
│   │   ├── extract_frames.py   # Video → frames
│   │   ├── format_converter.py # COCO ↔ YOLO format
│   │   ├── augmentation.py     # Judo-specific augmentation
│   │   └── bootstrap.py        # Semi-supervised annotation
│   ├── training/          # Model training
│   │   ├── config.py      # Training configuration
│   │   └── trainer.py     # YOLOv8-pose fine-tuning
│   ├── inference/         # Inference engine
│   │   ├── predictor.py   # Image & video prediction
│   │   └── visualizer.py  # Pose visualization
│   ├── analysis/          # Judo-specific analysis
│   │   ├── role_classifier.py  # Tori vs Uke detection
│   │   ├── joint_angles.py     # Joint angle computation
│   │   └── throw_detector.py   # Throw phase detection
│   ├── utils/
│   │   └── keypoints.py   # Keypoint definitions & data classes
│   └── cli.py             # Command-line interface
├── configs/               # Training config presets
├── tests/                 # Unit tests
└── pyproject.toml
```

## Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU recommended (CPU works but is slower)

## License

MIT
