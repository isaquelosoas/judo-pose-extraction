"""Command-line interface for judo pose estimation."""

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="judo-pose",
        description="Custom pose estimation system for judo combat analysis.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- Extract frames ---
    extract_parser = subparsers.add_parser("extract", help="Extract frames from video")
    extract_parser.add_argument("input", help="Video file or directory of videos")
    extract_parser.add_argument("-o", "--output", required=True, help="Output directory")
    extract_parser.add_argument("--fps", type=float, default=5.0, help="Target FPS (default: 5)")
    extract_parser.add_argument(
        "--mode",
        choices=["uniform", "motion"],
        default="uniform",
        help="Extraction mode",
    )
    extract_parser.add_argument("--max-frames", type=int, default=None, help="Max frames per video")
    extract_parser.add_argument(
        "--size",
        type=int,
        default=640,
        help="Output image size (square, default: 640)",
    )

    # --- Bootstrap annotations ---
    bootstrap_parser = subparsers.add_parser(
        "bootstrap", help="Generate initial annotations using pretrained model"
    )
    bootstrap_parser.add_argument("images_dir", help="Directory of images to annotate")
    bootstrap_parser.add_argument("-o", "--output", required=True, help="Output labels directory")
    bootstrap_parser.add_argument(
        "--model", default="yolov8x-pose.pt", help="Pretrained model (default: yolov8x-pose.pt)"
    )
    bootstrap_parser.add_argument(
        "--conf", type=float, default=0.3, help="Confidence threshold (default: 0.3)"
    )
    bootstrap_parser.add_argument(
        "--visualize", action="store_true", help="Generate visualizations"
    )
    bootstrap_parser.add_argument("--viz-dir", default=None, help="Visualization output directory")

    # --- Convert formats ---
    convert_parser = subparsers.add_parser("convert", help="Convert annotation formats")
    convert_parser.add_argument("input", help="Input file or directory")
    convert_parser.add_argument("-o", "--output", required=True, help="Output file or directory")
    convert_parser.add_argument(
        "--format",
        choices=["coco2yolo", "yolo2coco"],
        required=True,
        help="Conversion direction",
    )
    convert_parser.add_argument(
        "--images-dir", default=None, help="Images directory (for yolo2coco)"
    )

    # --- Train ---
    train_parser = subparsers.add_parser("train", help="Train/fine-tune pose model")
    train_parser.add_argument("dataset", help="Path to dataset.yaml")
    train_parser.add_argument(
        "--model", default="yolov8x-pose.pt", help="Base model (default: yolov8x-pose.pt)"
    )
    train_parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    train_parser.add_argument("--batch", type=int, default=16, help="Batch size")
    train_parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    train_parser.add_argument(
        "--preset",
        choices=["small", "medium", "large"],
        default=None,
        help="Use a training preset for dataset size",
    )
    train_parser.add_argument("--config", default=None, help="Path to training config YAML")
    train_parser.add_argument("--name", default="judo-train", help="Experiment name")
    train_parser.add_argument("--device", default="auto", help="Device (auto, cpu, 0, 0,1)")

    # --- Predict ---
    predict_parser = subparsers.add_parser("predict", help="Run inference on image or video")
    predict_parser.add_argument("input", help="Image or video file path")
    predict_parser.add_argument("-o", "--output", default=None, help="Output file path")
    predict_parser.add_argument(
        "--model", default="yolov8x-pose.pt", help="Model path (default: yolov8x-pose.pt)"
    )
    predict_parser.add_argument(
        "--conf", type=float, default=0.3, help="Confidence threshold"
    )
    predict_parser.add_argument("--show", action="store_true", help="Display results")
    predict_parser.add_argument("--analyze", action="store_true", help="Run judo analysis")
    predict_parser.add_argument(
        "--smooth", action="store_true", help="Apply temporal smoothing (video only)"
    )
    predict_parser.add_argument(
        "--json", dest="json_output", default=None, help="Save results as JSON"
    )

    # --- Analyze ---
    analyze_parser = subparsers.add_parser("analyze", help="Analyze judo technique from video")
    analyze_parser.add_argument("video", help="Video file path")
    analyze_parser.add_argument(
        "--model", default="yolov8x-pose.pt", help="Model path"
    )
    analyze_parser.add_argument("-o", "--output", default=None, help="Output JSON report path")

    # --- Split dataset ---
    split_parser = subparsers.add_parser("split", help="Split dataset into train/val")
    split_parser.add_argument("images_dir", help="Directory of images")
    split_parser.add_argument("labels_dir", help="Directory of labels")
    split_parser.add_argument("-o", "--output", required=True, help="Output dataset directory")
    split_parser.add_argument(
        "--val-ratio", type=float, default=0.2, help="Validation ratio (default: 0.2)"
    )
    split_parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "extract":
        _cmd_extract(args)
    elif args.command == "bootstrap":
        _cmd_bootstrap(args)
    elif args.command == "convert":
        _cmd_convert(args)
    elif args.command == "train":
        _cmd_train(args)
    elif args.command == "predict":
        _cmd_predict(args)
    elif args.command == "analyze":
        _cmd_analyze(args)
    elif args.command == "split":
        _cmd_split(args)


def _cmd_extract(args: argparse.Namespace) -> None:
    from judo_pose.data.extract_frames import FrameExtractor

    extractor = FrameExtractor(
        target_fps=args.fps,
        output_size=(args.size, args.size),
    )
    input_path = Path(args.input)

    if input_path.is_dir():
        extractor.extract_from_directory(
            input_path, args.output, mode=args.mode, max_frames_per_video=args.max_frames
        )
    else:
        extract_fn = (
            extractor.extract_uniform if args.mode == "uniform" else extractor.extract_motion_based
        )
        extract_fn(input_path, args.output, max_frames=args.max_frames)


def _cmd_bootstrap(args: argparse.Namespace) -> None:
    from judo_pose.data.bootstrap import BootstrapAnnotator

    annotator = BootstrapAnnotator(
        model_name=args.model,
        confidence_threshold=args.conf,
    )
    annotator.generate_labels(args.images_dir, args.output)

    if args.visualize:
        viz_dir = args.viz_dir or str(Path(args.output) / "visualizations")
        annotator.generate_visualization(args.images_dir, viz_dir)


def _cmd_convert(args: argparse.Namespace) -> None:
    from judo_pose.data.format_converter import COCOToYOLOConverter

    converter = COCOToYOLOConverter()

    if args.format == "coco2yolo":
        converter.coco_to_yolo(args.input, args.output, images_dir=args.images_dir)
    else:
        if args.images_dir is None:
            print("Error: --images-dir is required for yolo2coco conversion")
            sys.exit(1)
        converter.yolo_to_coco(args.input, args.images_dir, args.output)


def _cmd_train(args: argparse.Namespace) -> None:
    from judo_pose.training.config import TrainingConfig
    from judo_pose.training.trainer import JudoPoseTrainer

    if args.config:
        config = TrainingConfig.load(args.config)
    elif args.preset == "small":
        config = TrainingConfig.for_small_dataset(args.dataset)
    elif args.preset == "medium":
        config = TrainingConfig.for_medium_dataset(args.dataset)
    elif args.preset == "large":
        config = TrainingConfig.for_large_dataset(args.dataset)
    else:
        config = TrainingConfig(
            model_name=args.model,
            dataset_yaml=args.dataset,
            epochs=args.epochs,
            batch_size=args.batch,
            image_size=args.imgsz,
            device=args.device,
            name=args.name,
        )

    trainer = JudoPoseTrainer(config)
    trainer.train()

    best_path = trainer.get_best_model_path()
    if best_path:
        print(f"\nBest model saved at: {best_path}")


def _cmd_predict(args: argparse.Namespace) -> None:
    from judo_pose.inference.predictor import JudoPosePredictor
    from judo_pose.inference.visualizer import PoseVisualizer

    predictor = JudoPosePredictor(
        model_path=args.model,
        confidence_threshold=args.conf,
    )

    input_path = Path(args.input)
    is_video = input_path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}

    if is_video:
        all_detections = predictor.process_video(
            input_path,
            output_path=args.output,
            show=args.show,
            temporal_smoothing=args.smooth,
        )
        if args.json_output:
            _save_detections_json(all_detections, args.json_output)
    else:
        import cv2

        detections = predictor.predict_image(input_path)
        visualizer = PoseVisualizer()

        img = cv2.imread(str(input_path))
        annotated = visualizer.draw_poses(img, detections)

        if args.output:
            cv2.imwrite(args.output, annotated)
            print(f"Saved to {args.output}")

        if args.show:
            cv2.imshow("Judo Pose", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        if args.analyze and detections:
            _print_analysis(detections)

        if args.json_output:
            _save_detections_json([detections], args.json_output)


def _cmd_analyze(args: argparse.Namespace) -> None:
    from judo_pose.analysis.role_classifier import RoleClassifier
    from judo_pose.analysis.throw_detector import ThrowPhaseDetector
    from judo_pose.inference.predictor import JudoPosePredictor

    predictor = JudoPosePredictor(model_path=args.model)
    role_classifier = RoleClassifier()
    throw_detector = ThrowPhaseDetector()

    print(f"Analyzing: {args.video}")
    all_detections = predictor.process_video(args.video, temporal_smoothing=True)

    # Classify roles for each frame
    for detections in all_detections:
        role_classifier.classify(detections)

    # Detect throws
    throws = throw_detector.detect_throws_in_sequence(all_detections)
    phase_summary = throw_detector.get_phase_summary(all_detections)

    report = {
        "video": args.video,
        "total_frames": len(all_detections),
        "phase_summary": phase_summary,
        "throws_detected": len(throws),
        "throws": [
            {
                "start_frame": t.start_frame,
                "end_frame": t.end_frame,
                "duration_frames": t.duration_frames,
                "type": t.throw_type,
                "confidence": t.confidence,
                "phases": [(f, p.value) for f, p in t.phases],
            }
            for t in throws
        ],
    }

    print(f"\n{'='*50}")
    print(f"Analysis Report: {args.video}")
    print(f"{'='*50}")
    print(f"Total frames: {report['total_frames']}")
    print(f"Throws detected: {report['throws_detected']}")
    print(f"Phase distribution: {phase_summary}")

    for i, throw in enumerate(throws):
        print(f"\nThrow {i + 1}:")
        print(f"  Frames: {throw.start_frame} - {throw.end_frame}")
        print(f"  Type: {throw.throw_type}")
        print(f"  Confidence: {throw.confidence:.2f}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nReport saved to {args.output}")


def _cmd_split(args: argparse.Namespace) -> None:
    from judo_pose.data.format_converter import split_dataset

    split_dataset(
        args.images_dir,
        args.labels_dir,
        args.output,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


def _print_analysis(detections: list) -> None:
    from judo_pose.analysis.joint_angles import JointAngleCalculator
    from judo_pose.analysis.role_classifier import RoleClassifier

    classifier = RoleClassifier()
    classifier.classify(detections)

    calculator = JointAngleCalculator()

    print(f"\nDetected {len(detections)} judoka(s)")
    for i, det in enumerate(detections):
        print(f"\n  Judoka {i + 1} ({det.role}):")
        print(f"    Confidence: {det.person_confidence:.2f}")
        print(f"    Visible keypoints: {det.num_visible}/{len(det.keypoints)}")

        angles = calculator.compute_all_angles(det)
        for joint, angle in angles.items():
            if angle is not None:
                print(f"    {joint}: {angle:.1f} deg")


def _save_detections_json(
    all_detections: list[list],
    output_path: str,
) -> None:
    data = []
    for frame_idx, detections in enumerate(all_detections):
        frame_data = {
            "frame": frame_idx,
            "detections": [
                {
                    "role": det.role,
                    "confidence": det.person_confidence,
                    "bbox": det.bbox,
                    "keypoints": det.keypoints,
                    "visible_keypoints": det.num_visible,
                }
                for det in detections
            ],
        }
        data.append(frame_data)

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved detections JSON to {output_path}")


if __name__ == "__main__":
    main()
