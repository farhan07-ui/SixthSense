"""Evaluate SixthSense YOLO11n on a labelled YOLO-format dataset.

Example:
    python development/evaluate_yolo.py --data path/to/data.yaml
    python development/evaluate_yolo.py --data path/to/data.yaml --imgsz 320 --device cpu

The dataset YAML must define train/val (or val) and class names. Images must
have matching YOLO-format label files. Results are validation metrics, not a
guarantee of real-world navigation safety.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure YOLO detection precision, recall and mAP on labelled images."
    )
    parser.add_argument(
        "--data", required=True,
        help="Path to a YOLO dataset YAML file containing a labelled val split.",
    )
    parser.add_argument(
        "--model", default=str(PROJECT_ROOT / "yolo11n.pt"),
        help="YOLO weights path (default: project-root yolo11n.pt).",
    )
    parser.add_argument(
        "--imgsz", type=int, default=320,
        help="Validation image size. Default 320 matches backend/vision.py.",
    )
    parser.add_argument(
        "--batch", type=int, default=4,
        help="Validation batch size (reduce if memory is limited).",
    )
    parser.add_argument(
        "--device", default="cpu",
        help="Inference device, e.g. cpu or 0. Default cpu.",
    )
    parser.add_argument(
        "--project", default=str(PROJECT_ROOT / "runs" / "sixthsense_eval"),
        help="Directory in which Ultralytics saves evaluation outputs.",
    )
    parser.add_argument("--name", default="yolo11n_validation", help="Run name.")
    parser.add_argument(
        "--plots", action="store_true",
        help="Also save PR, confusion-matrix and other evaluation plots.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_path = Path(args.data).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()

    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {model_path}")
    if args.imgsz < 32:
        raise ValueError("--imgsz must be at least 32")
    if args.batch < 1:
        raise ValueError("--batch must be at least 1")

    print("\nSixthSense YOLO validation")
    print(f"Model:   {model_path}")
    print(f"Dataset: {data_path}")
    print(f"Image size: {args.imgsz} (live pipeline currently uses 320)")
    print("Device:  ", args.device)
    print("\nStarting validation. The validation split must contain correctly labelled images.\n")

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_path),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        plots=args.plots,
        project=args.project,
        name=args.name,
        exist_ok=True,
        verbose=True,
    )

    box = metrics.box
    summary = {
        "model": str(model_path),
        "dataset_yaml": str(data_path),
        "imgsz": args.imgsz,
        "device": args.device,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "per_class_map50_95": (
            [float(value) for value in box.maps]
            if getattr(box, "maps", None) is not None else []
        ),
        "fitness": float(getattr(metrics, "fitness", 0.0)),
    }

    save_dir = Path(getattr(metrics, "save_dir", args.project)).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    report_path = save_dir / "sixthsense_metrics.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n========== SIXTHSENSE YOLO RESULTS ==========")
    print(f"Precision:    {summary['precision']:.4f}")
    print(f"Recall:       {summary['recall']:.4f}")
    print(f"mAP50:        {summary['map50']:.4f}")
    print(f"mAP50-95:     {summary['map50_95']:.4f}")
    print(f"JSON report:  {report_path}")
    print("\nHow to read this:")
    print("- Precision: of the predicted objects, how many were correct.")
    print("- Recall: of the labelled objects, how many the model found.")
    print("- mAP50 and mAP50-95: standard object-detection benchmark metrics.")
    print("- For obstacle awareness, pay close attention to recall and inspect missed objects.")
    print("- These results apply only to this labelled validation set and these settings.")
    print("- This evaluates YOLO detections; it does not validate depth estimates,")
    print("  obstacle prioritisation, directional alerts, or end-to-end safety.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
