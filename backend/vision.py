"""Low-latency, CPU-friendly real-time vision pipeline for SixthSense.

Depth scores are relative model outputs, not calibrated distances in metres.
"""
import threading
import time
from pathlib import Path
import sys

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DEVELOPMENT_DIR = BASE_DIR / "development"
if str(DEVELOPMENT_DIR) not in sys.path:
    sys.path.insert(0, str(DEVELOPMENT_DIR))

from obstacle_prioritization import prioritize_obstacles
import sixthsense_object_depth_v2 as depth_pipeline

# i3-class CPU defaults: reduce input pixels and avoid running the heavier
# monocular-depth model on every incoming camera frame.
MAX_FRAME_SIDE = 640
YOLO_IMAGE_SIZE = 320
YOLO_CONFIDENCE = 0.40
DEPTH_REFRESH_INTERVAL = 3
DEPTH_EMA_CURRENT_WEIGHT = 0.65
TRACK_MAX_GAP = 5
YOLO_IOU = 0.50

previous_decision = None
consecutive_count = 0
frame_count = 0
_cached_depth = None
_cached_shape = None
_cached_depth_age = DEPTH_REFRESH_INTERVAL
_tracks = []
_track_id = 0
_model_lock = threading.Lock()


def initialize_models():
    """Load models once and configure conservative CPU threading."""
    depth_pipeline.load_models()
    if depth_pipeline.yolo_model is None or depth_pipeline.depth_session is None:
        raise RuntimeError("SixthSense models could not be loaded.")
    return True


def _resize_for_inference(frame):
    height, width = frame.shape[:2]
    scale = min(1.0, MAX_FRAME_SIDE / float(max(height, width)))
    if scale >= 1.0:
        return frame, 1.0
    resized = cv2.resize(
        frame,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _smooth_depths(detections):
    """EMA-smooth depth for short-lived same-class tracks; never invent depth."""
    global _tracks, _track_id
    for track in _tracks:
        track["missed"] += 1

    for detection in detections:
        best_track = None
        best_iou = 0.0
        for track in _tracks:
            if track["class"] != detection["object"] or track["matched"]:
                continue
            overlap = _iou(track["bbox"], detection["bbox"])
            if overlap > best_iou:
                best_iou, best_track = overlap, track

        current_depth = detection.get("relative_depth")
        if best_track is not None and best_iou >= 0.25:
            best_track["missed"] = 0
            best_track["matched"] = True
            old_depth = best_track.get("depth")
            if current_depth is not None and old_depth is not None:
                current_depth = (
                    DEPTH_EMA_CURRENT_WEIGHT * float(current_depth)
                    + (1.0 - DEPTH_EMA_CURRENT_WEIGHT) * float(old_depth)
                )
            elif current_depth is None:
                current_depth = old_depth
            best_track["bbox"] = detection["bbox"]
            best_track["depth"] = current_depth
        else:
            _track_id += 1
            best_track = {
                "id": _track_id, "class": detection["object"],
                "bbox": detection["bbox"], "depth": current_depth,
                "missed": 0, "matched": True,
            }
            _tracks.append(best_track)

        detection["relative_depth"] = current_depth

    _tracks = [track for track in _tracks if track["missed"] <= TRACK_MAX_GAP]
    for track in _tracks:
        track["matched"] = False


def process_frame(frame):
    """Process the newest frame; no intentional every-N-frame dropping."""
    global previous_decision, consecutive_count, frame_count
    global _cached_depth, _cached_shape, _cached_depth_age

    if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
        return None

    if depth_pipeline.yolo_model is None or depth_pipeline.depth_session is None:
        initialize_models()

    start_time = time.perf_counter()
    original_height, original_width = frame.shape[:2]
    inference_frame, scale = _resize_for_inference(frame)
    inference_height, inference_width = inference_frame.shape[:2]
    frame_count += 1

    # Refresh depth periodically to save CPU. Reuse is only allowed while
    # frame dimensions remain constant; the depth remains explicitly relative.
    needs_depth = (
        _cached_depth is None
        or _cached_shape != (inference_height, inference_width)
        or _cached_depth_age >= DEPTH_REFRESH_INTERVAL - 1
    )
    with _model_lock:
        results = depth_pipeline.yolo_model.predict(
            inference_frame,
            imgsz=YOLO_IMAGE_SIZE,
            conf=YOLO_CONFIDENCE,
            iou=YOLO_IOU,
            max_det=50,
            device="cpu",
            verbose=False,
        )
        if needs_depth:
            _cached_depth = depth_pipeline.estimate_depth(inference_frame)
            _cached_shape = (inference_height, inference_width)
            _cached_depth_age = 0
        else:
            _cached_depth_age += 1
        depth_map = _cached_depth

    annotated_frame, detected_objects = depth_pipeline.associate_objects_with_depth(
        inference_frame, depth_map, results
    )

    # Convert boxes to source-frame coordinates for the existing API contract.
    if scale != 1.0:
        inverse_scale = 1.0 / scale
        for item in detected_objects:
            x1, y1, x2, y2 = item["bbox"]
            item["bbox"] = (
                max(0, min(original_width - 1, int(round(x1 * inverse_scale)))),
                max(0, min(original_height - 1, int(round(y1 * inverse_scale)))),
                max(1, min(original_width, int(round(x2 * inverse_scale)))),
                max(1, min(original_height, int(round(y2 * inverse_scale)))),
            )

    _smooth_depths(detected_objects)
    potential_obstacles = depth_pipeline.filter_navigation_obstacles(detected_objects)
    prioritization_input = [{**item, "name": item["object"]} for item in potential_obstacles]
    prioritized_obstacles = prioritize_obstacles(prioritization_input)

    directional_obstacles = depth_pipeline.group_obstacles_by_direction(
        prioritized_obstacles, frame_width=original_width
    )
    current_decision = depth_pipeline.decide_movement_direction(directional_obstacles)
    movement_decision, previous_decision, consecutive_count = (
        depth_pipeline.stabilize_movement_decision(
            current_decision, previous_decision, consecutive_count
        )
    )

    objects = [{
        "name": obstacle["name"],
        "confidence": float(obstacle["confidence"]),
        "direction": obstacle["direction"],
        "relative_depth": (
            float(obstacle["relative_depth"])
            if obstacle.get("relative_depth") is not None else None
        ),
        "distance_level": obstacle["distance_level"],
        "priority_score": int(obstacle["priority_score"]),
        "priority_rank": obstacle["priority_rank"],
        "priority": obstacle.get("priority"),
        "is_primary": bool(obstacle["is_primary"]),
        "bbox": list(obstacle["bbox"]),
        "alert": obstacle["alert"],
    } for obstacle in prioritized_obstacles]

    return {
        "objects": objects,
        "movement_warning": movement_decision,
        "inference_time": round(time.perf_counter() - start_time, 3),
        "directional_obstacles": directional_obstacles,
        "annotated_frame": annotated_frame,
    }
