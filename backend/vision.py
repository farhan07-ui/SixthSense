
import sys
import time
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DEVELOPMENT_DIR = BASE_DIR / "development"

if str(DEVELOPMENT_DIR) not in sys.path:
    sys.path.insert(0, str(DEVELOPMENT_DIR))

from obstacle_prioritization import prioritize_obstacles
import sixthsense_object_depth_v2 as depth_pipeline

previous_decision = None
consecutive_count = 0
frame_count = 0


def initialize_models():
    """Load and verify the existing SixthSense models."""

    depth_pipeline.load_models()

    if (
        depth_pipeline.yolo_model is None
        or depth_pipeline.depth_session is None
    ):
        raise RuntimeError("SixthSense models could not be loaded.")

    return True


def process_frame(frame):
    """Process one camera frame and return structured detection data."""

    global previous_decision, consecutive_count, frame_count

    frame_count += 1

    if (frame_count - 1) % depth_pipeline.PROCESS_EVERY_N_FRAMES != 0:
        return None

    if (
        depth_pipeline.yolo_model is None
        or depth_pipeline.depth_session is None
    ):
        initialize_models()

    start_time = time.time()

    # YOLO detection
    results = depth_pipeline.yolo_model.predict(
        frame,
        imgsz=416,
        conf=0.25,
        device="cpu",
        verbose=False
    )
    # DEBUG: Check raw YOLO detections
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            object_name = depth_pipeline.yolo_model.names[class_id]

            print(
                f"RAW YOLO: {object_name} | "
                f"Confidence: {confidence:.2f}"
            )

    # Depth estimation
    depth_map = depth_pipeline.estimate_depth(frame)

    # Associate objects with depth
    annotated_frame, detected_objects = (
        depth_pipeline.associate_objects_with_depth(
            frame,
            depth_map,
            results
        )
    )

    # Filter navigation obstacles
    potential_obstacles = depth_pipeline.filter_navigation_obstacles(
        detected_objects
    )

    # Prepare prioritisation input
    prioritization_input = []

    for obstacle in potential_obstacles:
        prioritization_input.append({
            **obstacle,
            "name": obstacle["object"]
        })

    # Prioritise obstacles
    prioritized_obstacles = prioritize_obstacles(
        prioritization_input
    )

    # Group by direction
    directional_obstacles = depth_pipeline.group_obstacles_by_direction(
        prioritized_obstacles,
        frame_width=frame.shape[1]
    )

    # Movement decision
    current_decision = depth_pipeline.decide_movement_direction(
        directional_obstacles
    )

    movement_decision, previous_decision, consecutive_count = (
        depth_pipeline.stabilize_movement_decision(
            current_decision,
            previous_decision,
            consecutive_count
        )
    )

    # Prepare JSON-compatible objects
    objects = []

    for obstacle in prioritized_obstacles:
        objects.append({
            "name": obstacle["name"],
            "confidence": float(obstacle["confidence"]),
            "direction": obstacle["direction"],
            "relative_depth": (\n                float(obstacle["relative_depth"])\n                if obstacle.get("relative_depth") is not None\n                else None\n            ),
            "distance_level": obstacle["distance_level"],
            "priority_score": int(obstacle["priority_score"]),
            "priority_rank": obstacle["priority_rank"],\n            "priority": obstacle.get("priority"),
            "is_primary": bool(obstacle["is_primary"]),
            "bbox": list(obstacle["bbox"]),
            "alert": obstacle["alert"]
        })

    inference_time = time.time() - start_time

    return {
        "objects": objects,
        "movement_warning": movement_decision,
        "inference_time": round(inference_time, 3),
        "directional_obstacles": directional_obstacles,
        "annotated_frame": annotated_frame
    }
