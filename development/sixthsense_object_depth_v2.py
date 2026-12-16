import json
import cv2
import numpy as np
import torch
import onnxruntime as ort
import time

from pathlib import Path
from ultralytics import YOLO
from obstacle_prioritization import prioritize_obstacles

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

YOLO_PATH = PROJECT_ROOT / "yolo11n.pt"
DEPTH_PATH = BASE_DIR / "depth" / "depth_anything_v2_vits_392.onnx"

INPUT_SIZE = 392
PROCESS_EVERY_N_FRAMES = 5

# Potential navigation obstacles recognised by COCO YOLO

NAVIGATION_OBSTACLE_CLASSES = {
    # People, vehicles and common street obstacles.
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "train",
    "bench",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",

    # Furniture and large household obstacles.
    "chair",
    "couch",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "refrigerator",
    "microwave",
    "oven",
    "sink",
    "potted plant",

    # Portable items and objects that may be left in walking paths.
    "suitcase",
    "backpack",
    "handbag",
    "umbrella",
    "skateboard",
    "sports ball",
    "bottle",
    "cup",
    "bowl",
    "book"
}


# --------------------------------------------------
# 2. LOAD MODELS
# --------------------------------------------------

yolo_model = None
depth_session = None


def load_models():

    global yolo_model, depth_session

    # Avoid loading the models more than once.
    if yolo_model is not None and depth_session is not None:
        return

    print("\n========================================")
    print(" SIXTHSENSE OBJECT-DEPTH ASSOCIATION")
    print("========================================")

    if not YOLO_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {YOLO_PATH}"
        )

    if not DEPTH_PATH.exists():
        raise FileNotFoundError(
            f"Depth model not found: {DEPTH_PATH}"
        )

    torch.set_num_threads(2)

    if yolo_model is None:

        print("\nLoading YOLO...")
        yolo_model = YOLO(str(YOLO_PATH))
        print("YOLO loaded!")

    if depth_session is None:

        print("\nLoading Depth Anything ONNX...")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        depth_session = ort.InferenceSession(
            str(DEPTH_PATH),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

        print("Depth model loaded!")


# --------------------------------------------------
# 3. PREPROCESS IMAGE FOR DEPTH MODEL
# --------------------------------------------------

def preprocess_depth(frame):

    height, width = frame.shape[:2]

    scale = min(INPUT_SIZE / width, INPUT_SIZE / height)

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_CUBIC
    )

    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    image = rgb.astype(np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    image = (image - mean) / std

    pad_left = (INPUT_SIZE - new_width) // 2
    pad_top = (INPUT_SIZE - new_height) // 2

    padded = np.zeros(
        (INPUT_SIZE, INPUT_SIZE, 3),
        dtype=np.float32
    )

    padded[
        pad_top:pad_top + new_height,
        pad_left:pad_left + new_width
    ] = image

    input_array = np.transpose(padded, (2, 0, 1))
    input_array = np.expand_dims(input_array, axis=0)

    padding_info = (pad_left, pad_top, new_width, new_height)

    return input_array, padding_info


# --------------------------------------------------
# 4. GENERATE DEPTH MAP
# --------------------------------------------------

def estimate_depth(frame):

    input_array, padding_info = preprocess_depth(frame)

    input_name = depth_session.get_inputs()[0].name
    output_name = depth_session.get_outputs()[0].name

    output = depth_session.run(
        [output_name],
        {input_name: input_array}
    )[0]

    depth = np.squeeze(output)

    pad_left, pad_top, new_width, new_height = padding_info

    depth = depth[
        pad_top:pad_top + new_height,
        pad_left:pad_left + new_width
    ]

    height, width = frame.shape[:2]

    depth = cv2.resize(
        depth,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    return depth


# --------------------------------------------------
# 5. DETERMINE OBJECT DIRECTION
# --------------------------------------------------

def get_direction(center_x, frame_width):

    if center_x < frame_width / 3:
        return "LEFT"

    elif center_x < 2 * frame_width / 3:
        return "CENTRE"

    else:
        return "RIGHT"


# --------------------------------------------------
# 6. CALCULATE DEPTH INSIDE EACH OBJECT BOX
# --------------------------------------------------



def associate_objects_with_depth(frame, depth_map, results):

    height, width = frame.shape[:2]
    annotated_frame = frame.copy()

    # Store structured information about detected objects.
    detected_objects = []

    # Draw boundaries between left, centre and right.
    first_boundary = width // 3
    second_boundary = 2 * width // 3

    cv2.line(annotated_frame, (first_boundary, 0),
             (first_boundary, height), (255, 255, 0), 1)

    cv2.line(annotated_frame, (second_boundary, 0),
             (second_boundary, height), (255, 255, 0), 1)

    boxes = results[0].boxes

    if boxes is None:
        return annotated_frame, detected_objects

    for box in boxes:

        confidence = float(box.conf[0].item())

        if confidence < 0.40:
            continue

        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

        class_id = int(box.cls[0].item())
        object_name = yolo_model.names[class_id]

        # Keep coordinates inside the image.
        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            continue

        # Select the central 50% of the bounding box.
        box_width = x2 - x1
        box_height = y2 - y1

        crop_x1 = x1 + box_width // 4
        crop_x2 = x2 - box_width // 4
        crop_y1 = y1 + box_height // 4
        crop_y2 = y2 - box_height // 4

        object_depth = depth_map[
            crop_y1:crop_y2,
            crop_x1:crop_x2
        ]

        valid_depth = object_depth[np.isfinite(object_depth)]

        if valid_depth.size == 0:
            median_depth = None
        else:
            median_depth = float(np.median(valid_depth))

        # Determine horizontal direction.
        center_x = (x1 + x2) // 2
        direction = get_direction(center_x, width)

        # Store structured detection information.
        detection = {
            "object": object_name,
            "direction": direction,
            "relative_depth": median_depth,
            "confidence": confidence,
            "bbox": (x1, y1, x2, y2)
        }

        detected_objects.append(detection)

        # Draw original bounding box.
        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Draw central sampling region.
        cv2.rectangle(
            annotated_frame,
            (crop_x1, crop_y1),
            (crop_x2, crop_y2),
            (255, 0, 0),
            1
        )

        depth_label = (
            f"{median_depth:.2f}"
            if median_depth is not None
            else "UNKNOWN"
        )

        label = (
            f"{object_name} | {direction} | "
            f"Depth: {depth_label}"
        )
        

        cv2.putText(
            annotated_frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    return annotated_frame, detected_objects



# --------------------------------------------------
# 7. FILTER POTENTIAL NAVIGATION OBSTACLES
# --------------------------------------------------

def filter_navigation_obstacles(detected_objects):

    potential_obstacles = []

    for detection in detected_objects:

        object_name = detection["object"].lower()

        if object_name in NAVIGATION_OBSTACLE_CLASSES:

            potential_obstacles.append(detection)

    return potential_obstacles


# --------------------------------------------------
# 8. GROUP OBSTACLES BY DIRECTION
# --------------------------------------------------

def _safe_finite_float(value):

    if isinstance(value, bool):
        return None

    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not np.isfinite(parsed):
        return None

    return parsed


def _get_overlapping_directions(bbox, frame_width):

    width = _safe_finite_float(frame_width)
    if width is None or width <= 0:
        return []

    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        return []

    x1 = _safe_finite_float(bbox[0])
    x2 = _safe_finite_float(bbox[2])
    if x1 is None or x2 is None:
        return []

    box_width = x2 - x1
    if box_width <= 0:
        return []

    first_boundary = width / 3.0
    second_boundary = 2.0 * width / 3.0
    min_overlap = 0.10 * box_width

    regions = (
        ("LEFT", 0.0, first_boundary),
        ("CENTRE", first_boundary, second_boundary),
        ("RIGHT", second_boundary, width)
    )

    matched = []

    for direction, start, end in regions:
        overlap = min(x2, end) - max(x1, start)
        if overlap > 0 and overlap >= min_overlap:
            matched.append(direction)

    return matched


def group_obstacles_by_direction(potential_obstacles, frame_width=None):

    directional_obstacles = {
        "LEFT": [],
        "CENTRE": [],
        "RIGHT": []
    }

    for obstacle in potential_obstacles:

        directions = _get_overlapping_directions(
            obstacle.get("bbox"),
            frame_width
        )

        if not directions:
            fallback = obstacle.get("direction")
            if fallback in directional_obstacles:
                directions = [fallback]

        for direction in directions:
            directional_obstacles[direction].append(obstacle)

    return directional_obstacles


# --------------------------------------------------
# 9. DECIDE SUGGESTED MOVEMENT DIRECTION
# --------------------------------------------------

def _resolve_obstacle_level(obstacle):

    raw_level = obstacle.get("distance_level")
    valid_levels = ("CLOSE", "MEDIUM", "FAR", "UNKNOWN")
    level = raw_level if raw_level in valid_levels else "UNKNOWN"

    raw_score = obstacle.get("priority_score")
    score_level = "UNKNOWN"

    if (
        isinstance(raw_score, (int, float, np.integer, np.floating))
        and not isinstance(raw_score, bool)
    ):
        try:
            score = float(raw_score)
            is_finite = bool(np.isfinite(score))
        except (TypeError, ValueError, OverflowError):
            is_finite = False

        if is_finite:
            if score >= 3:
                score_level = "CLOSE"
            elif score >= 2:
                score_level = "MEDIUM"
            elif score == 1:
                score_level = "FAR"

    # Conservative resolution: CLOSE > MEDIUM > UNKNOWN > FAR.
    # Missing, invalid, or inconsistent values are never downgraded to FAR.
    if level == "CLOSE" or score_level == "CLOSE":
        return "CLOSE"
    if level == "MEDIUM" or score_level == "MEDIUM":
        return "MEDIUM"
    if level == "FAR" and score_level == "FAR":
        return "FAR"
    return "UNKNOWN"


def _summarize_direction(obstacles):

    levels = {
        _resolve_obstacle_level(obstacle)
        for obstacle in obstacles
    }

    if "CLOSE" in levels:
        status = "CLOSE"
    elif "MEDIUM" in levels:
        status = "MEDIUM"
    elif "UNKNOWN" in levels:
        status = "UNKNOWN"
    elif "FAR" in levels:
        status = "FAR"
    else:
        status = "NONE"

    finite_depths = []
    for obstacle in obstacles:
        depth = _safe_finite_float(obstacle.get("relative_depth"))
        if depth is not None:
            finite_depths.append(depth)

    max_depth = max(finite_depths) if finite_depths else float("-inf")

    return {
        "status": status,
        "max_depth": max_depth
    }


def _select_side_candidate(left_info, right_info):

    passable_states = ("NONE", "FAR")
    left_ok = left_info["status"] in passable_states
    right_ok = right_info["status"] in passable_states

    if not left_ok and not right_ok:
        return "NONE_AVAILABLE"

    if left_ok and not right_ok:
        return "LEFT"

    if right_ok and not left_ok:
        return "RIGHT"

    # Both sides have no CLOSE, MEDIUM, or UNKNOWN obstacle:
    # prefer NONE over FAR, or farther FAR obstacle without fixed side bias.
    if left_info["status"] == "NONE" and right_info["status"] == "FAR":
        return "LEFT"

    if right_info["status"] == "NONE" and left_info["status"] == "FAR":
        return "RIGHT"

    if left_info["status"] == "FAR" and right_info["status"] == "FAR":
        if left_info["max_depth"] < right_info["max_depth"]:
            return "LEFT"
        if right_info["max_depth"] < left_info["max_depth"]:
            return "RIGHT"

    return "EITHER"


def decide_movement_direction(directional_obstacles):

    left_info = _summarize_direction(directional_obstacles.get("LEFT", []))
    centre_info = _summarize_direction(directional_obstacles.get("CENTRE", []))
    right_info = _summarize_direction(directional_obstacles.get("RIGHT", []))

    left_status = left_info["status"]
    centre_status = centre_info["status"]
    right_status = right_info["status"]

    all_statuses = (left_status, centre_status, right_status)
    left_blocked = left_status in ("CLOSE", "MEDIUM")
    right_blocked = right_status in ("CLOSE", "MEDIUM")

    # 1. No CLOSE, MEDIUM, or UNKNOWN obstacles detected in view.
    if all(status in ("NONE", "FAR") for status in all_statuses):
        if "FAR" in all_statuses:
            return "ONLY FAR OBSTACLES DETECTED - NO CLOSE OR MEDIUM OBSTACLES IN VIEW, VERIFY PATH BEFORE MOVEMENT"
        return "NO OBSTACLE DETECTED IN VIEW - VERIFY PATH BEFORE MOVEMENT"

    # 2. CENTRE has UNKNOWN depth: never recommend proceeding through CENTRE.
    if centre_status == "UNKNOWN":
        if left_blocked and right_blocked:
            if left_status == "CLOSE" or right_status == "CLOSE":
                return "STRONG WARNING: STOP - CLOSE SIDE OBSTACLES AND CENTRE DEPTH UNKNOWN, VERIFY PATH BEFORE MOVEMENT"
            return "WARNING: STOP - MEDIUM SIDE OBSTACLES AND CENTRE DEPTH UNKNOWN, VERIFY PATH BEFORE MOVEMENT"

        if left_blocked:
            if left_status == "CLOSE":
                return "STRONG WARNING: CLOSE OBSTACLE ON LEFT AND CENTRE DEPTH UNKNOWN - VERIFY PATH BEFORE MOVEMENT"
            return "CAUTION: MEDIUM OBSTACLE ON LEFT AND CENTRE DEPTH UNKNOWN - VERIFY PATH BEFORE MOVEMENT"

        if right_blocked:
            if right_status == "CLOSE":
                return "STRONG WARNING: CLOSE OBSTACLE ON RIGHT AND CENTRE DEPTH UNKNOWN - VERIFY PATH BEFORE MOVEMENT"
            return "CAUTION: MEDIUM OBSTACLE ON RIGHT AND CENTRE DEPTH UNKNOWN - VERIFY PATH BEFORE MOVEMENT"

        return "CAUTION: CENTRE DEPTH UNKNOWN - VERIFY PATH BEFORE MOVEMENT"

    # 3. CENTRE has a CLOSE or MEDIUM obstacle.
    if centre_status in ("CLOSE", "MEDIUM"):
        side_choice = _select_side_candidate(left_info, right_info)
        has_close = "CLOSE" in all_statuses

        if side_choice == "NONE_AVAILABLE":
            if has_close:
                return "STRONG WARNING: STOP - CLOSE CENTRE OBSTACLE AND SIDE OBSTACLES OR UNKNOWN DEPTH, VERIFY PATH BEFORE MOVEMENT"
            return "WARNING: STOP - MEDIUM CENTRE OBSTRUCTION AND SIDE OBSTACLES OR UNKNOWN DEPTH, VERIFY PATH BEFORE MOVEMENT"

        prefix = (
            "STRONG WARNING: CLOSE CENTRE OBSTACLE"
            if centre_status == "CLOSE"
            else "CAUTION: MEDIUM CENTRE OBSTACLE"
        )

        if side_choice == "LEFT":
            return f"{prefix} - NO CLOSE OR MEDIUM OBSTACLE DETECTED ON LEFT, VERIFY LEFT BEFORE MOVEMENT"


        if side_choice == "RIGHT":
            return f"{prefix} - NO CLOSE OR MEDIUM OBSTACLE DETECTED ON RIGHT, VERIFY RIGHT BEFORE MOVEMENT"
        
        return f"{prefix} - CHECK LEFT OR RIGHT AND VERIFY PATH BEFORE MOVEMENT"

    # 4. CENTRE has NONE or FAR only, while side(s) have CLOSE, MEDIUM, or UNKNOWN.
    centre_note = (
        "NO OBSTACLE DETECTED IN CENTRE"
        if centre_status == "NONE"
        else "ONLY FAR OBSTACLES DETECTED IN CENTRE"
    )

    if not left_blocked and not right_blocked:
        return f"CAUTION: SIDE DEPTH UNKNOWN - {centre_note}, VERIFY PATH BEFORE MOVEMENT"

    if left_blocked and right_blocked:
        if left_status == "CLOSE" or right_status == "CLOSE":
            return f"STRONG WARNING: CLOSE OBSTACLES ON LEFT & RIGHT - {centre_note}, VERIFY PATH BEFORE MOVEMENT"
        return f"CAUTION: MEDIUM OBSTACLES ON LEFT & RIGHT - {centre_note}, VERIFY PATH BEFORE MOVEMENT"

    if left_blocked:
        if left_status == "CLOSE":
            return "STRONG WARNING: CLOSE OBSTACLE ON LEFT - VERIFY PATH BEFORE MOVEMENT"
        return "CAUTION: MEDIUM OBSTACLE ON LEFT - VERIFY PATH BEFORE MOVEMENT"

    if right_status == "CLOSE":
        return "STRONG WARNING: CLOSE OBSTACLE ON RIGHT - VERIFY PATH BEFORE MOVEMENT"
    return "CAUTION: MEDIUM OBSTACLE ON RIGHT - VERIFY PATH BEFORE MOVEMENT"


def stabilize_movement_decision(
    current_decision,
    previous_decision,
    consecutive_count
):

    # Escalate urgent warnings (STOP / CLOSE / side-blocked warnings) immediately.
    if (
        current_decision.startswith("STRONG WARNING")
        or current_decision.startswith("WARNING:")
    ):
        return current_decision, current_decision, 2

    # Require consecutive confirmation for non-urgent transitions.
    if current_decision == previous_decision:
        consecutive_count += 1
    else:
        consecutive_count = 1

    if consecutive_count >= 2:
        return current_decision, current_decision, consecutive_count

    return "CHECKING... - VERIFY PATH BEFORE MOVEMENT", current_decision, consecutive_count


# --------------------------------------------------
# 10. START WEBCAM
# --------------------------------------------------

def build_detection_payload(
    frame,
    prioritized_obstacles,
    directional_obstacles,
    movement_warning
):
    """
    Convert AI pipeline results into a JSON-safe payload.
    """

    height, width = frame.shape[:2]

    detections = []

    for obstacle in prioritized_obstacles:

        depth = _safe_finite_float(
            obstacle.get("relative_depth")
        )

        bbox = obstacle.get("bbox")

        safe_bbox = (
            [int(value) for value in bbox]
            if isinstance(bbox, (tuple, list)) and len(bbox) == 4
            else None
        )

        confidence = _safe_finite_float(
            obstacle.get("confidence")
        )

        detections.append({
            "object": str(
                obstacle.get("object", obstacle.get("name", "unknown"))
            ),
            "direction": str(obstacle.get("direction", "UNKNOWN")),
            "confidence": confidence,
            "bbox": safe_bbox,
            "relative_depth": depth,
            "distance_level": str(
                obstacle.get("distance_level", "UNKNOWN")
            ),
            "priority_score": int(
                obstacle.get("priority_score", 0)
            ),
            "priority_rank": obstacle.get("priority_rank"),
            "priority": obstacle.get("priority"),
            "is_primary": bool(
                obstacle.get("is_primary", False)
            ),
            "alert": str(obstacle.get("alert", ""))
        })

    directional_summary = {}

    for direction in ("LEFT", "CENTRE", "RIGHT"):

        summary = _summarize_direction(
            directional_obstacles.get(direction, [])
        )

        max_depth = _safe_finite_float(
            summary.get("max_depth")
        )

        directional_summary[direction] = {
            "status": summary["status"],
            "max_relative_depth": max_depth
        }

    payload = {
        "schema_version": "1.0",
        "timestamp": time.time(),
        "frame": {
            "width": int(width),
            "height": int(height)
        },
        "detections": detections,
        "directional_summary": directional_summary,
        "movement_warning": str(movement_warning)
    }

    return payload




def run_webcam():

    load_models()
    
    print("\nConnecting webcam...")

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError("Could not access webcam.")

    print("Webcam connected!")
    print("Press Q to exit.")


    # --------------------------------------------------
    # 11. MAIN PROCESSING LOOP
    # --------------------------------------------------

    frame_count = 0
    combined_view = None

    try:
        previous_decision = None
        consecutive_count = 0

        while True:

            success, frame = camera.read()

            if not success:
                print("Could not capture frame.")
                break

            frame_count += 1

            if (frame_count - 1) % PROCESS_EVERY_N_FRAMES == 0:

                start_time = time.time()

                # Run YOLO on the captured frame.
                results = yolo_model.predict(
                    frame,
                    imgsz=416,
                    conf=0.25,
                    device="cpu",
                    verbose=False
                )

                # Generate depth map from the same frame.
                depth_map = estimate_depth(frame)

                # Associate each detected object with its depth.
                annotated_frame, detected_objects = associate_objects_with_depth(
                    frame,
                    depth_map,
                    results
                )

                
                potential_obstacles = filter_navigation_obstacles(
                    detected_objects
                )

                # Convert existing detection format into the format
                # expected by the prioritization module.
                prioritization_input = []

                for obstacle in potential_obstacles:

                    prioritization_input.append({
                        **obstacle,
                        "name": obstacle["object"]
                    })

                # Prioritize navigation obstacles.
                prioritized_obstacles = prioritize_obstacles(
                    prioritization_input
                )

                # Group prioritized obstacles by direction.
                directional_obstacles = group_obstacles_by_direction(
                    prioritized_obstacles,
                    frame_width=frame.shape[1]
                )

                print("\nAll detected objects:")
                print(detected_objects)

                print("\nPotential navigation obstacles:")
                print(potential_obstacles)

                print("\nPrioritized Obstacles:")

                for obstacle in prioritized_obstacles:

                    print(
                        f"Rank: {obstacle['priority_rank']} | "
                        f"Object: {obstacle['name']} | "
                        f"Direction: {obstacle['direction']} | "
                        f"Level: {obstacle['distance_level']} | "
                        f"Priority Score: {obstacle['priority_score']} | "
                        f"Primary: {obstacle['is_primary']}"
                    )

                    print("Alert:", obstacle["alert"])

                print("\nObstacles grouped by direction:")

                for direction, obstacles in directional_obstacles.items():
                    print(f"{direction}: {obstacles}")

                current_decision = decide_movement_direction(
                directional_obstacles
                )

                movement_decision, previous_decision, consecutive_count = (
                    stabilize_movement_decision(
                        current_decision,
                        previous_decision,
                        consecutive_count
                    )
                )

                                # Build JSON payload for backend integration.
                detection_payload = build_detection_payload(
                    frame,
                    prioritized_obstacles,
                    directional_obstacles,
                    movement_decision
                )

                # Validate strict JSON serialization.
                payload_json = json.dumps(
                    detection_payload,
                    indent=2,
                    allow_nan=False
                )

                print("\nJSON PAYLOAD GENERATED SUCCESSFULLY")

                print("\nSuggested Movement:")
                print(movement_decision)

                # Prepare depth visualization.
                depth_normalized = cv2.normalize(
                    depth_map,
                    None,
                    0,
                    255,
                    cv2.NORM_MINMAX
                )

                depth_normalized = depth_normalized.astype(np.uint8)

                depth_colored = cv2.applyColorMap(
                    depth_normalized,
                    cv2.COLORMAP_INFERNO
                )

                inference_time = time.time() - start_time

                # Display both panels.
                combined_view = np.hstack(
                    (annotated_frame, depth_colored)
                )

                cv2.putText(
                    combined_view,
                    f"Processing time: {inference_time:.2f}s",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                print(
                    f"\nTotal processing time: {inference_time:.2f}s"
                )
                print("-" * 65)

            if combined_view is not None:

                cv2.imshow(
                    "SixthSense - Object Depth Association",
                    combined_view
                )

            else:

                cv2.imshow("SixthSense - Starting...", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("\nObject-depth association test completed!")
