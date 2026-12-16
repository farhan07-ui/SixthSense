"""Translate Aditi's live vision result into Farhan's versioned API schema."""

import math
from datetime import datetime


def _finite_float(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def _direction(value):
    normalized = str(value or "UNKNOWN").strip().upper()
    if normalized == "CENTER":
        normalized = "CENTRE"
    return normalized if normalized in {"LEFT", "CENTRE", "RIGHT"} else "UNKNOWN"


def _summary(obstacles):
    levels = {
        str(item.get("distance_level", "UNKNOWN")).upper()
        for item in obstacles
    }
    if "CLOSE" in levels:
        status = "CLOSE"
    elif "MEDIUM" in levels:
        status = "MEDIUM"
    elif "UNKNOWN" in levels or not levels.issubset({"FAR"}):
        status = "UNKNOWN"
    elif "FAR" in levels:
        status = "FAR"
    else:
        status = "NONE"

    depths = [
        depth for depth in
        (_finite_float(item.get("relative_depth")) for item in obstacles)
        if depth is not None
    ]
    return {
        "status": status,
        "max_relative_depth": max(depths) if depths else None,
    }


def adapt_camera_result(result, frame_width, frame_height, timestamp):
    """Return a schema-validated 1.0 payload from camera_service output."""
    detections = []
    for item in result.get("objects", []):
        bbox = item.get("bbox")
        if isinstance(bbox, (tuple, list)) and len(bbox) == 4:
            try:
                bbox = [int(round(float(value))) for value in bbox]
            except (TypeError, ValueError, OverflowError):
                bbox = None
        else:
            bbox = None

        distance = str(item.get("distance_level", "UNKNOWN")).upper()
        if distance not in {"CLOSE", "MEDIUM", "FAR", "UNKNOWN"}:
            distance = "UNKNOWN"

        rank = item.get("priority_rank")
        priority = item.get("priority")
        detections.append({
            "object": str(item.get("object") or item.get("name") or "unknown"),
            "direction": _direction(item.get("direction")),
            "confidence": _finite_float(item.get("confidence")),
            "bbox": bbox,
            "relative_depth": _finite_float(item.get("relative_depth")),
            "distance_level": distance,
            "priority_score": int(item.get("priority_score") or 0),
            "priority_rank": int(rank) if rank is not None else None,
            "priority": int(priority) if priority is not None else None,
            "is_primary": bool(item.get("is_primary", False)),
            "alert": str(item.get("alert") or ""),
        })

    directional = result.get("directional_obstacles") or {}
    payload = {
        "schema_version": "1.0",
        "timestamp": float(timestamp),
        "frame": {
            "width": int(frame_width),
            "height": int(frame_height),
        },
        "detections": detections,
        "directional_summary": {
            "LEFT": _summary(directional.get("LEFT", [])),
            "CENTRE": _summary(directional.get("CENTRE", [])),
            "RIGHT": _summary(directional.get("RIGHT", [])),
        },
        "movement_warning": str(result.get("movement_warning") or ""),
    }

    try:
        from backend.schemas.detection import DetectionPayload
    except ModuleNotFoundError:
        from schemas.detection import DetectionPayload

    return DetectionPayload.model_validate(payload).model_dump(mode="json")
