import pytest

from backend.adapters.detection_adapter import adapt_camera_result
from backend.schemas.detection import DetectionPayload


def camera_result():
    obstacle = {
        "name": "person",
        "confidence": 0.93,
        "direction": "CENTRE",
        "relative_depth": 2.9,
        "distance_level": "CLOSE",
        "priority_score": 3,
        "priority_rank": 1,
        "priority": 1,
        "is_primary": True,
        "bbox": [10, 20, 110, 220],
        "alert": "WARNING: Close obstacle detected",
    }
    return {
        "objects": [obstacle],
        "directional_obstacles": {
            "LEFT": [],
            "CENTRE": [obstacle],
            "RIGHT": [],
        },
        "movement_warning": "STOP",
    }


def test_camera_result_maps_to_versioned_schema():
    payload = adapt_camera_result(camera_result(), 640, 480, 1730000000.0)
    parsed = DetectionPayload.model_validate(payload)

    assert parsed.schema_version == "1.0"
    assert parsed.frame.width == 640
    assert parsed.frame.height == 480
    assert parsed.detections[0].object == "person"
    assert parsed.detections[0].direction == "CENTRE"
    assert parsed.directional_summary.CENTRE.status == "CLOSE"
    assert parsed.movement_warning == "STOP"


def test_unknown_depth_and_center_alias_are_safe():
    result = {
        "objects": [{
            "name": "chair",
            "confidence": 0.8,
            "direction": "CENTER",
            "relative_depth": None,
            "distance_level": "UNKNOWN",
            "priority_score": 0,
            "priority_rank": None,
            "priority": None,
            "is_primary": False,
            "bbox": [1, 2, 3, 4],
            "alert": "Depth unavailable",
        }],
        "directional_obstacles": {"LEFT": [], "CENTRE": [], "RIGHT": []},
        "movement_warning": "VERIFY PATH",
    }

    payload = adapt_camera_result(result, 320, 240, 1730000001.0)
    parsed = DetectionPayload.model_validate(payload)

    assert parsed.detections[0].direction == "CENTRE"
    assert parsed.detections[0].relative_depth is None
    assert parsed.detections[0].distance_level == "UNKNOWN"
