import pytest
from pydantic import ValidationError

from backend.schemas.detection import DetectionPayload


def valid_payload():
    return {
        "schema_version": "1.0",
        "timestamp": 1730000000.0,
        "frame": {"width": 640, "height": 480},
        "detections": [{
            "object": "person",
            "direction": "CENTRE",
            "confidence": 0.98,
            "bbox": [10, 20, 100, 200],
            "relative_depth": 0.4,
            "distance_level": "CLOSE",
            "priority_score": 3,
            "priority_rank": 1,
            "priority": 1,
            "is_primary": True,
            "alert": "Person close ahead"
        }],
        "directional_summary": {
            "LEFT": {"status": "NONE", "max_relative_depth": None},
            "CENTRE": {"status": "CLOSE", "max_relative_depth": 0.4},
            "RIGHT": {"status": "NONE", "max_relative_depth": None}
        },
        "movement_warning": "STOP"
    }


def test_valid_detection_payload_parses():
    payload = DetectionPayload.model_validate(valid_payload())
    assert payload.detections[0].object == "person"
    assert payload.directional_summary.CENTRE.status == "CLOSE"


def test_unknown_fields_are_rejected():
    payload = valid_payload()
    payload["unexpected"] = True
    with pytest.raises(ValidationError):
        DetectionPayload.model_validate(payload)


def test_invalid_direction_is_rejected():
    payload = valid_payload()
    payload["detections"][0]["direction"] = "UP"
    with pytest.raises(ValidationError):
        DetectionPayload.model_validate(payload)
