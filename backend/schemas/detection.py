from typing import Literal

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class FrameData(StrictModel):
    width: int
    height: int


class Detection(StrictModel):
    object: str
    direction: Literal["LEFT", "CENTRE", "RIGHT", "UNKNOWN"]
    confidence: float | None
    bbox: tuple[int, int, int, int] | None
    relative_depth: float | None
    distance_level: Literal["CLOSE", "MEDIUM", "FAR", "UNKNOWN"]
    priority_score: int
    priority_rank: int | None
    priority: int | None
    is_primary: bool
    alert: str


class DirectionSummary(StrictModel):
    status: Literal["NONE", "CLOSE", "MEDIUM", "FAR", "UNKNOWN"]
    max_relative_depth: float | None


class DirectionalSummary(StrictModel):
    LEFT: DirectionSummary
    CENTRE: DirectionSummary
    RIGHT: DirectionSummary


class DetectionPayload(StrictModel):
    schema_version: Literal["1.0"]
    timestamp: float
    frame: FrameData
    detections: list[Detection]
    directional_summary: DirectionalSummary
    movement_warning: str
