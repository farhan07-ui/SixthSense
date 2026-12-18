import time
from fastapi.responses import StreamingResponse
import asyncio
import cv2
import numpy as np
from datetime import datetime, timezone, timedelta
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# Farhan's validated detection-ingest API and independent dashboard WebSocket.
# Support both "uvicorn backend.main:app" from the repo root and
# "uvicorn main:app" from inside the backend directory.
try:
    from backend.vision import initialize_models
    from backend.camera_service import camera_service
    from backend.schemas.detection import DetectionPayload
    from backend.routes.websocket import router as detections_websocket_router
    from backend.routes.websocket import manager as detections_connection_manager
except ModuleNotFoundError:
    from vision import initialize_models
    from camera_service import camera_service
    from schemas.detection import DetectionPayload
    from routes.websocket import router as detections_websocket_router
    from routes.websocket import manager as detections_connection_manager

app = FastAPI(title="SixthSense Backend")
app.include_router(detections_websocket_router)

# Most recently received externally-published, schema-validated detection.
latest_detection_payload: DetectionPayload | None = None

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://192.168.0.5:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

IST = timezone(timedelta(hours=5, minutes=30))
monitor_connections = set()
background_detection = False


def make_json_safe(data):
    if isinstance(data, np.ndarray):
        return data.tolist()
    if isinstance(data, np.generic):
        return data.item()
    if isinstance(data, dict):
        return {key: make_json_safe(value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [make_json_safe(value) for value in data]
    return data


class BackgroundSettings(BaseModel):
    enabled: bool


@app.on_event("startup")
def startup():
    print("Loading SixthSense models...")
    initialize_models()
    print("SixthSense backend is ready!")


@app.get("/")
def home():
    return {"message": "SixthSense Backend is running", "status": "online"}


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "SixthSense Backend"}


@app.post("/detections")
async def receive_detections(payload: DetectionPayload):
    global latest_detection_payload
    latest_detection_payload = payload
    await detections_connection_manager.broadcast(payload.model_dump(mode="json"))
    return {
        "message": "Detection data received successfully",
        "schema_version": payload.schema_version,
        "detections_received": len(payload.detections),
    }


@app.get("/detections/latest")
def get_latest_detections():
    camera_result = camera_service.get_latest_result()
    camera_payload = camera_result.get("detection_payload") if camera_result else None

    if latest_detection_payload is None and camera_payload is None:
        raise HTTPException(status_code=404, detail="No detection data received yet")
    if latest_detection_payload is None:
        return camera_payload
    if camera_payload is None:
        return latest_detection_payload

    # Return whichever source published the more recent observation.
    return (
        camera_payload
        if camera_payload["timestamp"] >= latest_detection_payload.timestamp
        else latest_detection_payload
    )


@app.post("/api/mobile-camera/start")
def start_mobile_camera():
    result = camera_service.start_mobile()
    return result


@app.post("/api/mobile-camera/frame")
async def receive_mobile_frame(request: Request):
    image_bytes = await request.body()

    if not image_bytes:
        raise HTTPException(status_code=400, detail="No camera frame received.")

    if len(image_bytes) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Camera frame is too large.")

    frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid camera image.")

    try:
        camera_service.submit_mobile_frame(frame)
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    return {"success": True, "message": "Mobile camera frame received."}


@app.post("/api/mobile-camera/stop")
async def stop_mobile_camera():
    return await asyncio.to_thread(camera_service.stop)


@app.get("/api/camera/stream")
def camera_stream():
    def generate():
        while True:
            camera_status = camera_service.get_status()["status"]
            if camera_status not in ("STARTING", "RUNNING"):
                break
            frame = camera_service.get_latest_frame()
            if frame is None:
                time.sleep(0.05)
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.03)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/detection/start")
def start_detection():
    result = camera_service.start()
    return {**result, "background_detection": background_detection}


@app.post("/api/detection/stop")
async def stop_detection():
    return await asyncio.to_thread(camera_service.stop)


@app.get("/api/detection/status")
def detection_status():
    return {
        **camera_service.get_status(),
        "background_detection": background_detection,
        "monitor_connections": len(monitor_connections),
    }


@app.get("/api/detection/latest")
def latest_detection():
    result = camera_service.get_latest_result()
    if result is None:
        return {
            "status": camera_service.get_status()["status"],
            "message": "No detection data available yet.",
        }
    return make_json_safe(result)


@app.post("/api/detection/background")
async def set_background_detection(settings: BackgroundSettings):
    global background_detection

    background_detection = settings.enabled

    if (
        not background_detection
        and len(monitor_connections) == 0
        and camera_service.get_status().get("camera_source") == "webcam"
    ):
        result = await asyncio.to_thread(camera_service.stop)
        return {"background_detection": False, "camera": result}

    return {
        "background_detection": background_detection,
        "camera": camera_service.get_status(),
    }


@app.websocket("/ws/monitor")
async def monitor_websocket(websocket: WebSocket):
    await websocket.accept()
    monitor_connections.add(websocket)
    last_timestamp = None
    last_status = None
    try:
        while True:
            status = camera_service.get_status()
            if status["status"] != last_status:
                await websocket.send_json(
                    {
                        "type": "status",
                        **status,
                        "background_detection": background_detection,
                    }
                )
                last_status = status["status"]
            result = camera_service.get_latest_result()
            if result is not None and result["timestamp"] != last_timestamp:
                await websocket.send_json(
                    {"type": "detection", **make_json_safe(result)}
                )
                last_timestamp = result["timestamp"]
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
    except Exception as error:
        print(f"Monitoring WebSocket error: {error}")
    finally:
        monitor_connections.discard(websocket)

        # A dashboard disconnect must not stop a mobile phone camera that is
        # still uploading frames. Only auto-stop the laptop webcam here.
        if (
            not background_detection
            and len(monitor_connections) == 0
            and camera_service.get_status().get("camera_source") == "webcam"
        ):
            await asyncio.to_thread(camera_service.stop)
