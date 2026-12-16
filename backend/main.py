import time
from fastapi.responses import StreamingResponse
import asyncio
import cv2
import numpy as np
from datetime import datetime, timezone, timedelta
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from vision import initialize_models
from camera_service import camera_service
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="SixthSense Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

IST = timezone(timedelta(hours=5, minutes=30))

# Dashboard monitoring connections
monitor_connections = set()

# Background detection preference
background_detection = False


# Convert NumPy values into JSON-compatible Python values
def make_json_safe(data):

    if isinstance(data, np.ndarray):
        return data.tolist()

    if isinstance(data, np.generic):
        return data.item()

    if isinstance(data, dict):
        return {
            key: make_json_safe(value)
            for key, value in data.items()
        }

    if isinstance(data, (list, tuple)):
        return [make_json_safe(value) for value in data]

    return data


class BackgroundSettings(BaseModel):
    enabled: bool


# Load AI models when backend starts
@app.on_event("startup")
def startup():

    print("Loading SixthSense models...")

    initialize_models()

    print("SixthSense backend is ready!")


@app.get("/")
def home():

    return {
        "message": "SixthSense Backend is running",
        "status": "online"
    }

@app.get("/api/camera/stream")
def camera_stream():

    def generate():
        while True:

            camera_status = camera_service.get_status()["status"]

            # Keep waiting while camera is starting or running.
            if camera_status not in ("STARTING", "RUNNING"):
                break

            frame = camera_service.get_latest_frame()

            # Wait until the first camera frame becomes available.
            if frame is None:
                time.sleep(0.05)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame
                + b"\r\n"
            )

            time.sleep(0.03)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


# Start detection
@app.post("/api/detection/start")
def start_detection():

    result = camera_service.start()

    return {
        **result,
        "background_detection": background_detection
    }


# Stop detection
@app.post("/api/detection/stop")
async def stop_detection():

    result = await asyncio.to_thread(
        camera_service.stop
    )

    return result


# Get detection status
@app.get("/api/detection/status")
def detection_status():

    return {
        **camera_service.get_status(),
        "background_detection": background_detection,
        "monitor_connections": len(monitor_connections)
    }


# Get latest detection result
@app.get("/api/detection/latest")
def latest_detection():

    result = camera_service.get_latest_result()

    if result is None:
        return {
            "status": camera_service.get_status()["status"],
            "message": "No detection data available yet."
        }

    return make_json_safe(result)


# Enable or disable background detection
@app.post("/api/detection/background")
async def set_background_detection(settings: BackgroundSettings):

    global background_detection

    background_detection = settings.enabled

    # If background mode is disabled and no dashboard
    # is connected, stop detection.
    if not background_detection and len(monitor_connections) == 0:

        result = await asyncio.to_thread(
            camera_service.stop
        )

        return {
            "background_detection": False,
            "camera": result
        }

    return {
        "background_detection": background_detection,
        "camera": camera_service.get_status()
    }


# Dashboard monitoring WebSocket
@app.websocket("/ws/monitor")
async def monitor_websocket(websocket: WebSocket):

    await websocket.accept()

    monitor_connections.add(websocket)

    print(
        f"Dashboard connected. "
        f"Connections: {len(monitor_connections)}"
    )

    last_timestamp = None
    last_status = None

    try:

        while True:

            status = camera_service.get_status()

            # Send status updates
            if status["status"] != last_status:

                await websocket.send_json({
                    "type": "status",
                    **status,
                    "background_detection": background_detection
                })

                last_status = status["status"]

            # Send new detection results
            result = camera_service.get_latest_result()

            if (
                result is not None
                and result["timestamp"] != last_timestamp
            ):

                await websocket.send_json({
                    "type": "detection",
                    **make_json_safe(result)
                })

                last_timestamp = result["timestamp"]

            await asyncio.sleep(0.1)

    except WebSocketDisconnect:

        print("Dashboard disconnected.")

    except Exception as error:

        print(f"Monitoring WebSocket error: {error}")

    finally:

        monitor_connections.discard(websocket)

        print(
            f"Remaining dashboards: "
            f"{len(monitor_connections)}"
        )

        # Stop detection only when background mode is disabled
        # and all dashboards have disconnected.
        if (
            not background_detection
            and len(monitor_connections) == 0
        ):

            await asyncio.to_thread(
                camera_service.stop
            )

            print("Detection stopped after dashboard disconnect.")
