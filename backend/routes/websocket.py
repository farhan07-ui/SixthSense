import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()


class ConnectionManager:
    def __init__(self):
        self.active_connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)

    async def broadcast(self, data: dict):
        disconnected = []
        for connection in tuple(self.active_connections):
            try:
                await connection.send_json(data)
            except Exception:
                disconnected.append(connection)
        for connection in disconnected:
            self.disconnect(connection)


manager = ConnectionManager()


@router.websocket("/ws/detections")
async def detection_websocket(websocket: WebSocket):
    """Stream validated detections produced by the live camera pipeline."""
    await manager.connect(websocket)
    last_timestamp = None

    try:
        # Import inside the handler to avoid a module import cycle.
        try:
            from backend.camera_service import camera_service
        except ModuleNotFoundError:
            from camera_service import camera_service

        while True:
            latest = camera_service.get_latest_result()
            payload = latest.get("detection_payload") if latest else None
            if payload and payload.get("timestamp") != last_timestamp:
                await websocket.send_json(payload)
                last_timestamp = payload.get("timestamp")
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
    finally:
        manager.disconnect(websocket)
