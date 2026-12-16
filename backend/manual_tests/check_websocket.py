
import asyncio
import json

import httpx
import websockets


payload = {
    "schema_version": "1.0",
    "timestamp": 1797063141.7485228,
    "frame": {
        "width": 1280,
        "height": 720
    },
    "detections": [
        {
            "object": "person",
            "direction": "LEFT",
            "confidence": 0.5653,
            "bbox": [0, 4, 388, 636],
            "relative_depth": 1.363,
            "distance_level": "FAR",
            "priority_score": 1,
            "priority_rank": 1,
            "priority": 1,
            "is_primary": True,
            "alert": "FAR obstacle detected on LEFT"
        }
    ],
    "directional_summary": {
        "LEFT": {
            "status": "FAR",
            "max_relative_depth": 1.363
        },
        "CENTRE": {
            "status": "NONE",
            "max_relative_depth": None
        },
        "RIGHT": {
            "status": "NONE",
            "max_relative_depth": None
        }
    },
    "movement_warning": "VERIFY PATH BEFORE MOVEMENT"
}


async def main():
    async with websockets.connect(
        "ws://127.0.0.1:8000/ws/detections"
    ) as websocket:

        print("WEBSOCKET CONNECTED")

        async with httpx.AsyncClient() as client:
            response = await client.post(
                "http://127.0.0.1:8000/detections",
                json=payload
            )

            print("POST STATUS:", response.status_code)
            print("POST RESPONSE:", response.json())

        received = await asyncio.wait_for(
            websocket.recv(),
            timeout=5
        )

        print("\nWEBSOCKET MESSAGE RECEIVED:")
        print(json.dumps(json.loads(received), indent=2))


asyncio.run(main())
