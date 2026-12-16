
import asyncio
import json
import httpx
import websockets

WS_URL = "ws://127.0.0.1:8000/ws/detections"
POST_URL = "http://127.0.0.1:8000/detections"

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

    async with websockets.connect(WS_URL) as client1:
        print("CLIENT 1 CONNECTED")

        async with websockets.connect(WS_URL) as client2:
            print("CLIENT 2 CONNECTED")

            async with httpx.AsyncClient() as client:

                response = await client.post(
                    POST_URL,
                    json=payload
                )

                print("\nPOST STATUS:", response.status_code)
                print("POST RESPONSE:", response.json())

            message1, message2 = await asyncio.gather(
                client1.recv(),
                client2.recv()
            )

            print("\nCLIENT 1 RECEIVED:")
            print(json.dumps(json.loads(message1), indent=2))

            print("\nCLIENT 2 RECEIVED:")
            print(json.dumps(json.loads(message2), indent=2))

            print("\nMULTIPLE CLIENT TEST COMPLETED")


asyncio.run(main())
