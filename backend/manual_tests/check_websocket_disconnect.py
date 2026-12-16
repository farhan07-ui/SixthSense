
import asyncio
import httpx
import websockets
import json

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

    print("STARTING WEBSOCKET DISCONNECT TEST\n")

    # Connect Client 1
    client1 = await websockets.connect(WS_URL)
    print("CLIENT 1 CONNECTED")

    # Connect Client 2
    client2 = await websockets.connect(WS_URL)
    print("CLIENT 2 CONNECTED")

    # Disconnect Client 1
    await client1.close()
    print("\nCLIENT 1 DISCONNECTED")

    # Give server time to process disconnect
    await asyncio.sleep(0.5)

    print("CLIENT 1 CLOSED:", client1.state.name)
    print("CLIENT 2 STATE:", client2.state.name)

    # Send detection data
    async with httpx.AsyncClient() as client:

        response = await client.post(
            POST_URL,
            json=payload
        )

        print("\nPOST STATUS:", response.status_code)
        print("POST RESPONSE:", response.json())

    # Client 2 should still receive the broadcast
    try:
        message = await asyncio.wait_for(
            client2.recv(),
            timeout=3
        )

        received_data = json.loads(message)

        print("\nCLIENT 2 RECEIVED MESSAGE:")
        print(json.dumps(received_data, indent=2))

        print("\nCLIENT 2 BROADCAST: PASS")

    except asyncio.TimeoutError:
        print("\nCLIENT 2 BROADCAST: FAIL")

    await client2.close()

    print("\nCLIENT 2 DISCONNECTED")

    print("\nWEBSOCKET DISCONNECT TEST COMPLETED")


asyncio.run(main())
