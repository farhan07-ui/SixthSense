
import asyncio
import json
import time

import httpx
import websockets


BASE_URL = "http://127.0.0.1:8000"
POST_URL = f"{BASE_URL}/detections"
GET_URL = f"{BASE_URL}/detections/latest"
WS_URL = "ws://127.0.0.1:8000/ws/detections"


def create_detection_payload():

    return {
        "schema_version": "1.0",
        "timestamp": time.time(),

        "frame": {
            "width": 1280,
            "height": 720
        },

        "detections": [
            {
                "object": "person",
                "direction": "LEFT",
                "confidence": 0.85,
                "bbox": [100, 50, 400, 650],
                "relative_depth": 1.25,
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
                "max_relative_depth": 1.25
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

    print("=" * 50)
    print("SIXTHSENSE END-TO-END INTEGRATION TEST")
    print("=" * 50)

    payload = create_detection_payload()

    # STEP 1: Connect WebSocket

    print("\nSTEP 1: CONNECTING WEBSOCKET")

    async with websockets.connect(WS_URL) as websocket:

        print("WEBSOCKET CONNECTED: PASS")

        async with httpx.AsyncClient() as client:

            # STEP 2: Send detection payload

            print("\nSTEP 2: SENDING DETECTION TO BACKEND")

            post_response = await client.post(
                POST_URL,
                json=payload
            )

            print("POST STATUS:", post_response.status_code)

            post_pass = post_response.status_code == 200

            print(
                "POST TEST:",
                "PASS" if post_pass else "FAIL"
            )

            # STEP 3: Receive WebSocket broadcast

            print("\nSTEP 3: RECEIVING WEBSOCKET DATA")

            websocket_message = await asyncio.wait_for(
                websocket.recv(),
                timeout=5
            )

            websocket_data = json.loads(websocket_message)

            websocket_pass = websocket_data == payload

            print("WEBSOCKET OBJECT:",
                  websocket_data["detections"][0]["object"])

            print("WEBSOCKET DIRECTION:",
                  websocket_data["detections"][0]["direction"])

            print(
                "WEBSOCKET TEST:",
                "PASS" if websocket_pass else "FAIL"
            )

            # STEP 4: Retrieve latest detection

            print("\nSTEP 4: RETRIEVING LATEST DETECTION")

            get_response = await client.get(GET_URL)

            print("GET STATUS:", get_response.status_code)

            get_data = get_response.json()

            get_pass = get_data == payload

            print("GET OBJECT:",
                  get_data["detections"][0]["object"])

            print("GET DIRECTION:",
                  get_data["detections"][0]["direction"])

            print(
                "GET TEST:",
                "PASS" if get_pass else "FAIL"
            )

            # STEP 5: Compare all three payloads

            print("\nSTEP 5: COMPARING PAYLOADS")

            comparison_pass = (
                post_pass
                and websocket_pass
                and get_pass
            )

            print(
                "POST / WEBSOCKET / GET MATCH:",
                "PASS" if comparison_pass else "FAIL"
            )

            # FINAL SUMMARY

            print("\n" + "=" * 50)
            print("FINAL INTEGRATION TEST SUMMARY")
            print("=" * 50)

            print("POST endpoint:", "PASS" if post_pass else "FAIL")
            print("WebSocket broadcast:",
                  "PASS" if websocket_pass else "FAIL")
            print("GET latest detection:",
                  "PASS" if get_pass else "FAIL")
            print("Payload comparison:",
                  "PASS" if comparison_pass else "FAIL")

            print(
                "\nOVERALL:",
                "ALL TESTS PASSED"
                if comparison_pass
                else "INTEGRATION TEST FAILED"
            )


if __name__ == "__main__":
    asyncio.run(main())
