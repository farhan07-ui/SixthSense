
import asyncio
import httpx
import websockets

WS_URL = "ws://127.0.0.1:8000/ws/detections"
POST_URL = "http://127.0.0.1:8000/detections"

valid_payload = {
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


async def check_no_broadcast(websocket, test_name):

    try:
        message = await asyncio.wait_for(
            websocket.recv(),
            timeout=1.5
        )

        print(f"FAIL: {test_name}")
        print("Unexpected WebSocket message:", message)
        return False

    except asyncio.TimeoutError:
        print(f"PASS: No broadcast for {test_name}")
        return True


async def main():

    print("STARTING INVALID PAYLOAD TESTS\n")

    async with websockets.connect(WS_URL) as websocket:

        print("WEBSOCKET CONNECTED\n")

        async with httpx.AsyncClient() as client:

            # TEST 1: Malformed JSON

            print("TEST 1: MALFORMED JSON")

            response = await client.post(
                POST_URL,
                content="{invalid json",
                headers={"Content-Type": "application/json"}
            )

            print("STATUS:", response.status_code)
            print("RESPONSE:", response.text)

            test1 = response.status_code == 422

            print("HTTP VALIDATION:",
                  "PASS" if test1 else "FAIL")

            no_broadcast1 = await check_no_broadcast(
                websocket, "Malformed JSON"
            )

            print()

            # TEST 2: Missing required fields

            print("TEST 2: MISSING REQUIRED FIELDS")

            response = await client.post(
                POST_URL,
                json={}
            )

            print("STATUS:", response.status_code)
            print("RESPONSE:", response.json())

            test2 = response.status_code == 422

            print("HTTP VALIDATION:",
                  "PASS" if test2 else "FAIL")

            no_broadcast2 = await check_no_broadcast(
                websocket, "Missing required fields"
            )

            print()

            # TEST 3: Invalid direction value

            print("TEST 3: INVALID FIELD VALUE")

            invalid_payload = valid_payload.copy()

            invalid_payload["detections"] = [
                detection.copy()
                for detection in valid_payload["detections"]
            ]

            invalid_payload["detections"][0]["direction"] = "UP"

            response = await client.post(
                POST_URL,
                json=invalid_payload
            )

            print("STATUS:", response.status_code)
            print("RESPONSE:", response.json())

            test3 = response.status_code == 422

            print("HTTP VALIDATION:",
                  "PASS" if test3 else "FAIL")

            no_broadcast3 = await check_no_broadcast(
                websocket, "Invalid direction"
            )

            print()

            # FINAL RESULTS

            results = [
                test1,
                test2,
                test3,
                no_broadcast1,
                no_broadcast2,
                no_broadcast3
            ]

            print("=" * 45)
            print("FINAL TEST SUMMARY")
            print("=" * 45)

            print("Malformed JSON:", "PASS" if test1 else "FAIL")
            print("Missing fields:", "PASS" if test2 else "FAIL")
            print("Invalid direction:", "PASS" if test3 else "FAIL")

            print("No broadcast - Test 1:",
                  "PASS" if no_broadcast1 else "FAIL")

            print("No broadcast - Test 2:",
                  "PASS" if no_broadcast2 else "FAIL")

            print("No broadcast - Test 3:",
                  "PASS" if no_broadcast3 else "FAIL")

            print("\nOVERALL:",
                  "ALL TESTS PASSED" if all(results)
                  else "SOME TESTS FAILED")


asyncio.run(main())
