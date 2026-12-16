
import httpx
import json
import time

BASE_URL = "http://127.0.0.1:8000"

def create_payload(object_name, direction, confidence):

    return {
        "schema_version": "1.0",
        "timestamp": time.time(),
        "frame": {
            "width": 1280,
            "height": 720
        },
        "detections": [
            {
                "object": object_name,
                "direction": direction,
                "confidence": confidence,
                "bbox": [0, 4, 388, 636],
                "relative_depth": 1.363,
                "distance_level": "FAR",
                "priority_score": 1,
                "priority_rank": 1,
                "priority": 1,
                "is_primary": True,
                "alert": f"FAR obstacle detected on {direction}"
            }
        ],
        "directional_summary": {
            "LEFT": {
                "status": "FAR" if direction == "LEFT" else "NONE",
                "max_relative_depth": 1.363 if direction == "LEFT" else None
            },
            "CENTRE": {
                "status": "FAR" if direction == "CENTRE" else "NONE",
                "max_relative_depth": 1.363 if direction == "CENTRE" else None
            },
            "RIGHT": {
                "status": "FAR" if direction == "RIGHT" else "NONE",
                "max_relative_depth": 1.363 if direction == "RIGHT" else None
            }
        },
        "movement_warning": "VERIFY PATH BEFORE MOVEMENT"
    }


def main():

    print("STARTING GET LATEST DETECTION TEST\n")

    with httpx.Client() as client:

        # TEST 1: First POST

        print("TEST 1: SENDING FIRST DETECTION")

        payload1 = create_payload("person", "LEFT", 0.75)

        response1 = client.post(
            f"{BASE_URL}/detections",
            json=payload1
        )

        print("POST STATUS:", response1.status_code)

        # TEST 2: Retrieve latest detection

        print("\nTEST 2: GET LATEST DETECTION")

        get_response1 = client.get(
            f"{BASE_URL}/detections/latest"
        )

        print("GET STATUS:", get_response1.status_code)

        data1 = get_response1.json()

        print("RETRIEVED OBJECT:",
              data1["detections"][0]["object"])

        print("RETRIEVED DIRECTION:",
              data1["detections"][0]["direction"])

        test1 = (
            get_response1.status_code == 200
            and data1["detections"][0]["object"] == "person"
            and data1["detections"][0]["direction"] == "LEFT"
        )

        print("FIRST RETRIEVAL:",
              "PASS" if test1 else "FAIL")

        # TEST 3: Send a second detection

        print("\nTEST 3: SENDING SECOND DETECTION")

        payload2 = create_payload("car", "RIGHT", 0.92)

        response2 = client.post(
            f"{BASE_URL}/detections",
            json=payload2
        )

        print("POST STATUS:", response2.status_code)

        # TEST 4: Retrieve updated detection

        print("\nTEST 4: VERIFYING LATEST DATA")

        get_response2 = client.get(
            f"{BASE_URL}/detections/latest"
        )

        print("GET STATUS:", get_response2.status_code)

        data2 = get_response2.json()

        print("LATEST OBJECT:",
              data2["detections"][0]["object"])

        print("LATEST DIRECTION:",
              data2["detections"][0]["direction"])

        test2 = (
            get_response2.status_code == 200
            and data2["detections"][0]["object"] == "car"
            and data2["detections"][0]["direction"] == "RIGHT"
        )

        print("LATEST DATA UPDATE:",
              "PASS" if test2 else "FAIL")

        print("\n" + "=" * 40)
        print("FINAL TEST SUMMARY")
        print("=" * 40)

        print("First retrieval:", "PASS" if test1 else "FAIL")
        print("Latest data update:", "PASS" if test2 else "FAIL")

        print("\nOVERALL:",
              "ALL TESTS PASSED" if test1 and test2
              else "SOME TESTS FAILED")


if __name__ == "__main__":
    main()
