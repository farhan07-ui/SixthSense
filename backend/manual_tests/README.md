# Backend manual integration checks

These scripts were carried over from the team's `farhan-backend` branch and are intentionally kept separate from pytest discovery. They exercise a running local backend over HTTP and WebSockets.

## Run

From the repository root, install the root dependencies and start the backend in one terminal:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, run the checks individually:

```bash
python backend/manual_tests/check_end_to_end.py
python backend/manual_tests/check_get_latest.py
python backend/manual_tests/check_invalid_payload.py
python backend/manual_tests/check_multiple_websocket.py
python backend/manual_tests/check_websocket.py
python backend/manual_tests/check_websocket_disconnect.py
```

These are live-server smoke checks, not isolated unit tests. They are not being reported as passing until run against the integrated backend. Camera/model startup and physical webcam checks require the local model assets and camera hardware.
