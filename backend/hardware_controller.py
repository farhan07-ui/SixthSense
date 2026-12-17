"""USB serial bridge from camera detections to the SixthSense NodeMCU."""
import json
import os
import threading
import time

try:
    import serial
except ImportError:
    serial = None


class HardwareController:
    def __init__(self):
        self.port_name = os.getenv("SIXTHSENSE_SERIAL_PORT", "COM9")
        self.baud_rate = 115200
        self._serial = None
        self._lock = threading.Lock()
        self._last_key = None
        self._last_sent_at = 0.0
        self._heartbeat_seconds = 0.8

    def _connect(self):
        if serial is None:
            raise RuntimeError("pyserial is not installed. Install it with: pip install pyserial")
        if self._serial is not None and self._serial.is_open:
            return
        connection = serial.Serial()
        connection.port = self.port_name
        connection.baudrate = self.baud_rate
        connection.timeout = 0
        connection.write_timeout = 0.25
        connection.dtr = False
        connection.rts = False
        connection.open()
        self._serial = connection
        print(f"SixthSense NodeMCU connected on {self.port_name}.")

    def send_detection(self, objects):
        """Send the highest-priority visible obstacle, with a heartbeat."""
        candidates = [
            item for item in (objects or [])
            if str(item.get("direction", "")).upper() in {"LEFT", "CENTRE", "CENTER", "RIGHT"}
        ]
        if candidates:
            primary = next((item for item in candidates if item.get("is_primary")), None)
            if primary is None:
                primary = min(candidates, key=lambda item: item.get("priority_rank") or 9999)
            direction = str(primary.get("direction", "NONE")).upper()
            if direction == "CENTER":
                direction = "CENTRE"
            distance = str(primary.get("distance_level", "UNKNOWN")).upper()
            if distance not in {"FAR", "MEDIUM", "CLOSE"}:
                distance = "UNKNOWN"
        else:
            direction, distance = "NONE", "NONE"

        key = (direction, distance)
        now = time.monotonic()
        with self._lock:
            if key == self._last_key and now - self._last_sent_at < self._heartbeat_seconds:
                return
            payload = json.dumps(
                {"direction": direction, "distance_level": distance},
                separators=(",", ":"),
            ) + "\n"
            try:
                self._connect()
                self._serial.write(payload.encode("utf-8"))
                self._serial.flush()
                self._last_key = key
                self._last_sent_at = now
            except Exception as error:
                print(f"SixthSense hardware serial error ({self.port_name}): {error}")
                self._serial = None


hardware_controller = HardwareController()
