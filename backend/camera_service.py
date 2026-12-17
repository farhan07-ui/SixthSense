import cv2
import time
import threading
from datetime import datetime, timezone, timedelta

try:
    from backend.vision import process_frame
    from backend.adapters.detection_adapter import adapt_camera_result
    from backend.hardware_controller import hardware_controller
except ModuleNotFoundError:
    from vision import process_frame
    from adapters.detection_adapter import adapt_camera_result
    from hardware_controller import hardware_controller

IST = timezone(timedelta(hours=5, minutes=30))


class CameraDetectionService:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index

        self.stop_event = threading.Event()
        self.thread = None
        self.processing_thread = None

        self.lock = threading.Lock()

        self.status = "STOPPED"
        self.error = None
        self.camera_source = None

        self.latest_result = None
        self.latest_frame = None
        self.latest_raw_frame = None
        self.frame_id = 0

    def start(self):
        with self.lock:
            if self.thread and self.thread.is_alive():
                return {
                    "success": True,
                    "status": self.status,
                    "message": "Detection is already running.",
                }

            self.stop_event.clear()
            self.error = None
            self.status = "STARTING"
            self.camera_source = "webcam"

            self.latest_result = None
            self.latest_frame = None
            self.latest_raw_frame = None
            self.frame_id = 0

            self.thread = threading.Thread(
                target=self._run, name="SixthSenseCamera", daemon=True
            )

            self.thread.start()

        return {
            "success": True,
            "status": "STARTING",
            "message": "Camera service is starting.",
        }

    def start_mobile(self):
        """Start AI processing using frames submitted by a mobile device."""
        with self.lock:
            if self.thread and self.thread.is_alive():
                return {
                    "success": True,
                    "status": self.status,
                    "message": "Detection is already running.",
                }

            self.stop_event.clear()
            self.error = None
            self.status = "STARTING"
            self.camera_source = "mobile"
            self.latest_result = None
            self.latest_frame = None
            self.latest_raw_frame = None
            self.frame_id = 0

            self.thread = threading.Thread(
                target=self._run_mobile, name="SixthSenseMobileCamera", daemon=True
            )
            self.thread.start()

        return {
            "success": True,
            "status": "STARTING",
            "message": "Mobile camera service is starting.",
        }

    def submit_mobile_frame(self, frame):
        """Accept a decoded OpenCV frame from the mobile device."""
        if frame is None or not hasattr(frame, "shape") or len(frame.shape) != 3:
            raise ValueError("Invalid mobile camera frame.")

        height, width = frame.shape[:2]

        # Preserve aspect ratio while limiting preview size.
        scale = min(960 / width, 720 / height, 1.0)

        preview_width = int(width * scale)
        preview_height = int(height * scale)

        # Mobile uploads are already capped at 640px wide. Avoid a needless
        # resize when the frame is within the preview limit.
        if scale < 1.0:
            preview = cv2.resize(
                frame, (preview_width, preview_height), interpolation=cv2.INTER_AREA
            )
        else:
            preview = frame

        encoded, buffer = cv2.imencode(
            ".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 70]
        )

        if not encoded:
            raise RuntimeError("Unable to encode mobile camera frame.")

        with self.lock:
            if self.camera_source != "mobile":
                raise RuntimeError("Mobile camera is not the active camera source.")

            if self.status not in ("STARTING", "RUNNING"):
                raise RuntimeError("Mobile camera service is not running.")

            self.latest_frame = buffer.tobytes()
            self.latest_raw_frame = frame.copy()
            self.frame_id += 1

    def stop(self):
        self.stop_event.set()
        thread = self.thread

        if thread and thread.is_alive():
            thread.join(timeout=10)

        if thread and thread.is_alive():
            return {
                "success": False,
                "status": self.status,
                "message": "Camera service is still stopping.",
            }

        with self.lock:
            self.status = "STOPPED"
            self.latest_result = None
            self.latest_frame = None
            self.latest_raw_frame = None

        return {"success": True, "status": "STOPPED", "message": "Detection stopped."}

    # Continuously capture webcam frames.
    def _run(self):
        camera = None

        try:
            camera = cv2.VideoCapture(self.camera_index)

            if not camera.isOpened():
                raise RuntimeError("Unable to open the webcam.")

            with self.lock:
                self.status = "RUNNING"

            print("SixthSense camera service started.")

            # AI processing runs independently.
            self.processing_thread = threading.Thread(
                target=self._process_loop, name="SixthSenseAI", daemon=True
            )
            self.processing_thread.start()

            consecutive_failures = 0

            while not self.stop_event.is_set():
                success, frame = camera.read()

                if not success or frame is None:
                    consecutive_failures += 1

                    if consecutive_failures >= 30:
                        raise RuntimeError("Unable to read frames from the webcam.")

                    time.sleep(0.02)
                    continue

                consecutive_failures = 0

                # Prepare the live preview.
                preview = cv2.resize(frame, (640, 480))

                encoded, buffer = cv2.imencode(
                    ".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75]
                )

                with self.lock:
                    if encoded:
                        self.latest_frame = buffer.tobytes()

                    # Keep only the newest frame for AI processing.
                    self.latest_raw_frame = frame.copy()
                    self.frame_id += 1

        except Exception as error:
            with self.lock:
                self.error = str(error)
                self.status = "ERROR"

            self.stop_event.set()
            print(f"SixthSense camera error: {error}")

        finally:
            if camera is not None:
                camera.release()

            if self.processing_thread and self.processing_thread.is_alive():
                self.processing_thread.join(timeout=10)

            with self.lock:
                if self.status != "ERROR":
                    self.status = "STOPPED"

            print("SixthSense camera released.")

        # Keep the mobile camera service alive while phone frames are received.

    def _run_mobile(self):
        try:
            with self.lock:
                self.status = "RUNNING"

            print("SixthSense mobile camera service started.")

            self.processing_thread = threading.Thread(
                target=self._process_loop, name="SixthSenseMobileAI", daemon=True
            )
            self.processing_thread.start()

            while not self.stop_event.is_set():
                time.sleep(0.1)

        except Exception as error:
            with self.lock:
                self.error = str(error)
                self.status = "ERROR"

            self.stop_event.set()
            print(f"SixthSense mobile camera error: {error}")

        finally:
            if self.processing_thread and self.processing_thread.is_alive():
                self.processing_thread.join(timeout=10)

            with self.lock:
                if self.status != "ERROR":
                    self.status = "STOPPED"

            print("SixthSense mobile camera service stopped.")

    # Process the newest available frame independently.
    def _process_loop(self):
        last_processed_id = 0

        try:
            while not self.stop_event.is_set():
                with self.lock:
                    current_id = self.frame_id

                    if (
                        self.latest_raw_frame is not None
                        and current_id != last_processed_id
                    ):
                        frame = self.latest_raw_frame.copy()
                        last_processed_id = current_id
                    else:
                        frame = None

                if frame is None:
                    time.sleep(0.01)
                    continue

                result = process_frame(frame)

                if result is None:
                    continue

                result.pop("annotated_frame", None)

                captured_at = datetime.now(IST)
                response = {
                    "version": "1.0",
                    "timestamp": captured_at.isoformat(),
                    **result,
                }
                response["detection_payload"] = adapt_camera_result(
                    result=result,
                    frame_width=frame.shape[1],
                    frame_height=frame.shape[0],
                    timestamp=captured_at.timestamp(),
                )

                with self.lock:
                    self.latest_result = response

                # Drive the physical LEDs and buzzers from the primary camera obstacle.
                hardware_controller.send_detection(result.get("objects", []))

        except Exception as error:
            with self.lock:
                self.error = str(error)
                self.status = "ERROR"

            self.stop_event.set()
            print(f"SixthSense AI processing error: {error}")

    def get_status(self):
        with self.lock:
            return {
                "status": self.status,
                "error": self.error,
                "camera_index": self.camera_index,
                "camera_source": self.camera_source,
                "running": (
                    self.thread is not None
                    and self.thread.is_alive()
                    and self.status == "RUNNING"
                ),
            }

    def get_latest_result(self):
        with self.lock:
            if self.latest_result is None:
                return None

            return self.latest_result.copy()

    def get_latest_frame(self):
        with self.lock:
            return self.latest_frame


camera_service = CameraDetectionService()
