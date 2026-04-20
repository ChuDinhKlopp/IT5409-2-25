"""
YOLO object detection controller for triggering burst ability.

Runs YOLO inference in a background thread using frames shared from
the main camera stream (MediaPipe). No separate camera access.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


class YOLOState:
    """Shared state updated by the detection thread, read by the game loop."""

    def __init__(self):
        self.detected = False
        self.detections = []  # List of detected classes/confidence
        self.lock = threading.Lock()


class YOLODetector:
    """Manages YOLO detection in a background thread using shared frames."""

    def __init__(self, model_path: str, confidence_threshold: float = 0.5):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        self.state = YOLOState()
        self._running = False
        self._thread: threading.Thread | None = None
        self.confidence_threshold = confidence_threshold

        # Detection cooldown to avoid spamming
        self.detection_cooldown = 0.5  # seconds between detections
        self._last_detection_time = 0.0

        # Frame sharing from main camera
        self._frame_lock = threading.Lock()
        self._latest_frame: cv2.Mat | None = None

        # Model will be loaded in thread
        self.model = None

    # ------------------------------------------------------------------ public
    def start(self):
        """Start the detection thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the detection thread."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def get_state(self) -> YOLOState:
        return self.state

    def consume_detection(self) -> bool:
        """Check if something was detected (one-shot, consumes the flag)."""
        with self.state.lock:
            val = self.state.detected
            self.state.detected = False
            return val

    def get_detections(self) -> list:
        """Get list of current detections."""
        with self.state.lock:
            return self.state.detections.copy()

    def update_frame(self, frame: cv2.Mat):
        """Update the latest frame for YOLO processing (called from main thread)."""
        with self._frame_lock:
            self._latest_frame = frame.copy() if frame is not None else None

    # ----------------------------------------------------------- thread entry

    def _run(self):
        """Background thread: process shared frames, detect objects, update state."""
        try:
            # Load YOLO model and try to use CUDA if available
            self.model = YOLO(str(self.model_path))

            # Try to set CUDA device
            try:
                # Check if CUDA is available by trying to move model to GPU
                import torch
                if torch.cuda.is_available():
                    self.model.to('cuda')
                    print(f"[YOLODetector] Model loaded on CUDA: {self.model_path}")
                else:
                    print(f"[YOLODetector] CUDA not available, using CPU: {self.model_path}")
            except ImportError:
                # torch not available, try alternative CUDA check
                try:
                    # Alternative way to check CUDA
                    if hasattr(self.model, 'device') and 'cuda' in str(self.model.device):
                        print(f"[YOLODetector] Model loaded on CUDA: {self.model_path}")
                    else:
                        print(f"[YOLODetector] Using CPU (CUDA check failed): {self.model_path}")
                except:
                    print(f"[YOLODetector] Model loaded (device unknown): {self.model_path}")

            while self._running:
                # Get latest frame
                with self._frame_lock:
                    frame = self._latest_frame

                if frame is not None:
                    # Run inference
                    results = self.model(frame, conf=self.confidence_threshold, verbose=False)

                    # Extract detections
                    detections = []
                    if results and len(results) > 0:
                        boxes = results[0].boxes
                        if boxes is not None:
                            for box in boxes:
                                class_id = int(box.cls[0])
                                confidence = float(box.conf[0])
                                class_name = self.model.names[class_id]
                                detections.append({
                                    'class_id': class_id,
                                    'class_name': class_name,
                                    'confidence': confidence
                                })

                    # Write to shared state
                    now = time.time()
                    with self.state.lock:
                        self.state.detections = detections
                        # Set detected flag if there's a new detection with cooldown
                        if len(detections) > 0 and (now - self._last_detection_time) > self.detection_cooldown:
                            self.state.detected = True
                            self._last_detection_time = now

                # Sleep to reduce CPU usage when no frame
                time.sleep(0.1)

        except Exception as e:
            print(f"[YOLODetector] Error: {e}")
        finally:
            self._running = False
