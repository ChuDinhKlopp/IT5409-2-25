"""
Hand gesture controller for the platformer game using MediaPipe.

Runs webcam hand detection in a background thread and exposes
the current gesture state for the game loop to read.

Gesture mapping:
  - Wrist X position (calibrated range) -> move left/right
  - Quick upward hand motion -> jump
  - Closed fist (fingertips near palm) -> shoot

Features:
  - PiP: latest annotated frame shared for pygame rendering (no cv2.imshow)
  - Dynamic calibration: records wrist X range, maps it to movement
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Landmark indices
WRIST = 0
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
INDEX_MCP = 5  # base of index finger


class HandState:
    """Shared state updated by the detection thread, read by the game loop."""

    def __init__(self):
        self.move_left = False
        self.move_right = False
        self.jump = False
        self.shoot = False
        self.hand_detected = False
        # Normalized wrist position (0.0 = left edge, 1.0 = right edge)
        self.wrist_x = 0.5
        self.wrist_y = 0.5
        self.lock = threading.Lock()


class HandController:
    """Manages MediaPipe hand detection in a background thread."""

    def __init__(self, model_path: str, camera: int = 0, frame_callback=None):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        self.camera = camera
        self.state = HandState()
        self._running = False
        self._thread: threading.Thread | None = None
        self.frame_callback = frame_callback  # Callback to share frames with YOLO

        # Tuning parameters
        self.dead_zone = 0.15          # center dead zone half-width (fraction of calibrated range)
        self.jump_velocity_threshold = 0.04  # min upward wrist velocity (normalized/frame) to trigger jump
        self.fist_threshold = 0.09     # max avg fingertip-to-wrist distance to count as fist
        self.jump_cooldown = 0.4       # seconds between jumps
        self.shoot_cooldown = 0.3      # seconds between shots

        # Internal tracking
        self._prev_wrist_y = None
        self._last_jump_time = 0.0
        self._last_shoot_time = 0.0

        # --- PiP frame sharing ---
        # The thread writes annotated BGR frames here; the game loop reads them.
        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None

        # --- Calibration ---
        self._calibrating = False
        self._calib_lock = threading.Lock()
        self._calib_min_x = 1.0   # will shrink as user moves left
        self._calib_max_x = 0.0   # will grow as user moves right
        # After calibration these become the movement mapping range.
        # Defaults = full frame (fallback if never calibrated).
        self.range_min_x = 0.0
        self.range_max_x = 1.0
        self.calibrated = False

    # ------------------------------------------------------------------ public
    def start(self):
        """Start the hand detection thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the hand detection thread."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def get_state(self) -> HandState:
        return self.state

    def consume_jump(self) -> bool:
        with self.state.lock:
            val = self.state.jump
            self.state.jump = False
            return val

    def consume_shoot(self) -> bool:
        with self.state.lock:
            val = self.state.shoot
            self.state.shoot = False
            return val

    def get_pip_frame(self) -> np.ndarray | None:
        """Return the latest annotated RGB frame (or None). Non-blocking."""
        with self._frame_lock:
            return self._latest_frame

    # --- Calibration API --------------------------------------------------
    def start_calibration(self):
        """Begin recording wrist X range."""
        with self._calib_lock:
            self._calibrating = True
            self._calib_min_x = 1.0
            self._calib_max_x = 0.0

    def finish_calibration(self):
        """Finalise the recorded range and apply it."""
        with self._calib_lock:
            self._calibrating = False
            span = self._calib_max_x - self._calib_min_x
            if span > 0.05:  # sanity: need at least some range
                # Add a small margin so the player doesn't have to reach the
                # absolute extremes during gameplay.
                margin = span * 0.05
                self.range_min_x = self._calib_min_x + margin
                self.range_max_x = self._calib_max_x - margin
                self.calibrated = True

    def get_calibration_progress(self) -> tuple[float, float]:
        """Return (min_x, max_x) recorded so far during calibration."""
        with self._calib_lock:
            return self._calib_min_x, self._calib_max_x

    def is_calibrating(self) -> bool:
        with self._calib_lock:
            return self._calibrating

    # ---------------------------------------------------------------- drawing

    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]

    def _annotate_frame(self, frame, result):
        """Draw hand skeleton + HUD onto the frame (BGR, in-place)."""
        h, w = frame.shape[:2]

        # Hand skeleton
        if result.hand_landmarks:
            for landmarks in result.hand_landmarks:
                for a, b in self.HAND_CONNECTIONS:
                    x1, y1 = int(landmarks[a].x * w), int(landmarks[a].y * h)
                    x2, y2 = int(landmarks[b].x * w), int(landmarks[b].y * h)
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                for lm in landmarks:
                    cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (0, 0, 255), -1)

        # Dead-zone / range guides
        left_px = int(self.range_min_x * w)
        right_px = int(self.range_max_x * w)
        center_x = (self.range_min_x + self.range_max_x) / 2
        dz_left = int((center_x - self.dead_zone * (self.range_max_x - self.range_min_x)) * w)
        dz_right = int((center_x + self.dead_zone * (self.range_max_x - self.range_min_x)) * w)

        cv2.line(frame, (left_px, 0), (left_px, h), (255, 100, 100), 1)
        cv2.line(frame, (right_px, 0), (right_px, h), (255, 100, 100), 1)
        cv2.line(frame, (dz_left, 0), (dz_left, h), (100, 100, 255), 1)
        cv2.line(frame, (dz_right, 0), (dz_right, h), (100, 100, 255), 1)

        # Status
        state = self.state
        parts = []
        if state.hand_detected:
            parts.append("HAND OK")
        else:
            parts.append("NO HAND")
        if state.move_left:
            parts.append("<< LEFT")
        elif state.move_right:
            parts.append("RIGHT >>")
        else:
            parts.append("IDLE")
        cv2.putText(frame, " | ".join(parts), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if self._calibrating:
            cv2.putText(frame, "CALIBRATING - move hand left & right",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        else:
            cv2.putText(frame, "Fist=Shoot | Flick Up=Jump", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # ----------------------------------------------------------- thread entry

    def _run(self):
        """Background thread: capture frames, detect hands, update state."""
        base_options = python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        cap = cv2.VideoCapture(self.camera)
        if not cap.isOpened():
            print(f"[HandController] Could not open camera {self.camera}")
            self._running = False
            return

        landmarker = None
        try:
            landmarker = vision.HandLandmarker.create_from_options(options)
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)  # mirror
                
                # Share frame with YOLO detector (raw frame, before annotation)
                if self.frame_callback is not None:
                    self.frame_callback(frame)
                
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(time.time() * 1000)

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    self._update_calibration(landmarks)
                    if not self._calibrating:
                        self._process_landmarks(landmarks)
                    else:
                        # During calibration, still track detection but don't
                        # issue movement commands.
                        with self.state.lock:
                            self.state.hand_detected = True
                            self.state.wrist_x = landmarks[WRIST].x
                            self.state.wrist_y = landmarks[WRIST].y
                            self.state.move_left = False
                            self.state.move_right = False
                else:
                    with self.state.lock:
                        self.state.hand_detected = False
                        self.state.move_left = False
                        self.state.move_right = False
                    self._prev_wrist_y = None

                # Annotate and share the frame for PiP
                annotated = frame.copy()
                self._annotate_frame(annotated, result)
                # Convert BGR -> RGB for pygame
                rgb_annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                with self._frame_lock:
                    self._latest_frame = rgb_annotated

        except RuntimeError:
            pass
        finally:
            cap.release()
            if landmarker is not None:
                try:
                    landmarker.close()
                except RuntimeError:
                    pass
            self._running = False

    # ------------------------------------------------------- landmark logic

    def _update_calibration(self, landmarks):
        """During calibration, expand recorded wrist X range."""
        with self._calib_lock:
            if not self._calibrating:
                return
            wx = landmarks[WRIST].x
            if wx < self._calib_min_x:
                self._calib_min_x = wx
            if wx > self._calib_max_x:
                self._calib_max_x = wx

    def _process_landmarks(self, landmarks):
        """Interpret hand landmarks into game actions."""
        now = time.time()
        wrist = landmarks[WRIST]

        # --- Movement (wrist X mapped to calibrated range) ---
        rng = self.range_max_x - self.range_min_x
        if rng > 0.01:
            # Normalise wrist.x into [0, 1] within the calibrated range
            t = (wrist.x - self.range_min_x) / rng
            t = max(0.0, min(1.0, t))
        else:
            t = 0.5

        move_left = t < 0.5 - self.dead_zone
        move_right = t > 0.5 + self.dead_zone

        # --- Jump (quick upward wrist movement) ---
        trigger_jump = False
        if self._prev_wrist_y is not None:
            dy = self._prev_wrist_y - wrist.y  # positive = upward
            if dy > self.jump_velocity_threshold and (now - self._last_jump_time) > self.jump_cooldown:
                trigger_jump = True
                self._last_jump_time = now
        self._prev_wrist_y = wrist.y

        # --- Shoot (closed fist: fingertips close to wrist) ---
        trigger_shoot = False
        tips = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
        total_dist = 0.0
        for tip_idx in tips:
            tip = landmarks[tip_idx]
            dx = tip.x - wrist.x
            dy = tip.y - wrist.y
            total_dist += math.hypot(dx, dy)
        avg_dist = total_dist / len(tips)

        if avg_dist < self.fist_threshold and (now - self._last_shoot_time) > self.shoot_cooldown:
            trigger_shoot = True
            self._last_shoot_time = now

        # --- Update shared state ---
        with self.state.lock:
            self.state.hand_detected = True
            self.state.wrist_x = wrist.x
            self.state.wrist_y = wrist.y
            self.state.move_left = move_left
            self.state.move_right = move_right
            if trigger_jump:
                self.state.jump = True
            if trigger_shoot:
                self.state.shoot = True
