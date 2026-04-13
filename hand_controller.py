"""
Hand gesture controller for the platformer game using MediaPipe.

Runs webcam hand detection in a background thread and exposes
the current gesture state for the game loop to read.

Gesture mapping:
  - Wrist X position (left/right of frame center) -> move left/right
  - Quick upward hand motion -> jump
  - Closed fist (fingertips near palm) -> shoot
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import cv2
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

    def __init__(self, model_path: str, camera: int = 0, show_preview: bool = True):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        self.camera = camera
        self.show_preview = show_preview
        self.state = HandState()
        self._running = False
        self._thread: threading.Thread | None = None

        # Tuning parameters
        self.dead_zone = 0.15          # center dead zone half-width (fraction of frame)
        self.jump_velocity_threshold = 0.04  # min upward wrist velocity (normalized/frame) to trigger jump
        self.fist_threshold = 0.09     # max avg fingertip-to-wrist distance to count as fist
        self.jump_cooldown = 0.4       # seconds between jumps
        self.shoot_cooldown = 0.3      # seconds between shots

        # Internal tracking
        self._prev_wrist_y = None
        self._last_jump_time = 0.0
        self._last_shoot_time = 0.0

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
        """Return the current hand state (thread-safe read)."""
        return self.state

    def consume_jump(self) -> bool:
        """Read and clear the jump flag (call once per frame)."""
        with self.state.lock:
            val = self.state.jump
            self.state.jump = False
            return val

    def consume_shoot(self) -> bool:
        """Read and clear the shoot flag (call once per frame)."""
        with self.state.lock:
            val = self.state.shoot
            self.state.shoot = False
            return val

    # Hand landmark connections for preview drawing
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]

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
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(time.time() * 1000)

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    self._process_landmarks(landmarks)

                    if self.show_preview:
                        self._draw_preview(frame, result)
                else:
                    with self.state.lock:
                        self.state.hand_detected = False
                        self.state.move_left = False
                        self.state.move_right = False
                    self._prev_wrist_y = None

                if self.show_preview:
                    self._draw_hud(frame)
                    cv2.imshow("Hand Controller", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        except RuntimeError:
            pass  # suppress shutdown errors from mediapipe internals
        finally:
            cap.release()
            if self.show_preview:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass
            if landmarker is not None:
                try:
                    landmarker.close()
                except RuntimeError:
                    pass
            self._running = False

    def _process_landmarks(self, landmarks):
        """Interpret hand landmarks into game actions."""
        now = time.time()
        wrist = landmarks[WRIST]

        # --- Movement (wrist X position) ---
        # Frame is mirrored, so wrist.x maps naturally:
        # wrist.x < 0.5 - dead_zone  => move left
        # wrist.x > 0.5 + dead_zone  => move right
        center = 0.5
        move_left = wrist.x < center - self.dead_zone
        move_right = wrist.x > center + self.dead_zone

        # --- Jump (quick upward wrist movement) ---
        trigger_jump = False
        if self._prev_wrist_y is not None:
            dy = self._prev_wrist_y - wrist.y  # positive = upward (y is inverted)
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

    def _draw_preview(self, frame, result):
        """Draw hand skeleton on the preview window."""
        h, w = frame.shape[:2]
        for landmarks in result.hand_landmarks:
            for a, b in self.HAND_CONNECTIONS:
                x1, y1 = int(landmarks[a].x * w), int(landmarks[a].y * h)
                x2, y2 = int(landmarks[b].x * w), int(landmarks[b].y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for lm in landmarks:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (0, 0, 255), -1)

    def _draw_hud(self, frame):
        """Draw control state overlay on the preview."""
        h, w = frame.shape[:2]
        state = self.state

        # Draw dead zone guides
        left_line = int((0.5 - self.dead_zone) * w)
        right_line = int((0.5 + self.dead_zone) * w)
        cv2.line(frame, (left_line, 0), (left_line, h), (100, 100, 255), 1)
        cv2.line(frame, (right_line, 0), (right_line, h), (100, 100, 255), 1)

        # Status text
        status = []
        if state.hand_detected:
            status.append("HAND OK")
        else:
            status.append("NO HAND")
        if state.move_left:
            status.append("<< LEFT")
        elif state.move_right:
            status.append("RIGHT >>")
        else:
            status.append("IDLE")

        text = " | ".join(status)
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "Fist=Shoot | Flick Up=Jump", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

