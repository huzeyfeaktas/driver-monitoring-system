"""
main.py — Entry Point & Orchestrator for the Driver Monitoring System (DMS)

This is the top-level application class that wires together all subsystems:
    • CameraStream  → frames
    • FaceAnalyzer   → drowsiness + head pose
    • ObjectDetector → phone / cigarette
    • AlertSystem    → audio warnings
    • HUD Overlay    → status bar, FPS, state indicator

Architecture:
    The DriverMonitoringApp follows the "Mediator" pattern: it owns all
    subsystems and coordinates their interactions through a single run loop.
    No subsystem knows about the others — all communication goes through
    the orchestrator's result dicts.

Usage:
    python main.py
"""

import cv2
import sys
import time
import logging
from enum import Enum
from collections import deque
from typing import Optional

import numpy as np

from config import AppConfig
from utils import CameraStream, AlertSystem, draw_text_with_bg
from detectors import FaceAnalyzer, ObjectDetector

# ─── Logging Setup ────────────────────────────────────────────────────────
# Structured logging with timestamps — essential for post-incident analysis
# in a production driving safety system.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-14s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("DMS.main")


# ═══════════════════════════════════════════════════════════════════════════
#  Driver State Enum
# ═══════════════════════════════════════════════════════════════════════════
class DriverState(Enum):
    """
    Finite-state representation of the driver's current condition.

    Using an enum prevents magic-string bugs and makes state transitions
    explicit and auditable.
    """
    NORMAL = "NORMAL"
    DROWSY = "DROWSY"
    DISTRACTED = "DISTRACTED"
    PHONE_DETECTED = "PHONE DETECTED"


# ═══════════════════════════════════════════════════════════════════════════
#  DriverMonitoringApp — Main Orchestrator
# ═══════════════════════════════════════════════════════════════════════════
class DriverMonitoringApp:
    """
    Production-grade orchestrator for the Driver Monitoring System.

    Lifecycle:
        1. __init__   → Load config, instantiate subsystems
        2. run()      → Main loop (read → detect → alert → display)
        3. shutdown() → Release all resources gracefully

    FPS Measurement:
        Uses a rolling window of the last 30 frame timestamps to compute
        a smoothed FPS value, avoiding the jitter of per-frame 1/dt calculation.
    """

    # Window title
    WINDOW_NAME = "Driver Monitoring System — DMS v1.0"

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._state = DriverState.NORMAL

        # Rolling FPS measurement (last N frame timestamps).
        self._fps_window = deque(maxlen=30)
        self._current_fps: float = 0.0

        # ── Initialize subsystems ──
        logger.info("=" * 60)
        logger.info("  Driver Monitoring System — Initializing")
        logger.info("=" * 60)

        try:
            self._camera = CameraStream(self._config)
            self._camera.start()
        except RuntimeError as e:
            logger.critical(f"Camera initialization failed: {e}")
            sys.exit(1)

        self._face_analyzer = FaceAnalyzer(self._config)
        self._object_detector = ObjectDetector(self._config)
        self._alert_system = AlertSystem(self._config)

        logger.info("All subsystems initialized. Starting main loop...")

    # ───────────────────────────────────────────────────────────────────
    #  Main Loop
    # ───────────────────────────────────────────────────────────────────
    def run(self) -> None:
        """
        Core processing loop.

        Flow per iteration:
            1. Read frame from threaded camera
            2. Face analysis (EAR + head pose)
            3. Object detection (YOLOv8, every N frames)
            4. Determine driver state (priority: phone > drowsy > distracted)
            5. Trigger alerts if necessary
            6. Draw HUD overlay
            7. Display frame & handle key input

        Why this order?
            Face analysis modifies the frame (draws contours/axes), then
            object detection adds bounding boxes. The HUD goes last so it's
            always on top and never occluded by detection visuals.
        """
        try:
            while True:
                frame = self._camera.read()
                if frame is None:
                    continue

                # ── Timestamp for FPS calculation ──
                self._fps_window.append(time.time())
                self._update_fps()

                # ── Step 1: Face Analysis ──
                face_result = self._face_analyzer.process(frame)
                frame = face_result["frame"]

                # ── Step 2: Object Detection ──
                obj_result = self._object_detector.process(frame)
                frame = obj_result["frame"]

                # ── Step 3: State Machine ──
                self._update_state(face_result, obj_result)

                # ── Step 4: Alert Logic ──
                if self._state != DriverState.NORMAL:
                    self._alert_system.trigger()

                # ── Step 5: HUD Overlay ──
                self._draw_hud(frame, face_result, obj_result)

                # ── Step 6: Display ──
                cv2.imshow(self.WINDOW_NAME, frame)

                # 'q' to quit. waitKey(1) ≈ 1 ms — minimal impact on FPS.
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:  # q or ESC
                    logger.info("User requested exit.")
                    break

        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received. Shutting down...")
        finally:
            self.shutdown()

    # ───────────────────────────────────────────────────────────────────
    #  State Machine
    # ───────────────────────────────────────────────────────────────────
    def _update_state(self, face_result: dict, obj_result: dict) -> None:
        """
        Determine the current driver state based on detection results.

        Priority order (highest → lowest):
            1. PHONE_DETECTED — immediate safety hazard
            2. DROWSY         — high risk of losing vehicle control
            3. DISTRACTED     — driver looking away
            4. NORMAL         — all clear

        This priority ensures the most critical alert is always shown
        even if multiple conditions are true simultaneously.
        """
        if obj_result.get("phone_detected"):
            self._state = DriverState.PHONE_DETECTED
        elif face_result.get("is_drowsy"):
            self._state = DriverState.DROWSY
        elif face_result.get("is_distracted"):
            self._state = DriverState.DISTRACTED
        else:
            self._state = DriverState.NORMAL

    # ───────────────────────────────────────────────────────────────────
    #  FPS Measurement
    # ───────────────────────────────────────────────────────────────────
    def _update_fps(self) -> None:
        """
        Compute smoothed FPS from a rolling window of timestamps.

        Why rolling average instead of 1/dt?
            Single-frame dt is noisy (GC pauses, OS scheduling). A 30-frame
            window smooths out spikes and gives the user a stable readout.
        """
        if len(self._fps_window) >= 2:
            elapsed = self._fps_window[-1] - self._fps_window[0]
            if elapsed > 0:
                self._current_fps = (len(self._fps_window) - 1) / elapsed

    # ───────────────────────────────────────────────────────────────────
    #  HUD Overlay
    # ───────────────────────────────────────────────────────────────────
    def _draw_hud(self, frame: np.ndarray, face_result: dict, obj_result: dict) -> None:
        """
        Render the heads-up display overlay on the frame.

        Layout:
            ┌──────────────────────────────────────────┐
            │  [FPS: 28.4]   STATUS: NORMAL   [EAR: 0.27]  │  ← Status bar
            │                                              │
            │        (live video with detections)          │
            │                                              │
            │  Yaw: 5.2°  Pitch: -3.1°  Roll: 1.8°       │  ← Bottom info
            └──────────────────────────────────────────────┘
        """
        h, w = frame.shape[:2]
        ui = self._config.ui

        # ── Top Status Bar (semi-transparent dark background) ──
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, ui.status_bar_height), ui.color_bg, -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # State color mapping
        state_colors = {
            DriverState.NORMAL: ui.color_normal,
            DriverState.DROWSY: ui.color_danger,
            DriverState.DISTRACTED: ui.color_warning,
            DriverState.PHONE_DETECTED: ui.color_danger,
        }
        state_color = state_colors.get(self._state, ui.color_normal)

        # FPS indicator (top-left)
        fps_text = f"FPS: {self._current_fps:.1f}"
        cv2.putText(
            frame, fps_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, ui.font_scale, ui.color_info,
            ui.font_thickness, cv2.LINE_AA,
        )

        # State indicator (top-center) — with colored dot
        state_text = f"STATUS: {self._state.value}"
        text_size = cv2.getTextSize(
            state_text, cv2.FONT_HERSHEY_SIMPLEX, ui.font_scale, ui.font_thickness
        )[0]
        text_x = (w - text_size[0]) // 2
        cv2.circle(frame, (text_x - 15, 25), 8, state_color, -1)  # Status dot
        cv2.putText(
            frame, state_text, (text_x, 30),
            cv2.FONT_HERSHEY_SIMPLEX, ui.font_scale, ui.color_text,
            ui.font_thickness, cv2.LINE_AA,
        )

        # EAR value (top-right)
        ear_text = f"EAR: {face_result.get('ear', 0.0):.2f}"
        ear_text_size = cv2.getTextSize(
            ear_text, cv2.FONT_HERSHEY_SIMPLEX, ui.font_scale, ui.font_thickness
        )[0]
        cv2.putText(
            frame, ear_text, (w - ear_text_size[0] - 10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, ui.font_scale, ui.color_info,
            ui.font_thickness, cv2.LINE_AA,
        )

        # ── Bottom Info Bar (head pose angles) ──
        if face_result.get("face_detected"):
            yaw = face_result.get("yaw", 0.0)
            pitch = face_result.get("pitch", 0.0)
            roll = face_result.get("roll", 0.0)
            pose_text = f"Yaw: {yaw:.1f}   Pitch: {pitch:.1f}   Roll: {roll:.1f}"
            draw_text_with_bg(frame, pose_text, (10, h - 15), font_scale=0.5, alpha=0.6)

        # ── Warning Banner (full-width, flashing effect for urgency) ──
        if self._state != DriverState.NORMAL:
            # Use time-based blinking: visible for 700ms, hidden for 300ms.
            blink_on = (time.time() % 1.0) < 0.7

            if blink_on:
                banner_h = 50
                banner_y = ui.status_bar_height + 10

                overlay2 = frame.copy()
                cv2.rectangle(
                    overlay2, (20, banner_y), (w - 20, banner_y + banner_h),
                    state_color, -1,
                )
                cv2.addWeighted(overlay2, 0.6, frame, 0.4, 0, frame)

                warning_text = f"⚠  {self._state.value}  ⚠"
                tw = cv2.getTextSize(
                    warning_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
                )[0][0]
                cv2.putText(
                    frame, warning_text,
                    ((w - tw) // 2, banner_y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA,
                )

    # ───────────────────────────────────────────────────────────────────
    #  Shutdown
    # ───────────────────────────────────────────────────────────────────
    def shutdown(self) -> None:
        """Release all resources in reverse initialization order."""
        logger.info("Shutting down DMS subsystems...")

        self._alert_system.shutdown()
        self._face_analyzer.release()
        self._object_detector.release()
        self._camera.stop()

        cv2.destroyAllWindows()

        logger.info("=" * 60)
        logger.info("  Driver Monitoring System — Shutdown Complete")
        logger.info("=" * 60)


# ═══════════════════════════════════════════════════════════════════════════
#  Entry Point
# ═══════════════════════════════════════════════════════════════════════════
def main() -> None:
    """
    Application entry point.

    Creates an AppConfig (all defaults from config.py) and launches the
    monitoring loop. Override specific settings here if needed:

        config = AppConfig()
        config.ear.threshold = 0.19          # more sensitive
        config.yolo.inference_interval = 5   # less frequent YOLO
        app = DriverMonitoringApp(config)
        app.run()
    """
    config = AppConfig()
    app = DriverMonitoringApp(config)
    app.run()


if __name__ == "__main__":
    main()
