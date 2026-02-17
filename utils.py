"""
utils.py — Utility Classes for the Driver Monitoring System (DMS)

Contains:
    • CameraStream  — Threaded, non-blocking video capture
    • AlertSystem    — Non-blocking audio alerts with cooldown
    • Helper funcs   — EAR calculation, HUD text drawing, WAV generation

Design Rationale:
    Separating I/O-bound operations (camera read, audio playback) into their
    own threads prevents the main detection loop from stalling. This is the
    single most impactful optimization for real-time CV pipelines.
"""

import cv2
import time
import wave
import struct
import math
import os
import threading
import logging
from typing import Optional, Tuple

import numpy as np
import pygame
from scipy.spatial import distance as dist

from config import AppConfig

# Module-level logger — avoids print() pollution and enables log-level filtering.
logger = logging.getLogger("DMS.utils")


# ═══════════════════════════════════════════════════════════════════════════
#  CameraStream — Threaded Video Capture
# ═══════════════════════════════════════════════════════════════════════════
class CameraStream:
    """
    High-performance, threaded camera capture.

    Why threading?
        cv2.VideoCapture.read() is a blocking I/O call that waits for the
        next frame from the USB/CSI driver. On most webcams this takes
        30–50 ms. By reading in a daemon thread, the main loop always has
        the *latest* frame available instantly, keeping detection latency
        at its theoretical minimum.

    Usage:
        cam = CameraStream(config)
        cam.start()
        frame = cam.read()      # Always returns immediately
        cam.stop()

    Thread safety:
        Frame access is guarded by a threading.Lock to prevent torn reads
        (reading a partially-written numpy array).
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config.camera
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "CameraStream":
        """Open the camera device and launch the capture thread."""
        logger.info(
            f"Opening camera {self._config.device_index} "
            f"({self._config.width}x{self._config.height})"
        )

        self._cap = cv2.VideoCapture(self._config.device_index)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera device {self._config.device_index}. "
                "Check that a webcam is connected and not in use by another app."
            )

        # Set requested resolution and FPS.
        # NOTE: Not all drivers respect these; the actual resolution may differ.
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)
        self._cap.set(cv2.CAP_PROP_FPS, self._config.target_fps)

        # Reduce internal buffer size to 1 so we always get the freshest frame.
        # Without this, OpenCV may queue up old frames and add latency.
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._running = True
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

        # Wait briefly for the first frame to be captured.
        time.sleep(0.5)
        logger.info("Camera stream started successfully.")
        return self

    def _update(self) -> None:
        """
        Continuously grab frames in a background thread.

        This is the hot loop — it runs as fast as the camera driver delivers
        frames. We only keep the latest frame (no queue) because for real-time
        monitoring, stale frames are worse than dropped frames.
        """
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                break

            ret, frame = self._cap.read()
            if not ret:
                logger.warning("Failed to read frame from camera.")
                continue

            with self._lock:
                self._frame = frame

    def read(self) -> Optional[np.ndarray]:
        """
        Return the most recent frame (thread-safe copy).

        Returns None if no frame has been captured yet.
        We return a copy to prevent the detection pipeline from mutating
        the buffer while the capture thread is writing to it.
        """
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def stop(self) -> None:
        """Gracefully shut down the capture thread and release hardware."""
        logger.info("Stopping camera stream...")
        self._running = False

        if self._thread is not None:
            self._thread.join(timeout=2.0)

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        logger.info("Camera stream stopped.")

    @property
    def is_running(self) -> bool:
        return self._running

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False


# ═══════════════════════════════════════════════════════════════════════════
#  AlertSystem — Non-blocking Audio Alerts with Cooldown
# ═══════════════════════════════════════════════════════════════════════════
class AlertSystem:
    """
    Thread-safe audio alert manager with cooldown.

    Why pygame.mixer?
        It's lightweight, cross-platform, and doesn't require a full GUI.
        Using it in a background thread ensures alert playback never blocks
        the frame processing loop — even a 20 ms stall is visible as a
        frame drop at 30 FPS.

    Cooldown mechanism:
        After playing an alert, the system ignores trigger requests for
        `cooldown_seconds`. This prevents the alarm from stuttering when
        the detection fluctuates around the threshold boundary (common with
        noisy EAR values).
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config.alert
        self._lock = threading.Lock()
        self._last_played: float = 0.0
        self._initialized = False

        self._ensure_sound_file()
        self._init_mixer()

    def _ensure_sound_file(self) -> None:
        """
        Generate a default alert WAV if no sound file exists.

        This removes the hard dependency on an external audio asset,
        making the project fully self-contained and runnable out of the box.
        """
        if os.path.exists(self._config.sound_file):
            return

        logger.info(f"Alert sound not found at '{self._config.sound_file}'. Generating default beep...")
        os.makedirs(os.path.dirname(self._config.sound_file), exist_ok=True)

        # Generate a 0.5-second 880 Hz sine wave (A5 note) at 44100 Hz sample rate.
        sample_rate = 44100
        duration = 0.5
        frequency = 880.0
        n_samples = int(sample_rate * duration)

        with wave.open(self._config.sound_file, "w") as wav_file:
            wav_file.setnchannels(1)           # Mono
            wav_file.setsampwidth(2)            # 16-bit
            wav_file.setframerate(sample_rate)

            for i in range(n_samples):
                # Apply a fade-in/out envelope to avoid click artifacts.
                t = i / sample_rate
                envelope = min(t / 0.01, 1.0) * min((duration - t) / 0.01, 1.0)
                sample = int(32767 * envelope * math.sin(2 * math.pi * frequency * t))
                wav_file.writeframes(struct.pack("<h", sample))

        logger.info(f"Default alert sound generated at '{self._config.sound_file}'.")

    def _init_mixer(self) -> None:
        """Initialize pygame mixer for audio playback."""
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
            pygame.mixer.music.set_volume(self._config.volume)
            self._initialized = True
            logger.info("Audio alert system initialized.")
        except pygame.error as e:
            logger.error(f"Failed to initialize audio mixer: {e}. Alerts will be visual-only.")
            self._initialized = False

    def trigger(self) -> None:
        """
        Play alert sound if cooldown has elapsed (non-blocking).

        Spawns a short-lived thread for playback so the caller returns
        immediately. The cooldown check is atomic under a lock.
        """
        if not self._initialized:
            return

        with self._lock:
            now = time.time()
            if now - self._last_played < self._config.cooldown_seconds:
                return  # Still in cooldown — skip
            self._last_played = now

        # Fire-and-forget playback thread.
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self) -> None:
        """Load and play the alert sound file."""
        try:
            pygame.mixer.music.load(self._config.sound_file)
            pygame.mixer.music.play()
        except pygame.error as e:
            logger.error(f"Failed to play alert sound: {e}")

    def shutdown(self) -> None:
        """Clean up pygame mixer resources."""
        if self._initialized:
            pygame.mixer.quit()
            self._initialized = False
            logger.info("Audio alert system shut down.")


# ═══════════════════════════════════════════════════════════════════════════
#  Helper Functions
# ═══════════════════════════════════════════════════════════════════════════

def calculate_ear(eye_landmarks: np.ndarray) -> float:
    """
    Calculate the Eye Aspect Ratio (EAR) for a single eye.

    The EAR formula (Soukupová & Čech, 2016):

        EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)

    Where p1..p6 are the six eye landmarks in order:
        p1 = outer corner, p2 = upper-outer, p3 = upper-inner,
        p4 = inner corner, p5 = lower-inner, p6 = lower-outer.

    Returns a scalar ~0.25–0.30 for open eyes and ~0.05 for closed eyes.

    Args:
        eye_landmarks: ndarray of shape (6, 2) containing (x, y) coordinates
                       of the six eye landmarks.

    Returns:
        Eye Aspect Ratio as a float.
    """
    # Vertical distances (two pairs for robustness against landmark jitter)
    vertical_1 = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    vertical_2 = dist.euclidean(eye_landmarks[2], eye_landmarks[4])

    # Horizontal distance (single pair — the eye width)
    horizontal = dist.euclidean(eye_landmarks[0], eye_landmarks[3])

    # Guard against division by zero (e.g., if face mesh returns degenerate landmarks)
    if horizontal == 0:
        return 0.0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear


def draw_text_with_bg(
    frame: np.ndarray,
    text: str,
    position: Tuple[int, int],
    font_scale: float = 0.6,
    color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (30, 30, 30),
    thickness: int = 2,
    padding: int = 8,
    alpha: float = 0.7,
) -> None:
    """
    Draw text with a semi-transparent background rectangle.

    This produces a "modern HUD" look rather than bare text directly on the
    video frame, which is hard to read against variable backgrounds.

    Args:
        frame:      Image to draw on (modified in-place).
        text:       String to render.
        position:   (x, y) of the text baseline origin.
        font_scale: OpenCV font scale factor.
        color:      Text color in BGR.
        bg_color:   Background rectangle color in BGR.
        thickness:  Text stroke thickness.
        padding:    Pixels of padding around the text.
        alpha:      Background opacity (0.0 = transparent, 1.0 = opaque).
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x, y = position
    x1, y1 = x - padding, y - text_h - padding
    x2, y2 = x + text_w + padding, y + baseline + padding

    # Clamp to frame boundaries to prevent drawing outside the buffer.
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    # Alpha-blended background rectangle for the "glass" effect.
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # Draw the text on top.
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
