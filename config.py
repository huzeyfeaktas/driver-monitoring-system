"""
config.py — Centralized Configuration for the Driver Monitoring System (DMS)

Architecture Decision:
    Using Python dataclasses instead of YAML to keep the project dependency-light
    while still achieving full separation of concerns. Every tunable parameter lives
    here — nothing is hardcoded in the detection or rendering code.

    For production, these values would typically be loaded from a YAML/JSON file
    or environment variables. The dataclass approach gives us type-safety, default
    values, and IDE autocompletion out of the box.
"""

from dataclasses import dataclass, field
from typing import List, Tuple
import os


# ---------------------------------------------------------------------------
#  Camera Configuration
# ---------------------------------------------------------------------------
@dataclass
class CameraConfig:
    """Settings for the threaded video capture pipeline."""

    # Camera device index (0 = default webcam, 1 = external, etc.)
    device_index: int = 0

    # Requested capture resolution — the actual resolution depends on driver
    # support. We request 720p as a sweet-spot between quality and latency.
    width: int = 1280
    height: int = 720

    # Target FPS cap for the capture thread. Higher values consume more CPU
    # but reduce motion blur; 30 is a practical real-time compromise.
    target_fps: int = 30


# ---------------------------------------------------------------------------
#  Eye Aspect Ratio (EAR) — Drowsiness Detection
# ---------------------------------------------------------------------------
@dataclass
class EARConfig:
    """
    Thresholds for Eye Aspect Ratio based drowsiness detection.

    The EAR formula (Soukupová & Čech, 2016) produces a scalar ≈ 0.25–0.30
    for open eyes and drops to ≈ 0.05 when fully closed. A threshold of 0.21
    works well under normal lighting conditions.
    """

    # EAR value below which eyes are considered "closed"
    threshold: float = 0.21

    # How many *consecutive* frames the EAR must stay below threshold before
    # we raise a drowsiness alert. At 30 FPS, 45 frames ≈ 1.5 seconds.
    consec_frames: int = 45

    # MediaPipe Face Mesh landmark indices for left and right eyes.
    # These follow the canonical 468-point topology.
    # Reference: https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
    left_eye_indices: Tuple[int, ...] = (362, 385, 387, 263, 373, 380)
    right_eye_indices: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)


# ---------------------------------------------------------------------------
#  Head Pose Estimation — Distraction Detection
# ---------------------------------------------------------------------------
@dataclass
class HeadPoseConfig:
    """
    Angular limits for head pose distraction detection.

    We use cv2.solvePnP with 6 canonical 3D face points to estimate
    yaw/pitch/roll. If the driver looks away beyond these angles for
    longer than `distraction_time_threshold`, an alert fires.
    """

    # Maximum allowed yaw (left-right) deviation in degrees.
    # Beyond this, the driver is considered "looking away."
    yaw_threshold: float = 30.0

    # Maximum allowed pitch (up-down) deviation in degrees.
    # Looking down (e.g., at phone) triggers distraction.
    pitch_threshold: float = 25.0

    # Duration (seconds) the head must stay outside limits to trigger alert.
    distraction_time_threshold: float = 2.0

    # 3D model points for a generic face (nose tip, chin, left/right eye
    # corners, left/right mouth corners). Units are arbitrary but consistent.
    model_points_3d: Tuple[Tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.0),           # Nose tip
        (0.0, -330.0, -65.0),      # Chin
        (-225.0, 170.0, -135.0),   # Left eye left corner
        (225.0, 170.0, -135.0),    # Right eye right corner
        (-150.0, -150.0, -125.0),  # Left mouth corner
        (150.0, -150.0, -125.0),   # Right mouth corner
    )

    # Corresponding MediaPipe Face Mesh landmark indices for the 3D points.
    landmark_indices: Tuple[int, ...] = (1, 152, 263, 33, 287, 57)


# ---------------------------------------------------------------------------
#  YOLOv8 Object Detection
# ---------------------------------------------------------------------------
@dataclass
class YOLOConfig:
    """
    Configuration for YOLOv8-based distraction object detection.

    We use YOLOv8 Nano (`yolov8n.pt`) for minimal latency on CPU.
    Inference is run every `inference_interval` frames to reduce load.
    """

    # Path to the YOLOv8 weights file. `yolov8n.pt` will be auto-downloaded
    # by the ultralytics library on first run if not present locally.
    model_path: str = "yolov8n.pt"

    # Minimum confidence score to accept a detection.
    confidence_threshold: float = 0.45

    # COCO class IDs to look for:
    #   67 = 'cell phone'
    #   79 = 'toothbrush' (used as a placeholder for 'cigarette')
    #
    # NOTE: To detect actual cigarettes, you would:
    #   1. Collect/annotate a cigarette dataset (e.g., via Roboflow).
    #   2. Fine-tune YOLOv8 with:  `yolo train data=cigarette.yaml model=yolov8n.pt epochs=50`
    #   3. Replace model_path with your custom weights and update target_classes.
    target_classes: List[int] = field(default_factory=lambda: [67, 79])

    # Human-readable labels for the target classes (same order as above).
    class_labels: dict = field(default_factory=lambda: {
        67: "Cell Phone",
        79: "Cigarette (placeholder)",
    })

    # Run YOLO inference every N frames to save CPU/GPU cycles.
    # At 30 FPS, 3 means ~10 inferences/sec — a good latency/cost trade-off.
    inference_interval: int = 3


# ---------------------------------------------------------------------------
#  Alert System
# ---------------------------------------------------------------------------
@dataclass
class AlertConfig:
    """Settings for the audio alert subsystem."""

    # Path to the alert WAV file. If the file doesn't exist, the AlertSystem
    # will generate a default sine-wave beep at startup.
    sound_file: str = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "assets", "alert.wav"
    )

    # Cooldown (seconds) between consecutive alert sounds.
    # Prevents annoying rapid-fire beeping while still being noticeable.
    cooldown_seconds: float = 3.0

    # Master volume (0.0 – 1.0) for pygame mixer.
    volume: float = 0.8


# ---------------------------------------------------------------------------
#  UI / HUD Overlay
# ---------------------------------------------------------------------------
@dataclass
class UIConfig:
    """Visual overlay settings for the monitoring dashboard."""

    # Color palette (BGR format for OpenCV)
    color_normal: Tuple[int, int, int] = (0, 200, 0)       # Green
    color_warning: Tuple[int, int, int] = (0, 165, 255)    # Orange
    color_danger: Tuple[int, int, int] = (0, 0, 255)       # Red
    color_info: Tuple[int, int, int] = (255, 200, 0)       # Cyan-ish
    color_text: Tuple[int, int, int] = (255, 255, 255)     # White
    color_bg: Tuple[int, int, int] = (30, 30, 30)          # Dark gray

    # Font settings
    font_scale: float = 0.6
    font_thickness: int = 2

    # Status bar height in pixels
    status_bar_height: int = 45


# ---------------------------------------------------------------------------
#  Master Application Config
# ---------------------------------------------------------------------------
@dataclass
class AppConfig:
    """
    Top-level configuration that aggregates all sub-configs.

    Usage:
        cfg = AppConfig()
        print(cfg.ear.threshold)   # 0.21
        print(cfg.yolo.model_path) # 'yolov8n.pt'
    """

    camera: CameraConfig = field(default_factory=CameraConfig)
    ear: EARConfig = field(default_factory=EARConfig)
    head_pose: HeadPoseConfig = field(default_factory=HeadPoseConfig)
    yolo: YOLOConfig = field(default_factory=YOLOConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    ui: UIConfig = field(default_factory=UIConfig)


# Quick smoke test when running this file directly
if __name__ == "__main__":
    cfg = AppConfig()
    print("=== DMS Configuration ===")
    print(f"Camera    : {cfg.camera.width}x{cfg.camera.height} @ {cfg.camera.target_fps} FPS")
    print(f"EAR       : threshold={cfg.ear.threshold}, frames={cfg.ear.consec_frames}")
    print(f"Head Pose : yaw_limit={cfg.head_pose.yaw_threshold}°, pitch_limit={cfg.head_pose.pitch_threshold}°")
    print(f"YOLO      : model={cfg.yolo.model_path}, interval={cfg.yolo.inference_interval}")
    print(f"Alert     : cooldown={cfg.alert.cooldown_seconds}s, volume={cfg.alert.volume}")
    print("Configuration loaded successfully ✓")
