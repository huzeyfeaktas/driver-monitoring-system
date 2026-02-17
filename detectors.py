"""
detectors.py — Detection Modules for the Driver Monitoring System (DMS)

Contains:
    • FaceAnalyzer   — MediaPipe Face Mesh: EAR drowsiness + SolvePnP head pose
    • ObjectDetector — YOLOv8: cell phone / cigarette detection

Design Rationale:
    Each detector is a self-contained class with a single `process(frame)` method
    that returns a structured result dict. This makes them testable in isolation
    and trivially swappable (e.g., swap MediaPipe for dlib, or YOLOv8 for YOLOv9).
"""

import cv2
import time
import logging
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import mediapipe as mp

from config import AppConfig
from utils import calculate_ear

logger = logging.getLogger("DMS.detectors")


# ═══════════════════════════════════════════════════════════════════════════
#  FaceAnalyzer — Drowsiness + Head Pose via MediaPipe Face Mesh
# ═══════════════════════════════════════════════════════════════════════════
class FaceAnalyzer:
    """
    Real-time face analysis using MediaPipe Face Mesh (468+ landmarks).

    Responsibilities:
        1. Drowsiness detection via Eye Aspect Ratio (EAR)
        2. Head pose estimation via cv2.solvePnP (yaw/pitch/roll)
        3. Visual feedback: eye contours + 3D head axes drawn on frame

    Why MediaPipe over dlib?
        • GPU-accelerated on supported hardware
        • 468 vs 68 landmarks → finer eye region for more accurate EAR
        • No external shape_predictor file required
        • Built-in iris refinement (refine_landmarks=True)

    Thread safety:
        NOT thread-safe by design — call process() only from the main loop.
        MediaPipe's internal TFLite interpreter doesn't support concurrent access.
    """

    def __init__(self, config: AppConfig) -> None:
        self._ear_cfg = config.ear
        self._pose_cfg = config.head_pose
        self._ui_cfg = config.ui

        # Initialize MediaPipe Face Mesh.
        # `refine_landmarks=True` adds 10 extra iris landmarks for precision.
        # `max_num_faces=1` because we only care about the driver.
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # --- Drowsiness state ---
        self._ear_counter: int = 0         # Consecutive low-EAR frame count
        self._is_drowsy: bool = False

        # --- Head pose state ---
        self._distraction_start: Optional[float] = None
        self._is_distracted: bool = False

        # Pre-compute the 3D model points as a numpy array (done once, not per frame).
        self._model_points = np.array(
            self._pose_cfg.model_points_3d, dtype=np.float64
        )

        logger.info("FaceAnalyzer initialized (MediaPipe Face Mesh).")

    def process(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Run full face analysis on a single BGR frame.

        Returns a dict with:
            - "face_detected" : bool
            - "ear"           : float  (average EAR of both eyes)
            - "is_drowsy"     : bool
            - "yaw"           : float  (degrees)
            - "pitch"         : float  (degrees)
            - "roll"          : float  (degrees)
            - "is_distracted" : bool
            - "frame"         : np.ndarray  (annotated frame)
        """
        result: Dict[str, Any] = {
            "face_detected": False,
            "ear": 0.0,
            "is_drowsy": False,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "is_distracted": False,
            "frame": frame,
        }

        h, w = frame.shape[:2]

        # MediaPipe expects RGB input; OpenCV captures BGR.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # `writeable=False` is a performance hint that lets MediaPipe avoid
        # copying the buffer internally.
        rgb_frame.flags.writeable = False
        mp_results = self._face_mesh.process(rgb_frame)
        rgb_frame.flags.writeable = True

        if not mp_results.multi_face_landmarks:
            # No face detected — reset drowsiness counter to avoid false
            # positives when the driver returns.
            self._ear_counter = 0
            self._distraction_start = None
            return result

        # We only use the first (and only) detected face.
        face_landmarks = mp_results.multi_face_landmarks[0]
        result["face_detected"] = True

        # Convert normalized landmarks to pixel coordinates once.
        # This avoids repeated multiplication inside each sub-analysis.
        landmarks_px = np.array(
            [(lm.x * w, lm.y * h) for lm in face_landmarks.landmark],
            dtype=np.float64,
        )
        landmarks_3d = np.array(
            [(lm.x * w, lm.y * h, lm.z * w) for lm in face_landmarks.landmark],
            dtype=np.float64,
        )

        # --- EAR Drowsiness Detection ---
        ear = self._compute_ear(landmarks_px, frame)
        result["ear"] = ear
        result["is_drowsy"] = self._is_drowsy

        # --- Head Pose Estimation ---
        yaw, pitch, roll = self._compute_head_pose(landmarks_px, frame, h, w)
        result["yaw"] = yaw
        result["pitch"] = pitch
        result["roll"] = roll
        result["is_distracted"] = self._is_distracted

        result["frame"] = frame
        return result

    # ───────────────────────────────────────────────────────────────────
    #  EAR Drowsiness Detection
    # ───────────────────────────────────────────────────────────────────
    def _compute_ear(self, landmarks: np.ndarray, frame: np.ndarray) -> float:
        """
        Compute average EAR for both eyes and update drowsiness state.

        Strategy:
            We average the left and right eye EAR to reduce noise from
            asymmetric blinks or head tilt. If the averaged EAR stays below
            the threshold for `consec_frames` consecutive frames, we flag
            the driver as drowsy.
        """
        left_eye = landmarks[list(self._ear_cfg.left_eye_indices)]
        right_eye = landmarks[list(self._ear_cfg.right_eye_indices)]

        left_ear = calculate_ear(left_eye)
        right_ear = calculate_ear(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0

        # Update consecutive frame counter.
        if avg_ear < self._ear_cfg.threshold:
            self._ear_counter += 1
        else:
            self._ear_counter = 0
            self._is_drowsy = False

        # Trigger drowsiness if sustained below threshold.
        if self._ear_counter >= self._ear_cfg.consec_frames:
            self._is_drowsy = True

        # --- Visualization: Draw eye contours ---
        eye_color = self._ui_cfg.color_danger if self._is_drowsy else self._ui_cfg.color_normal
        self._draw_eye_contour(frame, left_eye, eye_color)
        self._draw_eye_contour(frame, right_eye, eye_color)

        return avg_ear

    @staticmethod
    def _draw_eye_contour(
        frame: np.ndarray,
        eye_points: np.ndarray,
        color: Tuple[int, int, int],
    ) -> None:
        """Draw a polygon around the 6 eye landmarks for visual feedback."""
        pts = eye_points.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)

    # ───────────────────────────────────────────────────────────────────
    #  Head Pose Estimation via SolvePnP
    # ───────────────────────────────────────────────────────────────────
    def _compute_head_pose(
        self,
        landmarks: np.ndarray,
        frame: np.ndarray,
        h: int,
        w: int,
    ) -> Tuple[float, float, float]:
        """
        Estimate head orientation (yaw, pitch, roll) using Perspective-n-Point.

        How it works:
            1. We define 6 canonical 3D face points (nose, chin, eye corners,
               mouth corners) in an arbitrary coordinate system.
            2. We extract the corresponding 2D pixel locations from Face Mesh.
            3. cv2.solvePnP finds the rotation & translation that maps 3D → 2D,
               giving us the head's orientation relative to the camera.

        Why SolvePnP over a learned regressor?
            • Model-free: works across ethnicities and face shapes without training
            • Interpretable: outputs actual angles in degrees
            • Zero overhead: the heavy lifting is in Face Mesh, PnP is near-instant
        """
        # Extract the 2D projections of our chosen 3D points.
        image_points = landmarks[list(self._pose_cfg.landmark_indices)].astype(np.float64)

        # Camera intrinsic matrix — approximated from frame dimensions.
        # focal_length ≈ frame width is a reasonable default for webcams
        # with ~60° horizontal FOV.
        focal_length = w
        center = (w / 2.0, h / 2.0)
        camera_matrix = np.array([
            [focal_length, 0,            center[0]],
            [0,            focal_length, center[1]],
            [0,            0,            1.0       ],
        ], dtype=np.float64)

        # Assume zero lens distortion (reasonable for most webcams).
        dist_coeffs = np.zeros((4, 1))

        # Solve for rotation and translation vectors.
        success, rotation_vec, translation_vec = cv2.solvePnP(
            self._model_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return 0.0, 0.0, 0.0

        # Convert rotation vector to rotation matrix, then to Euler angles.
        rotation_mat, _ = cv2.Rodrigues(rotation_vec)
        pose_mat = cv2.hconcat([rotation_mat, translation_vec])

        # Decompose the projection matrix to get Euler angles.
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(
            np.vstack([pose_mat, [0, 0, 0, 1]])[:3]
        )

        pitch = float(euler_angles[0, 0])
        yaw = float(euler_angles[1, 0])
        roll = float(euler_angles[2, 0])

        # --- Distraction logic ---
        is_looking_away = (
            abs(yaw) > self._pose_cfg.yaw_threshold
            or abs(pitch) > self._pose_cfg.pitch_threshold
        )

        if is_looking_away:
            if self._distraction_start is None:
                self._distraction_start = time.time()
            elif time.time() - self._distraction_start > self._pose_cfg.distraction_time_threshold:
                self._is_distracted = True
        else:
            self._distraction_start = None
            self._is_distracted = False

        # --- Visualization: Draw 3D axes on nose tip ---
        self._draw_head_axes(frame, rotation_vec, translation_vec, camera_matrix, dist_coeffs, image_points[0])

        return yaw, pitch, roll

    @staticmethod
    def _draw_head_axes(
        frame: np.ndarray,
        rvec: np.ndarray,
        tvec: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        nose_tip_2d: np.ndarray,
    ) -> None:
        """
        Draw RGB axes (X=red, Y=green, Z=blue) emanating from the nose tip.

        This gives an intuitive visual of head orientation:
            • Red  (X) → points right relative to the face
            • Green (Y) → points down relative to the face
            • Blue  (Z) → points forward (out of the face)
        """
        axis_length = 50.0
        axis_points_3d = np.array([
            [axis_length, 0, 0],    # X-axis
            [0, axis_length, 0],    # Y-axis
            [0, 0, axis_length],    # Z-axis
        ], dtype=np.float64)

        projected, _ = cv2.projectPoints(
            axis_points_3d, rvec, tvec, camera_matrix, dist_coeffs
        )

        origin = tuple(nose_tip_2d.astype(int))

        # X-axis (Red)
        cv2.line(frame, origin, tuple(projected[0].ravel().astype(int)), (0, 0, 255), 2)
        # Y-axis (Green)
        cv2.line(frame, origin, tuple(projected[1].ravel().astype(int)), (0, 255, 0), 2)
        # Z-axis (Blue)
        cv2.line(frame, origin, tuple(projected[2].ravel().astype(int)), (255, 0, 0), 2)

    def release(self) -> None:
        """Release MediaPipe resources."""
        self._face_mesh.close()
        logger.info("FaceAnalyzer released.")


# ═══════════════════════════════════════════════════════════════════════════
#  ObjectDetector — YOLOv8 Distraction Object Detection
# ═══════════════════════════════════════════════════════════════════════════
class ObjectDetector:
    """
    YOLOv8-based object detector for driver distraction items.

    Detects:
        • Cell phone (COCO class 67)
        • Cigarette placeholder — 'toothbrush' (COCO class 79)

    Performance strategy:
        Inference is run every N frames (`inference_interval`) rather than
        every frame. Between inferences, the last detection results are
        reused. This is acceptable because:
            1. Objects like phones don't appear/disappear in a single frame.
            2. YOLOv8n inference on CPU takes ~40-80 ms — running every frame
               would halve the effective FPS.
            3. At interval=3 and 30 FPS, we still get ~10 detections/second.

    Extending to custom classes (e.g., cigarette):
        1. Annotate a dataset of ~500+ images using Roboflow or CVAT.
        2. Export in YOLO format (images/ + labels/ + data.yaml).
        3. Fine-tune:
               yolo train model=yolov8n.pt data=cigarette.yaml epochs=50 imgsz=640
        4. Update `config.yolo.model_path` to point to `runs/detect/train/weights/best.pt`.
        5. Add the new class ID to `config.yolo.target_classes`.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config.yolo
        self._ui_cfg = config.ui
        self._frame_count: int = 0
        self._last_detections: List[Dict[str, Any]] = []
        self._model = None

        self._load_model()

    def _load_model(self) -> None:
        """
        Load the YOLOv8 model.

        Wrapped in try/except because model download may fail on first run
        (no internet, firewall, etc.). The system degrades gracefully to
        face-analysis-only mode.
        """
        try:
            from ultralytics import YOLO
            self._model = YOLO(self._config.model_path)
            logger.info(f"YOLOv8 model loaded: {self._config.model_path}")
        except Exception as e:
            logger.error(
                f"Failed to load YOLOv8 model '{self._config.model_path}': {e}. "
                "Object detection will be disabled."
            )
            self._model = None

    def process(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Run object detection (or reuse cached results based on interval).

        Returns:
            {
                "detections": [
                    {"class_id": int, "label": str, "confidence": float, "bbox": (x1,y1,x2,y2)},
                    ...
                ],
                "phone_detected": bool,
                "frame": np.ndarray  (annotated)
            }
        """
        result: Dict[str, Any] = {
            "detections": [],
            "phone_detected": False,
            "frame": frame,
        }

        if self._model is None:
            return result

        self._frame_count += 1

        # Only run inference every N frames to save compute.
        if self._frame_count % self._config.inference_interval == 0:
            self._last_detections = self._run_inference(frame)

        result["detections"] = self._last_detections

        # Check if any of the cached detections include a phone.
        for det in self._last_detections:
            if det["class_id"] == 67:  # cell phone
                result["phone_detected"] = True
                break

        # Draw bounding boxes for all active detections.
        self._draw_detections(frame, self._last_detections)
        result["frame"] = frame

        return result

    def _run_inference(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Execute YOLOv8 inference on a single frame.

        We use `verbose=False` to suppress per-frame console output from
        ultralytics, which would pollute our structured logging.
        """
        detections: List[Dict[str, Any]] = []

        try:
            # `stream=False` returns a list; we take the first (only) element.
            results = self._model(frame, verbose=False, conf=self._config.confidence_threshold)

            for r in results:
                boxes = r.boxes
                if boxes is None:
                    continue

                for box in boxes:
                    class_id = int(box.cls[0])

                    # Filter: only keep target classes (phone, cigarette placeholder).
                    if class_id not in self._config.target_classes:
                        continue

                    confidence = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    label = self._config.class_labels.get(class_id, f"Class {class_id}")

                    detections.append({
                        "class_id": class_id,
                        "label": label,
                        "confidence": confidence,
                        "bbox": (x1, y1, x2, y2),
                    })

        except Exception as e:
            logger.error(f"YOLOv8 inference error: {e}")

        return detections

    def _draw_detections(
        self, frame: np.ndarray, detections: List[Dict[str, Any]]
    ) -> None:
        """Draw bounding boxes and labels for detected objects."""
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"{det['label']} {det['confidence']:.0%}"
            color = self._ui_cfg.color_danger

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label background
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
            cv2.putText(
                frame, label, (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
            )

    def release(self) -> None:
        """Release model resources."""
        self._model = None
        logger.info("ObjectDetector released.")
