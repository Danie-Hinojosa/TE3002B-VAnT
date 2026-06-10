"""MediaPipe Tasks API (PoseLandmarker) wrapper.

This build of mediapipe (0.10.35) only ships the Tasks API — the legacy mp.solutions.pose
was removed. PoseDetector hides the Tasks boilerplate and returns the primary person's
landmark list in a form pose_features.PoseFeatureExtractor can consume directly: a list
indexable by landmark id, each item exposing .x, .y (normalized [0,1]) and .visibility.

Model file: models/pose_landmarker_lite.task (download once; see README).
"""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from config import MP_MIN_DET_CONF, MP_MIN_TRK_CONF, POINT_VIS_MIN, TORSO_LANDMARKS
from pose_features import arm_point_dir

MODEL_PATH = Path(__file__).parent / "models" / "pose_landmarker_lite.task"

# torso connections for HUD drawing: shoulders, hips, sides
_TORSO_EDGES = [(11, 12), (23, 24), (11, 23), (12, 24)]
# arms for the pointing-gesture HUD: (shoulder, elbow, wrist)
_ARMS = [(11, 13, 15), (12, 14, 16)]


class PoseDetector:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Missing {MODEL_PATH}. Download with:\n"
                "  curl -sL -o models/pose_landmarker_lite.task "
                "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
            )
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=MP_MIN_DET_CONF,
            min_tracking_confidence=MP_MIN_TRK_CONF,
        )
        self._lm = vision.PoseLandmarker.create_from_options(opts)
        self._last_ts = -1

    def process(self, frame_bgr, t_ms: int):
        """Return the primary person's landmark list, or None. VIDEO mode needs increasing ts."""
        ts = max(self._last_ts + 1, int(t_ms))
        self._last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._lm.detect_for_video(mp_img, ts)
        if not result.pose_landmarks:
            return None
        return result.pose_landmarks[0]  # list of 33 NormalizedLandmark (.x,.y,.z,.visibility)

    def close(self):
        self._lm.close()


def draw_pose(frame, landmarks, img_w, img_h):
    """Draw the torso quad + landmark dots on a BGR frame (replaces legacy drawing_utils)."""
    if landmarks is None:
        return
    def px(i):
        return int(landmarks[i].x * img_w), int(landmarks[i].y * img_h)
    for a, b in _TORSO_EDGES:
        cv2.line(frame, px(a), px(b), (0, 200, 0), 2)
    for i in TORSO_LANDMARKS:
        cv2.circle(frame, px(i), 5, (0, 255, 0), -1)
    # Arms (pointing-gesture HUD), using the SAME per-arm test the controller uses:
    #   - POINTING arm  → bright yellow, thick, "PT" label  (this one drives the strafe)
    #   - resting arm   → dim gray, thin                    (tracked but IGNORED by control)
    #   - wrist too unconfident for the gesture → red dot with the visibility value
    sx = (landmarks[11].x - landmarks[12].x) * img_w
    sy = (landmarks[11].y - landmarks[12].y) * img_h
    span = (sx * sx + sy * sy) ** 0.5
    sh_y = (landmarks[11].y + landmarks[12].y) / 2 * img_h
    hip_y = (landmarks[23].y + landmarks[24].y) / 2 * img_h
    torso_h = abs(sh_y - hip_y) + 1e-6
    for sh, el, wr in _ARMS:
        d = arm_point_dir(landmarks, sh, wr, span, torso_h)
        v = landmarks[wr].visibility
        if d != 0:
            col, thick = (0, 255, 255), 3      # pointing: bright yellow
        elif v < POINT_VIS_MIN:
            col, thick = (0, 0, 255), 1        # wrist not confident enough for the gesture
        else:
            col, thick = (110, 110, 110), 1    # resting arm: tracked but ignored
        cv2.line(frame, px(sh), px(el), col, thick)
        cv2.line(frame, px(el), px(wr), col, thick)
        p = px(wr)
        cv2.circle(frame, p, 7 if d != 0 else 4, col, -1)
        label = "PT" if d != 0 else f"{v:.2f}"
        cv2.putText(frame, label, (p[0] + 8, p[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 if d != 0 else 0.45, col, 2 if d != 0 else 1)
