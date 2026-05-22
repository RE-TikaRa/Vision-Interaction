"""Face Mesh 拓扑提取与 PnP 姿态解算器"""

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

_MODEL_PATH = str(Path(__file__).parent.parent / "assets" / "models" / "face_landmarker.task")

# PnP 解算用的 3D 模型点（鼻尖、下巴、左眼角、右眼角、左嘴角、右嘴角）
_MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0),
], dtype=np.float64)

# 对应的 Face Mesh 关键点索引
_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]


@dataclass
class FaceResult:
    """面部追踪结果。"""
    detected: bool = False
    landmarks: list = field(default_factory=list)
    landmark_array: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    bbox: tuple = ()
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0


class FaceTracker:
    """封装 MediaPipe FaceLandmarker (Tasks API)。"""

    def __init__(self, model_path=None, min_detection_confidence=0.7,
                 min_tracking_confidence=0.5):
        if model_path is None:
            model_path = _MODEL_PATH

        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_face_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            num_faces=1,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def process(self, frame) -> FaceResult:
        """处理 BGR 帧，返回 FaceResult。"""
        h, w = frame.shape[:2]
        rgb = frame[:, :, ::-1]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self._landmarker.detect(mp_image)

        if not results.face_landmarks:
            return FaceResult()

        face_lm = results.face_landmarks[0]
        landmarks = []
        coords = np.zeros((len(face_lm), 3), dtype=np.float32)
        xs, ys = [], []

        for i, lm in enumerate(face_lm):
            landmarks.append((lm.x, lm.y, lm.z))
            coords[i] = [lm.x, lm.y, lm.z]
            xs.append(lm.x)
            ys.append(lm.y)

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

        roll, pitch, yaw = self._solve_pose(coords, w, h)

        return FaceResult(
            detected=True,
            landmarks=landmarks,
            landmark_array=coords,
            bbox=bbox,
            roll=roll,
            pitch=pitch,
            yaw=yaw,
        )

    def _solve_pose(self, coords, w, h):
        """使用 solvePnP 解算面部 3D 姿态角。"""
        image_points = np.array([
            (coords[idx][0] * w, coords[idx][1] * h)
            for idx in _LANDMARK_IDS
        ], dtype=np.float64)

        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        success, rvec, _ = cv2.solvePnP(
            _MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return 0.0, 0.0, 0.0

        rmat, _ = cv2.Rodrigues(rvec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        return float(angles[2]), float(angles[0]), float(angles[1])

    def close(self):
        self._landmarker.close()
