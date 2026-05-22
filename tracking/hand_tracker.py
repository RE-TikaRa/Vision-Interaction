"""21关键点高精追踪与物理参数坐标映射"""

import os
from dataclasses import dataclass, field
from pathlib import Path

import mediapipe as mp
import numpy as np

_MODEL_PATH = str(Path(__file__).parent.parent / "assets" / "models" / "hand_landmarker.task")


@dataclass
class HandResult:
    """手部追踪结果。"""
    detected: bool = False
    landmarks: list = field(default_factory=list)
    handedness: str = ""
    landmark_array: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    num_hands: int = 0
    all_landmark_arrays: list = field(default_factory=list)


class HandTracker:
    """封装 MediaPipe HandLandmarker (Tasks API)，提取 21 个关键点坐标。"""

    def __init__(self, model_path=None, num_hands=2,
                 min_detection_confidence=0.5,
                 min_tracking_confidence=0.4):
        if model_path is None:
            model_path = _MODEL_PATH

        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._frame_ts = 0

    def process(self, frame) -> HandResult:
        """处理 BGR 帧，返回 HandResult。"""
        rgb = frame[:, :, ::-1]  # BGR -> RGB
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._frame_ts += 33  # ~30fps 递增时间戳
        results = self._landmarker.detect_for_video(mp_image, self._frame_ts)

        if not results.hand_landmarks:
            return HandResult()

        # 收集所有手的关键点
        all_arrays = []
        for hand_lm in results.hand_landmarks:
            coords = np.zeros((21, 3), dtype=np.float32)
            for i, lm in enumerate(hand_lm):
                coords[i] = [lm.x, lm.y, lm.z]
            all_arrays.append(coords)

        # 主手（第一只）
        hand_lm = results.hand_landmarks[0]
        handedness = ""
        if results.handedness:
            handedness = results.handedness[0][0].category_name

        landmarks = [(lm.x, lm.y, lm.z) for lm in hand_lm]

        return HandResult(
            detected=True,
            landmarks=landmarks,
            handedness=handedness,
            landmark_array=all_arrays[0],
            num_hands=len(all_arrays),
            all_landmark_arrays=all_arrays,
        )

    def close(self):
        self._landmarker.close()
