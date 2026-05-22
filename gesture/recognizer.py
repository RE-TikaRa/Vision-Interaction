"""手势空间几何特征矢量计算"""

import numpy as np


class GestureRecognizer:
    """基于手部关键点几何关系识别手势。"""

    # 手指尖和对应的 PIP 关节索引
    FINGER_TIPS = [8, 12, 16, 20]  # 食指、中指、无名指、小指
    FINGER_PIPS = [6, 10, 14, 18]
    THUMB_TIP = 4
    THUMB_IP = 3

    def recognize(self, landmark_array: np.ndarray) -> str:
        """
        根据 21 个关键点坐标识别手势。
        返回: DRAWING, MENU, CLEAR, FREEZE, NONE
        """
        if landmark_array.shape[0] < 21:
            return "NONE"

        fingers_up = self._count_fingers_up(landmark_array)
        thumb_up = self._is_thumb_up(landmark_array)

        # 五指张开 -> CLEAR
        if fingers_up == 4 and thumb_up:
            return "CLEAR"

        # 握拳 -> FREEZE
        if fingers_up == 0 and not thumb_up:
            return "FREEZE"

        # 捏合（拇指与食指距离近）-> DRAWING
        if self._is_pinching(landmark_array):
            return "DRAWING"

        # 剪刀手（食指+中指伸出）-> MENU
        if (fingers_up == 2
                and self._is_finger_up(landmark_array, 0)
                and self._is_finger_up(landmark_array, 1)):
            return "MENU"

        return "NONE"

    def _count_fingers_up(self, lm: np.ndarray) -> int:
        """统计伸出的手指数量（不含拇指）。"""
        count = 0
        for i in range(4):
            if self._is_finger_up(lm, i):
                count += 1
        return count

    def _is_finger_up(self, lm: np.ndarray, finger_idx: int) -> bool:
        """判断指定手指是否伸出（tip 高于 pip）。"""
        tip = self.FINGER_TIPS[finger_idx]
        pip = self.FINGER_PIPS[finger_idx]
        return lm[tip][1] < lm[pip][1]

    def _is_thumb_up(self, lm: np.ndarray) -> bool:
        """判断拇指是否伸出（tip 远离手掌中心）。"""
        thumb_tip = lm[self.THUMB_TIP]
        thumb_ip = lm[self.THUMB_IP]
        wrist = lm[0]
        return abs(thumb_tip[0] - wrist[0]) > abs(thumb_ip[0] - wrist[0])

    def _is_pinching(self, lm: np.ndarray) -> bool:
        """判断拇指与食指是否捏合。"""
        thumb_tip = lm[self.THUMB_TIP]
        index_tip = lm[self.FINGER_TIPS[0]]
        dist = np.linalg.norm(thumb_tip[:2] - index_tip[:2])
        return bool(dist < 0.09)
