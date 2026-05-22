"""信号故障与 RGB 通道色散效果器"""

import cv2
import numpy as np


def apply_glitch(frame, intensity=10):
    """RGB 色散故障特效：色彩通道横向错位。"""
    b, g, r = cv2.split(frame)
    b = np.roll(b, intensity, axis=1)
    r = np.roll(r, -intensity, axis=1)
    return cv2.merge((b, g, r))
