"""霓虹外发光 Bloom 后处理"""

import cv2


def process_bloom(glow_layer):
    """三层高斯模糊叠加，模拟霓虹灯管的物理发光衰减。"""
    blur1 = cv2.GaussianBlur(glow_layer, (5, 5), 0)
    blur2 = cv2.GaussianBlur(glow_layer, (15, 15), 0)
    blur3 = cv2.GaussianBlur(glow_layer, (31, 31), 0)

    bloom = cv2.addWeighted(blur1, 1.0, blur2, 0.8, 0)
    bloom = cv2.addWeighted(bloom, 1.0, blur3, 0.5, 0)
    return cv2.addWeighted(glow_layer, 1.2, bloom, 1.0, 0)
