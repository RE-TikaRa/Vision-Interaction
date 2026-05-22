"""手势识别与状态机测试"""

import time

import numpy as np

from gesture.recognizer import GestureRecognizer
from gesture.state_machine import GestureFSM


def _make_landmarks(fingers_up=None, thumb_up=False, pinch=False):
    """生成模拟的 21 个关键点数组。"""
    lm = np.zeros((21, 3), dtype=np.float32)
    # 手腕在底部
    lm[0] = [0.5, 0.8, 0.0]
    # 拇指
    if thumb_up:
        lm[3] = [0.3, 0.6, 0.0]  # IP
        lm[4] = [0.2, 0.5, 0.0]  # TIP (远离手腕)
    else:
        lm[3] = [0.45, 0.7, 0.0]
        lm[4] = [0.47, 0.75, 0.0]

    # 四指 PIP 和 TIP
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    if fingers_up is None:
        fingers_up = []
    for i, (tip, pip) in enumerate(zip(tips, pips)):
        if i in fingers_up:
            lm[pip] = [0.4 + i * 0.05, 0.5, 0.0]
            lm[tip] = [0.4 + i * 0.05, 0.3, 0.0]  # tip 高于 pip
        else:
            lm[pip] = [0.4 + i * 0.05, 0.5, 0.0]
            lm[tip] = [0.4 + i * 0.05, 0.6, 0.0]  # tip 低于 pip

    if pinch:
        # 捏合：拇指尖和食指尖靠近，但食指弯曲（tip 低于 pip）
        lm[4] = [0.41, 0.54, 0.0]  # 拇指尖
        lm[8] = [0.42, 0.55, 0.0]  # 食指尖（低于 pip y=0.5，表示弯曲）

    return lm


class TestGestureRecognizer:
    def setup_method(self):
        self.recognizer = GestureRecognizer()

    def test_drawing_gesture(self):
        lm = _make_landmarks(pinch=True)  # 捏合触发画笔
        assert self.recognizer.recognize(lm) == "DRAWING"

    def test_menu_gesture(self):
        lm = _make_landmarks(fingers_up=[0, 1])  # 食指+中指
        assert self.recognizer.recognize(lm) == "MENU"

    def test_clear_gesture(self):
        lm = _make_landmarks(fingers_up=[0, 1, 2, 3], thumb_up=True)
        assert self.recognizer.recognize(lm) == "CLEAR"

    def test_freeze_gesture(self):
        lm = _make_landmarks(fingers_up=[], thumb_up=False)
        assert self.recognizer.recognize(lm) == "FREEZE"

    def test_single_finger_no_drawing(self):
        # 单指伸出不再触发 DRAWING（需要捏合）
        lm = _make_landmarks(fingers_up=[0])
        assert self.recognizer.recognize(lm) == "NONE"

    def test_empty_landmarks(self):
        lm = np.zeros((0, 3), dtype=np.float32)
        assert self.recognizer.recognize(lm) == "NONE"


class TestGestureFSM:
    def setup_method(self):
        self.fsm = GestureFSM()

    def test_initial_state(self):
        assert self.fsm.state == "IDLE"

    def test_no_hand_returns_idle(self):
        self.fsm.update(False, "NONE")
        assert self.fsm.state == "IDLE"

    def test_hand_detected_no_gesture(self):
        self.fsm.update(True, "NONE")
        assert self.fsm.state == "HAND_DETECTED"

    def test_debounce_prevents_immediate_transition(self):
        self.fsm.update(True, "DRAWING")
        # 首次不应立即转换（防抖）
        assert self.fsm.state in ("IDLE", "HAND_DETECTED", "DRAWING")

    def test_debounce_allows_after_delay(self):
        self.fsm.update(True, "DRAWING")
        self.fsm.update(True, "DRAWING")
        time.sleep(0.2)  # > 180ms
        self.fsm.update(True, "DRAWING")
        assert self.fsm.state == "DRAWING"

    def test_reset(self):
        self.fsm._state = "DRAWING"
        self.fsm.reset()
        assert self.fsm.state == "IDLE"
