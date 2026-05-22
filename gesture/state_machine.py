"""有限状态机 (FSM) 核心控制器"""

import time


class GestureFSM:
    """手势有限状态机，管理状态转换与防抖。"""

    STATES = ("IDLE", "HAND_DETECTED", "DRAWING", "BOX_SELECT",
              "MENU", "CLEAR", "FREEZE")
    DEBOUNCE_MS = 180  # 防抖时间窗口
    CONFIRM_FRAMES = 3  # 连续帧确认数

    def __init__(self):
        self._state = "IDLE"
        self._pending_state = None
        self._pending_since = 0.0
        self._pending_count = 0

    @property
    def state(self) -> str:
        return self._state

    def update(self, hand_detected: bool, gesture: str) -> str:
        """
        根据手部检测状态和手势识别结果更新 FSM。
        返回当前状态。
        """
        if not hand_detected:
            self._transition("IDLE")
            return self._state

        # 手部检测到但无明确手势
        if gesture == "NONE":
            self._transition("HAND_DETECTED")
            return self._state

        # 手势映射到目标状态
        target = gesture

        # 如果当前已在目标状态，保持不变（防止抖动退出）
        if target == self._state:
            self._pending_state = None
            self._pending_count = 0
            return self._state

        # 防抖：需要连续帧确认 + 时间窗口
        now = time.time() * 1000
        if target != self._pending_state:
            self._pending_state = target
            self._pending_since = now
            self._pending_count = 1
        else:
            self._pending_count += 1
            if (self._pending_count >= self.CONFIRM_FRAMES
                    and now - self._pending_since >= self.DEBOUNCE_MS):
                self._transition(target)

        return self._state

    def _transition(self, new_state: str):
        """执行状态转换。"""
        if new_state != self._state:
            self._state = new_state
            self._pending_state = None
            self._pending_count = 0

    def reset(self):
        """重置到 IDLE。"""
        self._state = "IDLE"
        self._pending_state = None
        self._pending_since = 0.0
        self._pending_count = 0
