"""指数移动平均滤波器"""

import numpy as np


class EmaFilter:
    """指数移动平均滤波器：消除手势追踪的物理抖动。"""

    def __init__(self, alpha=0.5, deadzone=0):
        self.alpha = alpha
        self.deadzone = deadzone
        self.filtered_val = None

    def update(self, new_val):
        if self.filtered_val is None:
            self.filtered_val = np.array(new_val, dtype=float)
        else:
            new_arr = np.array(new_val, dtype=float)
            # 死区：移动量小于阈值时不更新
            if self.deadzone > 0:
                diff = np.linalg.norm(new_arr - self.filtered_val)
                if diff < self.deadzone:
                    return tuple(self.filtered_val.astype(int))
            self.filtered_val = (self.alpha * new_arr
                                 + (1 - self.alpha) * self.filtered_val)
        return tuple(self.filtered_val.astype(int))

    def reset(self):
        self.filtered_val = None
