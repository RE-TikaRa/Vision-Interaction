"""科技感 HUD 静态骨架与动态扫描线"""

import random
import time

import cv2
import numpy as np


class CyberHUD:
    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.scan_y = 0
        self._start_time = time.time()
        self._vignette = None

    def _get_vignette(self, h, w):
        """生成暗角遮罩（缓存）。"""
        if self._vignette is not None and self._vignette.shape[:2] == (h, w):
            return self._vignette
        X = np.arange(0, w) - w // 2
        Y = np.arange(0, h) - h // 2
        X, Y = np.meshgrid(X, Y)
        dist = np.sqrt(X**2 + Y**2)
        max_dist = np.sqrt((w // 2)**2 + (h // 2)**2)
        mask = 1.0 - np.clip(dist / max_dist, 0, 1) * 0.6
        self._vignette = np.dstack([mask, mask, mask]).astype(np.float32)
        return self._vignette

    def draw_target_box(self, frame, pt1, pt2):
        """绘制空间割裂边缘的科技锁定框。"""
        x1, y1 = pt1
        x2, y2 = pt2
        color = (64, 255, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # 动态扫描线
        h = y2 - y1
        if h > 0:
            self.scan_y = (self.scan_y + 5) % h
            cv2.line(frame, (x1, y1 + self.scan_y),
                     (x2, y1 + self.scan_y), (0, 200, 0), 1)

        # 四角加固线条
        length = min(30, int((x2 - x1) * 0.2))
        t = 4
        cv2.line(frame, (x1, y1), (x1 + length, y1), color, t)
        cv2.line(frame, (x1, y1), (x1, y1 + length), color, t)
        cv2.line(frame, (x2, y2), (x2 - length, y2), color, t)
        cv2.line(frame, (x2, y2), (x2, y2 - length), color, t)
        cv2.line(frame, (x1, y2), (x1 + length, y2), color, t)
        cv2.line(frame, (x1, y2), (x1, y2 - length), color, t)
        cv2.line(frame, (x2, y1), (x2 - length, y1), color, t)
        cv2.line(frame, (x2, y1), (x2, y1 + length), color, t)

        # 状态流字符
        cv2.putText(frame, "[TARGET LOCKED]", (x1, y1 - 10),
                    self.font, 0.5, color, 1, cv2.LINE_AA)
        cv2.putText(frame, f"SIGNAL: {random.randint(85, 99)}%",
                    (x1, y2 + 20), self.font, 0.4, color, 1, cv2.LINE_AA)

    def draw_system_info(self, frame, fps, state):
        """绘制全局系统状态面板。"""
        h, w = frame.shape[:2]
        uptime = int(time.time() - self._start_time)

        # 左上角信息面板背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (260, 130), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        cv2.rectangle(frame, (10, 10), (260, 130), (0, 255, 255), 1)

        # 标题
        cv2.putText(frame, "RE-TIKA ENGINE v2.0", (20, 35),
                    self.font, 0.55, (180, 105, 255), 2, cv2.LINE_AA)
        # 状态行
        cv2.putText(frame, f"FPS: {int(fps)}", (20, 60),
                    self.font, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"MODE: {state}", (130, 60),
                    self.font, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"UPTIME: {uptime}s", (20, 85),
                    self.font, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
        # 伪数据流
        hex_str = ''.join(random.choices('0123456789ABCDEF', k=16))
        cv2.putText(frame, f"0x{hex_str}", (20, 110),
                    self.font, 0.35, (0, 180, 0), 1, cv2.LINE_AA)

        # 右下角十字准星
        cx, cy = w - 50, h - 50
        cv2.line(frame, (cx - 15, cy), (cx + 15, cy), (0, 255, 255), 1)
        cv2.line(frame, (cx, cy - 15), (cx, cy + 15), (0, 255, 255), 1)
        cv2.circle(frame, (cx, cy), 10, (0, 255, 255), 1)

    def draw_scanlines(self, frame, opacity=0.05):
        """全屏 CRT 扫描线效果。"""
        h, w = frame.shape[:2]
        scanlines = np.zeros((h, w), dtype=np.uint8)
        scanlines[::3, :] = 255
        mask = (scanlines.astype(np.float32) / 255.0 * opacity)
        frame[:] = np.clip(
            frame.astype(np.float32) - mask[:, :, None] * 60, 0, 255
        ).astype(np.uint8)

    def draw_vignette(self, frame):
        """暗角效果。"""
        h, w = frame.shape[:2]
        vig = self._get_vignette(h, w)
        frame[:] = np.clip(
            frame.astype(np.float32) * vig, 0, 255
        ).astype(np.uint8)

    def draw_border(self, frame):
        """科技感边框。"""
        h, w = frame.shape[:2]
        color = (0, 255, 255)
        t = 1
        # 四角装饰
        L = 40
        cv2.line(frame, (0, 0), (L, 0), color, t)
        cv2.line(frame, (0, 0), (0, L), color, t)
        cv2.line(frame, (w - 1, 0), (w - 1 - L, 0), color, t)
        cv2.line(frame, (w - 1, 0), (w - 1, L), color, t)
        cv2.line(frame, (0, h - 1), (L, h - 1), color, t)
        cv2.line(frame, (0, h - 1), (0, h - 1 - L), color, t)
        cv2.line(frame, (w - 1, h - 1), (w - 1 - L, h - 1), color, t)
        cv2.line(frame, (w - 1, h - 1), (w - 1, h - 1 - L), color, t)

    # 手部骨架连接关系
    _HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),       # 拇指
        (0, 5), (5, 6), (6, 7), (7, 8),       # 食指
        (0, 9), (9, 10), (10, 11), (11, 12),  # 中指
        (0, 13), (13, 14), (14, 15), (15, 16),  # 无名指
        (0, 17), (17, 18), (18, 19), (19, 20),  # 小指
        (5, 9), (9, 13), (13, 17),             # 掌心横连
    ]

    def draw_hand_skeleton(self, frame, lm_array, w, h):
        """绘制手部骨架（霓虹风格）。"""
        pts = []
        for i in range(21):
            x = int(lm_array[i][0] * w)
            y = int(lm_array[i][1] * h)
            pts.append((x, y))

        # 骨架连线
        for a, b in self._HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 255, 200), 2, cv2.LINE_AA)

        # 关节点
        for i, pt in enumerate(pts):
            r = 5 if i in (4, 8, 12, 16, 20) else 3  # 指尖大一点
            cv2.circle(frame, pt, r, (255, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, pt, r + 2, (0, 255, 255), 1, cv2.LINE_AA)

    def draw_bottom_bar(self, frame, state):
        """底部状态栏。"""
        h, w = frame.shape[:2]
        bar_h = 30
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cv2.line(frame, (0, h - bar_h), (w, h - bar_h), (0, 255, 255), 1)

        # 状态指示灯
        indicators = [
            ("TRACK", state != "IDLE"),
            ("DRAW", state == "DRAWING"),
            ("RIFT", state == "BOX_SELECT"),
            ("SYS", True),
        ]
        x_pos = 20
        for label, active in indicators:
            color = (0, 255, 0) if active else (80, 80, 80)
            cv2.circle(frame, (x_pos, h - bar_h // 2), 4, color, -1)
            cv2.putText(frame, label, (x_pos + 10, h - bar_h // 2 + 4),
                        self.font, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
            x_pos += 80

        # 右侧时间戳
        t_str = time.strftime("%H:%M:%S")
        cv2.putText(frame, t_str, (w - 80, h - bar_h // 2 + 4),
                    self.font, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
