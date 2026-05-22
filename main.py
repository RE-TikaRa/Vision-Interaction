"""Re-Tika Engine - 实时赛博视觉交互引擎"""

import random
import time

import cv2
import numpy as np

from camera.capture import CameraCapture
from tracking.hand_tracker import HandTracker
from tracking.face_tracker import FaceTracker
from gesture.recognizer import GestureRecognizer
from gesture.state_machine import GestureFSM
from effects.bloom import process_bloom
from effects.glitch import apply_glitch
from effects.filters import EmaFilter
from ui.hud import CyberHUD


def main():
    camera = CameraCapture(source=0).start()
    hand_tracker = HandTracker()
    face_tracker = FaceTracker()
    recognizer = GestureRecognizer()
    fsm = GestureFSM()
    hud = CyberHUD()

    # 滤波器
    box_min_filter = EmaFilter(alpha=0.3, deadzone=4)
    box_max_filter = EmaFilter(alpha=0.3, deadzone=4)
    draw_filter = EmaFilter(alpha=0.3, deadzone=3)

    # 涂鸦画布与状态
    canvas = None
    last_draw_p = None
    last_time = time.time()
    glitch_frames = 0
    hue_offset = 0  # 颜色循环

    INDEX_TIP = 8

    print(">>> RE-TIKA ENGINE 启动成功 <<<")
    print("手势 [捏合]: 开启彩色空间割裂")
    print("手势 [单伸食指]: 霓虹空气涂鸦")
    print("手势 [五指张开]: 全屏清除 + 故障特效")
    print("按 [C] 清屏, 按 [ESC] 退出")

    try:
        while True:
            frame = camera.read()
            if frame is None:
                continue
            frame = cv2.flip(frame, 1)  # 镜像翻转
            h, w = frame.shape[:2]
            if canvas is None:
                canvas = np.zeros((h, w, 3), dtype=np.uint8)

            # --- 追踪 ---
            hand_result = hand_tracker.process(frame)
            gesture = recognizer.recognize(hand_result.landmark_array)
            state = fsm.update(hand_result.detected, gesture)

            # FPS 计算
            now = time.time()
            fps = 1.0 / max(now - last_time, 1e-6)
            last_time = now

            # --- 灰度基底 ---
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            output = base.copy()

            # --- BOX_SELECT: 空间割裂（双手食指组成对角线） ---
            box_pt1 = box_pt2 = None
            if hand_result.num_hands >= 2:
                lm1 = hand_result.all_landmark_arrays[0]
                lm2 = hand_result.all_landmark_arrays[1]
                # 两只手的食指尖作为对角
                x1_raw = int(lm1[INDEX_TIP][0] * w)
                y1_raw = int(lm1[INDEX_TIP][1] * h)
                x2_raw = int(lm2[INDEX_TIP][0] * w)
                y2_raw = int(lm2[INDEX_TIP][1] * h)
                raw_min = (min(x1_raw, x2_raw), min(y1_raw, y2_raw))
                raw_max = (max(x1_raw, x2_raw), max(y1_raw, y2_raw))
                box_pt1 = box_min_filter.update(raw_min)
                box_pt2 = box_max_filter.update(raw_max)

                # 割裂：框内保留彩色，框外灰度
                x1, y1 = max(0, box_pt1[0]), max(0, box_pt1[1])
                x2, y2 = min(w, box_pt2[0]), min(h, box_pt2[1])
                if x2 > x1 and y2 > y1:
                    output[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
                    hud.draw_target_box(output, (x1, y1), (x2, y2))
            else:
                box_min_filter.reset()
                box_max_filter.reset()

            # --- DRAWING: 霓虹涂鸦（颜色循环） ---
            if state == "DRAWING" and hand_result.detected:
                lm = hand_result.landmark_array
                raw_x = int(lm[INDEX_TIP][0] * w)
                raw_y = int(lm[INDEX_TIP][1] * h)
                px, py = draw_filter.update((raw_x, raw_y))

                if last_draw_p is not None:
                    dx = px - last_draw_p[0]
                    dy = py - last_draw_p[1]
                    vel = (dx * dx + dy * dy) ** 0.5
                    thickness = max(2, min(12, int(14 - vel * 0.08)))
                    # HSV 颜色循环
                    hue_offset = (hue_offset + 2) % 180
                    hsv_pixel = np.array([[[hue_offset, 255, 255]]], dtype=np.uint8)
                    bgr = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)
                    color = (int(bgr[0, 0, 0]), int(bgr[0, 0, 1]), int(bgr[0, 0, 2]))
                    cv2.line(canvas, last_draw_p, (px, py), color, thickness)
                last_draw_p = (px, py)
            else:
                last_draw_p = None
                draw_filter.reset()

            # --- CLEAR: 清屏 + 故障特效 ---
            if state == "CLEAR":
                canvas = np.zeros((h, w, 3), dtype=np.uint8)
                glitch_frames = 10

            # --- Bloom 后处理 ---
            glow = process_bloom(canvas)
            output = cv2.add(output, glow)

            # --- Glitch 特效 ---
            if glitch_frames > 0:
                output = apply_glitch(output, intensity=random.randint(5, 20))
                glitch_frames -= 1

            # --- 手部骨架霓虹可视化 ---
            if hand_result.detected:
                for lm_arr in hand_result.all_landmark_arrays:
                    hud.draw_hand_skeleton(output, lm_arr, w, h)

            # --- HUD ---
            hud.draw_scanlines(output)
            hud.draw_vignette(output)
            hud.draw_system_info(output, fps, state)
            hud.draw_bottom_bar(output, state)
            hud.draw_border(output)

            # --- 显示 ---
            cv2.imshow("Re-Tika Engine", output)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord('c') or key == ord('C'):
                canvas = np.zeros((h, w, 3), dtype=np.uint8)

    finally:
        camera.stop()
        hand_tracker.close()
        face_tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
