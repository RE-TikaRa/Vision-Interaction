"""多线程摄像头高速捕获与帧队列管理"""

import threading
import time
from collections import deque

import cv2


class CameraCapture:
    """守护线程摄像头捕获器，通过线程安全队列提供帧数据。"""

    def __init__(self, source=0, width=1280, height=720, buffer_size=2):
        self._source = source
        self._width = width
        self._height = height
        self._buffer = deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._cap = None
        self._frame_count = 0
        self._start_time = 0.0
        self._fps = 0.0

    def start(self):
        """启动捕获线程。"""
        if self._running:
            return self
        self._cap = cv2.VideoCapture(self._source)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS, 60)
        self._running = True
        self._start_time = time.time()
        self._frame_count = 0
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        """停止捕获线程并释放资源。"""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def read(self):
        """读取最新帧，无帧时返回 None。"""
        with self._lock:
            if self._buffer:
                return self._buffer[-1]
        return None

    @property
    def fps(self):
        return self._fps

    @property
    def frame_count(self):
        return self._frame_count

    @property
    def is_running(self):
        return self._running

    def _capture_loop(self):
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                continue
            with self._lock:
                self._buffer.append(frame)
            self._frame_count += 1
            elapsed = time.time() - self._start_time
            if elapsed > 0:
                self._fps = self._frame_count / elapsed
