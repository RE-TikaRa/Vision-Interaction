"""摄像头捕获模块测试"""

import time
from unittest.mock import patch, MagicMock

import numpy as np

from camera.capture import CameraCapture


class TestCameraCapture:
    def test_init_defaults(self):
        cap = CameraCapture()
        assert cap.is_running is False
        assert cap.frame_count == 0
        assert cap.read() is None

    @patch("camera.capture.cv2.VideoCapture")
    def test_start_stop(self, mock_vc_cls):
        mock_cap = MagicMock()
        mock_cap.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))
        mock_vc_cls.return_value = mock_cap

        camera = CameraCapture(source=0)
        camera.start()
        assert camera.is_running is True
        time.sleep(0.1)
        assert camera.frame_count > 0

        frame = camera.read()
        assert frame is not None
        assert frame.shape == (720, 1280, 3)

        camera.stop()
        assert camera.is_running is False
        mock_cap.release.assert_called_once()

    @patch("camera.capture.cv2.VideoCapture")
    def test_fps_calculation(self, mock_vc_cls):
        mock_cap = MagicMock()
        mock_cap.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))
        mock_vc_cls.return_value = mock_cap

        camera = CameraCapture(source=0)
        camera.start()
        time.sleep(0.2)
        assert camera.fps > 0
        camera.stop()
