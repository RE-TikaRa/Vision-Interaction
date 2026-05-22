"""手部追踪模块测试"""

from unittest.mock import MagicMock, patch

import numpy as np

from tracking.hand_tracker import HandTracker, HandResult


class TestHandResult:
    def test_default(self):
        r = HandResult()
        assert r.detected is False
        assert r.landmarks == []
        assert r.handedness == ""
        assert r.landmark_array.shape == (0, 3)


class TestHandTracker:
    def _make_tracker(self, detect_return):
        """创建 HandTracker 并替换内部 _landmarker 为 mock。"""
        with patch.object(HandTracker, '__init__', lambda self, **kw: None):
            tracker = HandTracker()
        tracker._landmarker = MagicMock()
        tracker._landmarker.detect_for_video.return_value = detect_return
        tracker._frame_ts = 0
        return tracker

    def test_no_hand_detected(self):
        mock_result = MagicMock()
        mock_result.hand_landmarks = []
        mock_result.handedness = []

        tracker = self._make_tracker(mock_result)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = tracker.process(frame)
        assert result.detected is False
        assert result.landmarks == []

    def test_hand_detected(self):
        # 模拟 21 个关键点
        mock_lm_list = []
        for i in range(21):
            lm = MagicMock()
            lm.x = i * 0.04
            lm.y = i * 0.04
            lm.z = 0.0
            mock_lm_list.append(lm)

        mock_handedness_cat = MagicMock()
        mock_handedness_cat.category_name = "Right"

        mock_result = MagicMock()
        mock_result.hand_landmarks = [mock_lm_list]
        mock_result.handedness = [[mock_handedness_cat]]

        tracker = self._make_tracker(mock_result)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = tracker.process(frame)

        assert result.detected is True
        assert len(result.landmarks) == 21
        assert result.handedness == "Right"
        assert result.landmark_array.shape == (21, 3)

    def test_close(self):
        with patch.object(HandTracker, '__init__', lambda s, **kw: None):
            tracker = HandTracker()
        tracker._landmarker = MagicMock()
        tracker.close()
        tracker._landmarker.close.assert_called_once()
