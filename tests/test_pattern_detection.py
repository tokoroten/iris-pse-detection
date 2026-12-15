# Copyright (c) 2026 iris_pse_detection contributors
# SPDX-License-Identifier: MIT

"""Tests for PatternDetection frame window handling."""

import numpy as np
import pytest

from iris_pse_detection.configuration import Configuration
from iris_pse_detection.flash import RelativeLuminance
from iris_pse_detection.frame_data import FrameData
from iris_pse_detection.frame_rgb_converter import FrameRgbConverter
from iris_pse_detection.pattern_detection import PatternDetection
from iris_pse_detection.result import PatternResult

WIDTH, HEIGHT, FPS = 320, 180, 30


def _grating_frame() -> np.ndarray:
    """8 light-dark stripe pairs over the left half of the frame."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    stripe = (WIDTH // 2) // 16
    for i in range(0, 16, 2):
        img[:, i * stripe:(i + 1) * stripe] = 255
    return img


def _run(frames, harmful_override=None):
    """Run pattern detection and return the 1-based failing frame numbers."""
    config = Configuration()
    converter = FrameRgbConverter(config.srgb_values)
    luminance = RelativeLuminance(FPS, (HEIGHT, WIDTH), config.get_luminance_params())
    detection = PatternDetection(FPS, (HEIGHT, WIDTH), config.get_pattern_detection_params())

    fails = []
    for index, frame in enumerate(frames):
        luminance.set_current_frame(converter.convert(frame))
        data = FrameData.create(index + 1, 0)
        detection.check_frame(luminance.current_frame, index, data)
        if data.pattern_frame_result == PatternResult.Fail:
            fails.append(index + 1)
    return detection, fails


class TestPatternWindow:
    """Window semantics must match C++ FpsFrameManager (issue #1)."""

    def test_sustained_pattern_fails_from_half_second_to_end(self):
        frames = [_grating_frame()] * 90
        detection, fails = _run(frames)

        threshold = int(FPS * Configuration().pattern_time_threshold)
        assert fails == list(range(threshold, 91))
        assert detection.pattern_fail_frames == 91 - threshold
        assert detection.is_fail

    def test_short_pattern_does_not_fail(self):
        # Fewer harmful frames than the window length must not fail
        threshold = int(FPS * Configuration().pattern_time_threshold)
        blank = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        frames = [_grating_frame()] * (threshold - 1) + [blank] * 30
        detection, fails = _run(frames)

        assert fails == []
        assert not detection.is_fail

    def test_window_removes_one_frame_per_frame(self):
        threshold = int(FPS * Configuration().pattern_time_threshold)
        detection, _ = _run([_grating_frame()] * (threshold * 3))
        # Counter keeps exactly one window of entries (plus the seed entry)
        assert len(detection.pattern_frame_count.count) == threshold + 1
        # C++ Counter parity: the seed entry and the one-frame lag of
        # ``passed`` make a sustained pattern settle at threshold + 2
        # (it must stay bounded, not drift to 0 as in 1.1.2).
        assert detection.pattern_frame_count.current == threshold + 2


class TestVideoFps:
    """FPS must be rounded like the C++ FFmpeg path, not truncated."""

    @pytest.mark.parametrize(
        "raw, expected",
        [
            (30.0, 30),
            (29.97002997, 30),
            (59.94005994, 60),
            (23.976, 24),
            (24.5, 25),  # std::round rounds halves away from zero
            (0.0, 0),
        ],
    )
    def test_get_video_fps(self, raw, expected):
        from iris_pse_detection.video_analyser import VideoAnalyser

        assert VideoAnalyser._get_video_fps(raw) == expected


class TestToUint8:
    """8-bit conversion must match OpenCV convertTo(CV_8U) (Codex review M-03)."""

    def test_matches_opencv_saturate_cast(self):
        from iris_pse_detection.pattern_detection import _to_uint8

        src = np.array(
            [[-3.0, 0.4, 0.5, 1.5, 10.2, 10.8, 50.9, 254.8, 255.4, 300.0]],
            dtype=np.float32,
        )
        expected = np.array([[0, 0, 0, 2, 10, 11, 51, 255, 255, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(_to_uint8(src), expected)

    def test_matches_opencv_reference_on_random_data(self):
        # cv2.add with dtype=CV_8U writes through saturate_cast<uchar>,
        # the same conversion as Mat::convertTo(CV_8U) in the C++ code.
        import cv2

        from iris_pse_detection.pattern_detection import _to_uint8

        rng = np.random.default_rng(0)
        src = rng.uniform(-20, 280, size=(64, 64)).astype(np.float32)
        # Include exact .5 ties to check round-half-to-even
        src[0, :8] = [0.5, 1.5, 2.5, 3.5, 100.5, 101.5, 253.5, 254.5]
        reference = cv2.add(src, np.zeros_like(src), dtype=cv2.CV_8U)
        np.testing.assert_array_equal(_to_uint8(src), reference)
