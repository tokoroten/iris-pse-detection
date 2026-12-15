# Copyright (c) 2026 iris_pse_detection contributors
# SPDX-License-Identifier: MIT

"""Tests for PatternDetection frame window handling."""

import numpy as np
import pytest

from iris_pse_detection.configuration import Configuration
from iris_pse_detection.flash import RelativeLuminance
from iris_pse_detection.frame_data import FrameData
from iris_pse_detection.frame_rgb_converter import FrameRgbConverter
from iris_pse_detection.pattern_detection import PatternDetection, _to_u8, find_peaks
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
    """Window semantics follow C++ FpsFrameManager (issue #1) and 6b901de.

    Upstream analyses every ``stride``-th frame only and fails while at least
    two harmful frames are in the window.
    """

    def _stride(self) -> int:
        threshold = int(FPS * Configuration().pattern_time_threshold)
        return max(1, (threshold + 4) // 5)

    def test_sustained_pattern_fails_from_second_analysed_frame(self):
        detection, fails = _run([_grating_frame()] * 90)

        first_fail = self._stride() + 1  # 1-based frame of the 2nd analysed frame
        assert fails == list(range(first_fail, 91))
        assert detection.pattern_fail_frames == 91 - first_fail
        assert detection.is_fail

    def test_single_harmful_frame_does_not_fail(self):
        blank = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        # Only frame index 0 of these is analysed
        detection, fails = _run([_grating_frame()] * self._stride() + [blank] * 30)

        assert fails == []
        assert not detection.is_fail

    def test_two_harmful_frames_fail_for_one_window(self):
        threshold = int(FPS * Configuration().pattern_time_threshold)
        blank = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        stride = self._stride()
        _, fails = _run([_grating_frame()] * (stride + 1) + [blank] * 30)

        assert fails[0] == stride + 1
        # The first harmful frame leaves the window (one frame of C++ Counter lag)
        assert fails[-1] == threshold + 2

    def test_window_removes_one_frame_per_frame(self):
        threshold = int(FPS * Configuration().pattern_time_threshold)
        detection, _ = _run([_grating_frame()] * (threshold * 3))
        # Counter keeps exactly one window of entries (plus the seed entry)
        assert len(detection.pattern_frame_count.count) == threshold + 1


class TestPatternDetector:
    """Single-frame detection on synthetic gratings."""

    def _detect(self, frame):
        config = Configuration()
        converter = FrameRgbConverter(config.srgb_values)
        height, width = frame.shape[:2]
        luminance = RelativeLuminance(FPS, (height, width), config.get_luminance_params())
        luminance.set_current_frame(converter.convert(frame))
        detection = PatternDetection(
            FPS, (height, width), config.get_pattern_detection_params()
        )
        return detection.detect_pattern(luminance.current_frame, frame)

    def test_grating_is_detected(self):
        pattern = self._detect(_grating_frame())
        assert pattern.n_components >= 8
        assert pattern.area > 25
        assert pattern.luminance_difference == pytest.approx(1.0)

    def test_downscale_uses_inter_area(self):
        # Frames wider than 480 px are downscaled with INTER_AREA. Upstream
        # 6b901de passes the flag in resize's fx argument and gets INTER_LINEAR,
        # which gives 30.35 % and 16 components for this frame (U-01).
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        for k in range(0, 16, 2):
            frame[:, k * 12:(k + 1) * 12] = 255
        pattern = self._detect(frame)
        assert pattern.area == pytest.approx(17.6596, abs=1e-3)
        assert pattern.n_components == 10

    def test_colour_fallback_separates_white_and_yellow(self):
        # Luminance alone finds 3 components; the colour channels find 12,
        # which clears ceil(1.5 * MinStripes)
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        for k in range(16):
            frame[:, k * 8:(k + 1) * 8] = (0, 255, 255) if k % 2 else (255, 255, 255)
        pattern = self._detect(frame)
        assert pattern.n_components == 12
        assert pattern.area == pytest.approx(31.5486, abs=1e-3)
        assert pattern.luminance_difference == pytest.approx(1.0)

    def test_stripes_covering_the_whole_frame_are_detected(self):
        # Upstream 6b901de normalises the all-ones mask to zeros and counts
        # no stripes here (U-16)
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        for x in range(0, 300, 24):
            frame[:, x:x + 12] = 255
        pattern = self._detect(frame)
        assert pattern.area == pytest.approx(100.0)
        assert pattern.n_components >= 8
        assert pattern.luminance_difference == pytest.approx(1.0)

    def test_blank_frame_has_no_pattern(self):
        pattern = self._detect(np.full((HEIGHT, WIDTH, 3), 128, dtype=np.uint8))
        assert pattern.area == 0
        assert pattern.n_components == 0


class TestFindPeaks:
    """findPeaks keeps the C++ quirks: leading 0 and the last peak dropped."""

    def test_quirks(self):
        # Peaks at 1, 3, 5, 7 (9 is too close to the end to get a right minimum);
        # C++ returns them with a leading 0 and without the last one
        signal = np.tile(np.array([0, 10], dtype=np.float32), 6)
        assert find_peaks(signal, 1.0, 1.0, 1.0) == [0, 1, 3, 5]

    def test_spike_on_flat_signal_has_no_prominence(self):
        # rightMin starts at the peak and only falls on a rising run after it
        signal = np.zeros(40, dtype=np.float32)
        signal[5] = 10
        assert find_peaks(signal, 1.0, 1.0, 1.0) == []

    def test_no_peaks(self):
        assert find_peaks(np.zeros(40, dtype=np.float32), 1.0, 1.0, 1.0) == []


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


class TestToU8:
    """8-bit conversion must match OpenCV convertTo(CV_8U) (Codex review M-03)."""

    def test_matches_opencv_reference_on_random_data(self):
        # cv2.add with dtype=CV_8U writes through saturate_cast<uchar>,
        # the same conversion as Mat::convertTo(CV_8U) in the C++ code.
        import cv2

        rng = np.random.default_rng(0)
        src = rng.uniform(-20, 280, size=(64, 64)).astype(np.float32)
        # Include exact .5 ties to check round-half-to-even
        src[0, :8] = [0.5, 1.5, 2.5, 3.5, 100.5, 101.5, 253.5, 254.5]
        reference = cv2.add(src, np.zeros_like(src), dtype=cv2.CV_8U)
        np.testing.assert_array_equal(_to_u8(src), reference)
