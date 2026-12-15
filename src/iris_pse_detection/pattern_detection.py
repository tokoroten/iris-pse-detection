# Copyright (c) 2026 iris_pse_detection contributors
# SPDX-License-Identifier: MIT
#
# Based on IRIS by Electronic Arts Inc.
# https://github.com/electronicarts/IRIS

"""Pattern detection (port of C++ IRIS ``PatternDetection.cpp`` at 6b901de).

A frame is analysed in the frequency domain: peaks of its DFT magnitude are
painted over, the frame is reconstructed, and where the reconstruction
differs from the frame is taken as the pattern area. Light and dark
components inside that area are then counted and their luminance compared.

Values the C++ code keeps in ``float`` are kept as ``np.float32`` so that
threshold comparisons land on the same side.
"""

import os
from dataclasses import dataclass
from typing import TextIO

import cv2
import numpy as np

from iris_pse_detection.configuration import PatternDetectionParams
from iris_pse_detection.frame_data import FrameData, proportion_to_percentage
from iris_pse_detection.frame_window import Counter, FpsFrameWindow
from iris_pse_detection.math_utils import (
    elements_in_range,
    median,
    partitions_first_and_max,
    remove_zeros,
)
from iris_pse_detection.result import PatternResult

F32 = np.float32
Real = float | np.floating

# PatternDetection.h
UPPER_HALF_PRECISSION_MODIFIER = F32(0.65)
HALF_PRECISSION_MODIFIER = F32(0.55)
MINIMUM_HIGH_THRESHOLD = F32(0.2)
COLORSPACE_MAX_COLORS = 255
BIT16_MAX = 65535
ROUND_DOWN = F32(0.95)
ROUND_UP = F32(1.05)
COLORFUL_SATURATION_MEAN_THRESHOLD = 50.0
COLORFUL_SATURATION_STDDEV_THRESHOLD = 30.0
COLOR_FALLBACK_STRIPES_MULTIPLIER = F32(1.5)
MIN_SIGNIFICANT_AREA_RATIO = F32(0.03)
COMPONENT_BALANCE_RATIO_THRESHOLD = F32(0.3)
FEW_COLORS_DIVISOR = 10
BINARY_IMAGE_MAX_COLORS = 3
PEAK_PARAM_RELAXATION_DIVISOR = F32(10.0)
SMOOTH_VALUE_DIVISOR = F32(100.0)
NORMALIZE_8BIT_TO_FLOAT = F32(1.0 / 255.0)
MIN_HARMFUL_FRAMES_IN_WINDOW = 2

# FourierTransform (PatternDetection.h)
MINIMUM_PIXEL_RADIUS = 10
MAXIMUM_RELEVANT_PEAKS = 50
RELEVANT_WIDTH_PROPORTION = 60
TINY_PRECISSION_MODIFIER = F32(1.25)
LARGE_PRECISSION_MODIFIER = F32(1.75)
BIT8_MAX = 255
NOISE_SIZE = F32(2.0)
DEFAULT_MAX_PARTITION_DIFF = F32(100.0)
NOISE_DIFF_PERCENTAGE_THRESHOLD = F32(80.0)
CONTOUR_MERGE_SIMILARITY_PERCENT = F32(30.0)
CENTER_EXCLUSION_ZONE_MULTIPLIER = F32(2.0)
MIN_RADIUS_FALLBACK_MULTIPLIER = 3
NOISE_AREA_INDEX_OFFSET = 4
MAX_NOISE_AREA_INDEX = 19


@dataclass
class Pattern:
    """Detected pattern information (C++ ``PatternDetection::Pattern``)."""

    area: np.float32 = F32(0.0)  # percentage of the analysed frame
    n_components: int = 0
    avg_dark_luminance: np.float32 = F32(0.0)
    avg_light_luminance: np.float32 = F32(0.0)
    luminance_difference: np.float32 = F32(0.0)


def _scale_u8(mat: np.ndarray, factor: int) -> np.ndarray:
    """``Mat * factor`` on an 8-bit Mat: saturating multiplication."""
    return np.minimum(mat.astype(np.uint32) * factor, 255).astype(np.uint8)


def _to_u8(mat: np.ndarray) -> np.ndarray:
    """``convertTo(CV_8U)``: round to nearest (ties to even) and saturate."""
    if mat.dtype == np.uint8:
        return mat.copy()
    if np.issubdtype(mat.dtype, np.integer):
        return np.clip(mat, 0, 255).astype(np.uint8)
    return np.clip(np.rint(mat), 0, 255).astype(np.uint8)


def _normalize(src: np.ndarray, alpha: float, beta: float, dtype: int = -1) -> np.ndarray:
    """``cv::normalize(src, dst, alpha, beta, NORM_MINMAX, dtype)``."""
    return cv2.normalize(src, None, alpha, beta, cv2.NORM_MINMAX, dtype)  # type: ignore[call-overload]


def _area_percentage(pixels: float, mask: np.ndarray) -> np.float32:
    """``(pixels / (rows * cols)) * 100`` in float."""
    return F32(F32(F32(pixels) / F32(mask.shape[0] * mask.shape[1])) * F32(100))


def find_peaks(
    signal: np.ndarray, prominence: Real, height: Real, distance: Real
) -> list[int]:
    """Port of ``PatternDetection::findPeaks``, quirks included.

    The C++ result starts with 0 and leaves out the last accepted peak
    (``truePeaks[0] = 0`` and each peak written after the count is
    incremented, then resized to the count), which is kept here.
    """
    n = len(signal)
    if n < 3:
        return []
    s = signal.tolist()  # float32 values, exact as Python floats
    prominence32 = F32(prominence)
    capacity = n // 2
    true_peaks = [0] * max(capacity, 1)
    left_min = s[0]
    previous_peak = 0
    num_peaks = 0
    last = n - 2
    i = 1
    while i < last:
        if s[i - 1] < s[i]:
            ahead = i + 1
            if left_min > s[i - 1]:
                left_min = s[i - 1]
            while ahead < last and s[ahead] == s[i]:  # skip plateaus
                ahead += 1
            if s[ahead] < s[i]:
                if s[(i + ahead - 1) // 2] >= height:
                    right_min = s[i]
                    ahead2 = ahead + 1
                    while s[ahead2 - 1] < s[ahead2] and ahead2 < last:
                        if right_min > s[ahead2 - 1]:
                            right_min = s[ahead2 - 1]
                        ahead2 += 1
                    section_min = right_min if right_min > left_min else left_min
                    mid = (i + ahead) // 2
                    section_prominence = F32(s[mid]) - F32(section_min)
                    if section_prominence > prominence32 and i - previous_peak >= distance - 1:
                        num_peaks += 1
                        previous_peak = i
                        if num_peaks < capacity:
                            true_peaks[num_peaks] = mid
                        left_min = right_min
                i = ahead
        i += 1
    return true_peaks[:num_peaks]


def fft_shift(src: np.ndarray) -> np.ndarray:
    """Swap quadrants so that frequency 0 is in the centre (``fftShift``).

    An odd last row or column stays where it is, as in C++.
    """
    rows, cols = src.shape[:2]
    rows_even, cols_even = rows & -2, cols & -2
    cy, cx = rows_even // 2, cols_even // 2
    out = src.copy()
    aux = out[:rows_even, :cols_even]
    q0 = aux[:cy, :cx].copy()
    q1 = aux[:cy, cx:].copy()
    aux[:cy, :cx] = aux[cy:, cx:]
    aux[cy:, cx:] = q0
    aux[:cy, cx:] = aux[cy:, :cx]
    aux[cy:, :cx] = q1
    return out


class FourierTransform:
    """Frequency-domain helpers (C++ ``FourierTransform``)."""

    def __init__(self, center_point: tuple[int, int]):
        self.center_point = center_point
        self.img_width = 2 * center_point[0]
        self.img_height = 2 * center_point[1]

    @staticmethod
    def calculate_dft(mat: np.ndarray) -> np.ndarray:
        """Zero-pad to the optimal DFT size and return the complex DFT."""
        rows, cols = mat.shape[:2]
        m = cv2.getOptimalDFTSize(rows)
        n = cv2.getOptimalDFTSize(cols)
        padded = cv2.copyMakeBorder(
            mat, 0, m - rows, 0, n - cols, cv2.BORDER_CONSTANT, value=(0.0,)
        )
        return cv2.dft(padded, flags=cv2.DFT_COMPLEX_OUTPUT)

    @staticmethod
    def get_magnitude(dft: np.ndarray) -> np.ndarray:
        return cv2.magnitude(dft[:, :, 0], dft[:, :, 1])

    def shift_peak_coords(
        self, sdft: np.ndarray, peaks: list[int]
    ) -> tuple[dict[tuple[int, int], np.float32], list[np.float32]]:
        """Map flat peak indices to coordinates in the shifted spectrum.

        As in C++, indices are split with the unpadded (even) frame width
        although they come from the padded magnitude with one element erased.
        Returns ``{(x, y): squared magnitude}`` and the intensities of the
        unique points in insertion order.
        """
        coords: dict[tuple[int, int], np.float32] = {}
        intensities: list[np.float32] = []
        w, h = self.img_width, self.img_height
        for index in peaks:
            y, x = index // w, index % w
            ty = (y + h // 2) % h
            tx = (x + w // 2) % w
            re, im = sdft[ty, tx]
            value = F32(re * re + im * im)
            if (tx, ty) not in coords:
                coords[(tx, ty)] = value
                intensities.append(value)
        return coords, intensities

    def clean_pattern(
        self,
        sfft: np.ndarray,
        peaks_coords: dict[tuple[int, int], np.float32],
        intensities: list[np.float32],
        sig_maximum: np.float32,
        smooth_value: np.float32,
    ) -> None:
        """Paint the detected peaks of the shifted spectrum over (in place)."""
        max_radius = self.img_width // RELEVANT_WIDTH_PROPORTION
        intensity_cap = F32(0)
        if len(peaks_coords) > 2 * MAXIMUM_RELEVANT_PEAKS:
            intensity_cap = TINY_PRECISSION_MODIFIER * partitions_first_and_max(intensities, 10)[9]
        elif len(peaks_coords) > MAXIMUM_RELEVANT_PEAKS:
            intensity_cap = TINY_PRECISSION_MODIFIER * partitions_first_and_max(intensities, 4)[3]

        half_w, half_h = self.img_width // 2, self.img_height // 2
        color = (float(smooth_value), 0.0, 0.0, 0.0)  # Scalar(smoothValue)
        abs_maximum = F32(abs(sig_maximum))
        for (px, py), peak_value in peaks_coords.items():
            if peak_value < intensity_cap:
                continue
            radius = F32(F32(peak_value / abs_maximum) * F32(self.img_width))
            if radius > max_radius:
                radius = F32(F32(max_radius) / LARGE_PRECISSION_MODIFIER)
            if radius < MINIMUM_PIXEL_RADIUS:
                radius = F32(MIN_RADIUS_FALLBACK_MULTIPLIER * MINIMUM_PIXEL_RADIUS)
            dx, dy = px - half_w, py - half_h
            center_distance = int(np.sqrt(float(dx * dx + dy * dy)))
            if center_distance > CENTER_EXCLUSION_ZONE_MULTIPLIER * max_radius:
                cv2.circle(sfft, (px, py), int(radius), color, cv2.FILLED)

    @staticmethod
    def remove_noise_dm(mask: np.ndarray) -> tuple[np.ndarray, np.float32]:
        """Drop mask pixels nearer to an edge than the estimated line width.

        Returns the thresholded float distance map and the line width.
        """
        distance_map = cv2.distanceTransform(mask, cv2.DIST_L1, 5, dstType=cv2.CV_32F)
        parts = partitions_first_and_max(remove_zeros(distance_map), 6)
        line_distance = F32(parts[4] - parts[3])
        max_line_distance = float(distance_map.max())
        if line_distance < 1:
            line_distance = F32(1)
        _, out = cv2.threshold(
            distance_map, float(line_distance), max_line_distance, cv2.THRESH_BINARY
        )
        return out, line_distance

    @staticmethod
    def remove_noise_cd(mask: np.ndarray) -> np.ndarray:
        """Erase small contours from a noisy mask. Returns the new mask."""
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return mask
        mask = _scale_u8(mask, BIT8_MAX)
        areas = [F32(cv2.contourArea(c)) for c in contours]
        parts = partitions_first_and_max(areas, 20)
        noise_index = 0
        for value in parts:
            noise_index += 1
            if value > NOISE_SIZE:
                break
        noise_index = min(noise_index + NOISE_AREA_INDEX_OFFSET, MAX_NOISE_AREA_INDEX)
        minimum_area = parts[noise_index]
        max_diff = (
            F32(F32(parts[19] / parts[20]) * F32(100))
            if parts[20] > 0
            else DEFAULT_MAX_PARTITION_DIFF
        )
        if parts[12] > 0 and max_diff < NOISE_DIFF_PERCENTAGE_THRESHOLD:
            for i, area in enumerate(areas):
                if area <= minimum_area:
                    cv2.drawContours(mask, contours, i, (0.0,), cv2.FILLED)
        return mask

    @staticmethod
    def fill_gaps(mask: np.ndarray, line_distance: Real) -> tuple[np.ndarray, int]:
        """Dilate the pattern pieces into one region.

        Returns a 0/1 mask of the largest region (plus regions at least 30 %
        of its size) and its pixel count.
        """
        inv_distance_map = cv2.distanceTransform(mask, cv2.DIST_L1, 5, dstType=cv2.CV_32F)
        rows, cols = inv_distance_map.shape
        max_gap = F32((rows if rows < cols else cols) // RELEVANT_WIDTH_PROPORTION)

        line_distance32 = F32(line_distance)
        in_range = elements_in_range(inv_distance_map, line_distance32, max_gap)
        gap_distance = F32(in_range.max()) if in_range.size else line_distance32
        gap_distance = F32(gap_distance + line_distance32)

        size = int(F32(2) * gap_distance)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size), (0, 0))
        mask = cv2.dilate(mask, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        areas = [cv2.contourArea(c) for c in contours]
        max_index, max_area = -1, 0.0
        for i, area in enumerate(areas):
            if area > max_area:
                max_area, max_index = area, i

        pattern_contours = []
        if contours:
            # With every area 0, C++ indexes with -1 (undefined behaviour);
            # Python's -1 takes the last contour.
            pattern_contours.append(contours[max_index])
        if max_area > 0:
            for i, area in enumerate(areas):
                ratio = F32(area / max_area)
                if ratio * F32(100) >= CONTOUR_MERGE_SIMILARITY_PERCENT and i != max_index:
                    pattern_contours.append(contours[i])

        out = np.zeros_like(mask)
        cv2.drawContours(out, pattern_contours, -1, (1.0,), -1)
        if len(pattern_contours) > 1:
            size = int(gap_distance)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size), (0, 0))
            out = cv2.dilate(out, kernel)
        return out, cv2.countNonZero(out)


@dataclass
class _SignalStats:
    """Result of ``signalStatistics``.

    ``area`` is set when the frame needs no peak analysis: 0 for a blank
    frame, or the area of a two-colour frame (which is its own ``mask``).
    """

    area: np.float32 | None = None
    mask: np.ndarray | None = None
    signal: np.ndarray | None = None
    prominence: np.float32 = F32(0)
    amplitude: np.float32 = F32(0)
    distance: np.float32 = F32(0)


class PatternDetection:
    """Detects harmful spatial patterns (stripes, checkerboards, spirals)."""

    def __init__(
        self,
        fps: int,
        frame_size: tuple[int, int],
        params: PatternDetectionParams,
    ):
        """
        Args:
            fps: Video frames per second
            frame_size: (height, width) of frames
            params: Pattern detection parameters
        """
        self.fps = fps
        self.params = params

        height, width = frame_size
        if width > params.minimum_scalable_width:
            scale_percent = int(F32(params.scale_factor))  # float param, then int
            self.scale_size = (width * scale_percent // 100, height * scale_percent // 100)
        else:
            self.scale_size = (width, height)  # cv::Size order: (width, height)

        scaled_area = self.scale_size[0] * self.scale_size[1]
        self.safe_area = int(F32(scaled_area) * F32(params.area_proportion))
        self.frame_size_scaled = scaled_area
        self.area_threshold = F32(F32(F32(self.safe_area) / F32(scaled_area)) * F32(100))

        self.frame_time_thresh = int(F32(fps) * F32(params.time_threshold))
        # Only every Nth frame runs the DFT pipeline (C++ m_patternThrottleStride)
        self.throttle_stride = max(1, (self.frame_time_thresh + 4) // 5)
        self.window = FpsFrameWindow(self.frame_time_thresh)
        self.pattern_frame_count = Counter()

        self.center_point = (self.scale_size[0] // 2, self.scale_size[1] // 2)

        self._is_fail = False
        self.pattern_fail_frames = 0

        # Per-frame metrics, as C++ writes them when IRIS_PATTERN_METRICS is set
        self._metrics_file: TextIO | None = None
        metrics_path = os.environ.get("IRIS_PATTERN_METRICS")
        if metrics_path:
            self.enable_metrics_dump(metrics_path)

    def enable_metrics_dump(self, path: str) -> None:
        """Write one CSV line of detection metrics per frame to ``path``."""
        self.close_metrics_dump()
        try:
            self._metrics_file = open(path, "w", newline="")
            self._metrics_file.write(
                "frame,area,areaThreshold,nComponents,minStripes,"
                "lumDiff,lumDiffThreshold,harmful,patternFrameResult\n"
            )
        except OSError:
            # Like C++: metrics stay disabled and the analysis goes on
            self.close_metrics_dump()

    def close_metrics_dump(self) -> None:
        if self._metrics_file is not None:
            self._metrics_file.close()
            self._metrics_file = None

    def check_frame(
        self,
        luminance_frame: np.ndarray,
        frame_pos: int,
        data: FrameData,
        bgr_frame: np.ndarray | None = None,
    ) -> None:
        """
        Check a frame for harmful patterns.

        Args:
            luminance_frame: Relative luminance (H, W) float32
            frame_pos: Frame index passed by the analyser
            data: FrameData to update with results
            bgr_frame: Original BGR frame, used for colourful patterns
        """
        self.window.add_frame()
        harmful = False
        pattern = Pattern()
        lum_diff = F32(0)

        if frame_pos % self.throttle_stride == 0:
            pattern = self.detect_pattern(luminance_frame, bgr_frame)
            lum_diff = F32(pattern.avg_light_luminance - pattern.avg_dark_luminance)
            if (
                pattern.area >= self.area_threshold
                and pattern.n_components >= self.params.min_stripes
                and lum_diff >= F32(self.params.luminance_difference)
            ):
                harmful = True
                data.pattern_area = proportion_to_percentage(F32(pattern.area / F32(100)))
                data.pattern_detected_lines = pattern.n_components
                data.pattern_lum_diff = float(lum_diff)

        self.pattern_frame_count.update_current(harmful)
        self._check_frame_count(data)

        if self._metrics_file is not None:
            # std::ostream default formatting: 6 significant digits
            self._metrics_file.write(
                f"{frame_pos},{float(pattern.area):g},{float(self.area_threshold):g},"
                f"{pattern.n_components},{self.params.min_stripes},{float(lum_diff):g},"
                f"{float(F32(self.params.luminance_difference)):g},{int(harmful)},"
                f"{int(data.pattern_frame_result)}\n"
            )

    def _check_frame_count(self, data: FrameData) -> None:
        """A frame fails while two or more harmful frames are in the window."""
        if self.pattern_frame_count.current >= MIN_HARMFUL_FRAMES_IN_WINDOW:
            data.pattern_frame_result = PatternResult.Fail
            self._is_fail = True
            self.pattern_fail_frames += 1
        else:
            data.pattern_frame_result = PatternResult.Pass

        for _ in range(self.window.frames_to_remove):
            self.pattern_frame_count.update_passed()

    # -- detection ---------------------------------------------------------

    def detect_pattern(
        self, luminance_frame: np.ndarray, bgr_frame: np.ndarray | None = None
    ) -> Pattern:
        """Analyse one frame (``detectPattern``)."""
        # INTER_AREA, as upstream intends. Upstream 6b901de passes the flag in
        # fx by mistake and gets INTER_LINEAR (tools/cpp_reference/UPSTREAM_ISSUES.md U-01).
        luminance = cv2.resize(luminance_frame, self.scale_size, interpolation=cv2.INTER_AREA)
        area, mask = self._has_pattern(luminance)
        if not area > F32(self.params.relevant_area) or mask is None:
            return Pattern()

        n_components, light, dark = self._get_pattern_components(luminance, mask)
        if n_components < self.params.min_stripes and bgr_frame is not None:
            n_components, light, dark, luminance = self._color_fallback(
                bgr_frame, mask, n_components, light, dark, luminance
            )

        avg_light = F32(cv2.mean(luminance, mask=light)[0])
        avg_dark = F32(cv2.mean(luminance, mask=dark)[0])
        return Pattern(
            area=area,
            n_components=n_components,
            avg_light_luminance=avg_light,
            avg_dark_luminance=avg_dark,
            luminance_difference=F32(avg_light - avg_dark),
        )

    def _color_fallback(self, bgr_frame, mask, n_components, light, dark, luminance):
        """Count components per colour channel when luminance merges stripes.

        Only for colourful frames, and only adopted when the count clears a
        higher bar than ``min_stripes``.
        """
        # INTER_AREA for the same reason as in detect_pattern
        scaled_bgr = cv2.resize(bgr_frame, self.scale_size, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(scaled_bgr, cv2.COLOR_BGR2HSV)
        hsv_channels = cv2.split(hsv)
        sat_mean, sat_std = cv2.meanStdDev(hsv_channels[1])
        is_colorful = (
            sat_mean[0][0] > COLORFUL_SATURATION_MEAN_THRESHOLD
            and sat_std[0][0] > COLORFUL_SATURATION_STDDEV_THRESHOLD
        )
        if not is_colorful:
            return n_components, light, dark, luminance

        bgr_channels = cv2.split(scaled_bgr)
        best = (n_components, light, dark, luminance)
        min_stripes = int(
            np.ceil(F32(COLOR_FALLBACK_STRIPES_MULTIPLIER * F32(self.params.min_stripes)))
        )
        for channel in (*bgr_channels, hsv_channels[1]):
            channel_float = channel.astype(np.float32) * NORMALIZE_8BIT_TO_FLOAT
            count, ch_light, ch_dark = self._get_pattern_components(channel_float, mask)
            if count > best[0]:
                best = (count, ch_light, ch_dark, channel_float)
            if best[0] >= min_stripes:
                break

        if best[0] >= min_stripes and best[0] > n_components:
            return best
        return n_components, light, dark, luminance

    def _has_pattern(self, luminance: np.ndarray) -> tuple[np.float32, np.ndarray | None]:
        """Return the pattern area (% of the frame) and the 0/1 pattern mask."""
        ft = FourierTransform(self.center_point)
        dft = ft.calculate_dft(luminance)
        shifted_dft = fft_shift(dft)
        magnitude = ft.get_magnitude(dft)

        stats = self._signal_statistics(magnitude, luminance, ft)
        if stats.area is not None:
            return stats.area, stats.mask
        assert stats.signal is not None

        peaks = find_peaks(
            stats.signal[: stats.signal.size // 2],
            F32(stats.prominence / PEAK_PARAM_RELAXATION_DIVISOR),
            F32(stats.amplitude / PEAK_PARAM_RELAXATION_DIVISOR),
            F32(stats.distance / PEAK_PARAM_RELAXATION_DIVISOR),
        )
        # getHarmonicPeaks returns the peaks unchanged
        if not peaks:
            return F32(0.0), None

        coords, intensities = ft.shift_peak_coords(shifted_dft, peaks)
        sfft = shifted_dft.copy()
        ft.clean_pattern(
            sfft,
            coords,
            intensities,
            max(intensities),
            F32(stats.amplitude / SMOOTH_VALUE_DIVISOR),
        )

        reconstructed = cv2.idft(fft_shift(sfft), flags=cv2.DFT_REAL_OUTPUT)
        reconstructed = _normalize(reconstructed, 0, 1)

        pattern_mask = self._highlight_pattern_area(reconstructed, luminance)
        if cv2.countNonZero(pattern_mask) < 1:
            return F32(0.0), None

        distance_mask, line_distance = ft.remove_noise_dm(_to_u8(pattern_mask))
        mask = ft.remove_noise_cd(_to_u8(distance_mask))
        mask, pixels = ft.fill_gaps(mask, line_distance)
        return _area_percentage(pixels, mask), mask

    @staticmethod
    def _signal_statistics(
        magnitude: np.ndarray, luminance: np.ndarray, ft: FourierTransform
    ) -> _SignalStats:
        """Thresholds for the peak search (``signalStatistics``)."""
        stats = _SignalStats()
        sig_median = median(magnitude)
        flat = magnitude.ravel()
        signal = np.delete(flat, int(np.argmax(flat)))  # drop the 0 Hz peak
        sig_maximum = float(signal.max())
        sig_average = cv2.mean(magnitude)[0]
        stats.distance = F32(max(magnitude.shape[0], magnitude.shape[1]))

        last_harmonic = F32(abs(float(sig_median) - sig_average) * float(ROUND_UP))
        lum8 = _to_u8(_normalize(luminance, 0, 255))
        n_colors = int(np.count_nonzero(np.bincount(lum8.ravel(), minlength=256)))
        padding = 1
        if n_colors < COLORSPACE_MAX_COLORS // FEW_COLORS_DIVISOR:
            # images with few colours have little noise
            padding = COLORSPACE_MAX_COLORS // (FEW_COLORS_DIVISOR * n_colors)
        last_harmonic = F32(np.ceil(F32(last_harmonic + F32(padding))))

        if n_colors == 1:  # blank frame
            stats.area = F32(0.0)
            return stats

        if n_colors < BINARY_IMAGE_MAX_COLORS:  # a binary image is its own mask
            binary = _scale_u8(_to_u8(luminance), COLORSPACE_MAX_COLORS)
            mask, pixels = ft.fill_gaps(binary, 1.0)
            stats.area = _area_percentage(pixels, mask)
            stats.mask = mask
            return stats

        stats.signal = signal
        stats.amplitude = F32(sig_maximum / float(last_harmonic))
        stats.prominence = F32(sig_maximum / float(F32(last_harmonic * ROUND_DOWN)))
        return stats

    @staticmethod
    def _highlight_pattern_area(ift: np.ndarray, luminance: np.ndarray) -> np.ndarray:
        """0/1 float map of where the reconstruction differs from the frame."""
        if ift.shape != luminance.shape:
            ift = cv2.resize(ift, (luminance.shape[1], luminance.shape[0]))
        abs_diff = cv2.absdiff(ift, luminance)
        thresholds = partitions_first_and_max(abs_diff, 10)
        threshold = thresholds[7]
        if (
            F32(thresholds[10] - thresholds[9]) > HALF_PRECISSION_MODIFIER
            and thresholds[9] > MINIMUM_HIGH_THRESHOLD
        ):
            threshold = F32(thresholds[10] * UPPER_HALF_PRECISSION_MODIFIER)
        if threshold < float(MINIMUM_HIGH_THRESHOLD) / 2.0:  # no pattern
            return np.zeros_like(abs_diff)
        _, thresh = cv2.threshold(abs_diff, float(threshold), 1, cv2.THRESH_BINARY)
        return thresh

    @staticmethod
    def _get_pattern_components(
        luminance: np.ndarray, pattern_mask: np.ndarray
    ) -> tuple[int, np.ndarray, np.ndarray]:
        """Count light and dark stripes inside the mask (``getPatternComponents``).

        Returns the count and the 8-bit light and dark component masks.
        """
        mask8 = _scale_u8(pattern_mask, COLORSPACE_MAX_COLORS)
        # OTSU works on at most 16 bits. The 0/1 mask is scaled directly;
        # upstream 6b901de normalises it with NORM_MINMAX, which turns a mask
        # covering the whole frame into zeros (UPSTREAM_ISSUES.md U-16).
        mask16 = np.where(pattern_mask > 0, BIT16_MAX, 0).astype(np.uint16)
        lum16 = _normalize(luminance, 0, BIT16_MAX, cv2.CV_16U)
        pattern = cv2.bitwise_and(lum16, mask16, mask=mask8)
        min_val, max_val, _, _ = cv2.minMaxLoc(pattern)
        _, light = cv2.threshold(pattern, min_val, max_val, cv2.THRESH_OTSU)
        dark = cv2.bitwise_not(light, mask=mask8)

        light8 = _to_u8(light)
        dark8 = _to_u8(dark)
        light_contours, _ = cv2.findContours(light8, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        dark_contours, _ = cv2.findContours(dark8, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        light_areas = [F32(cv2.contourArea(c)) for c in light_contours]
        dark_areas = [F32(cv2.contourArea(c)) for c in dark_contours]
        if not light_areas or not dark_areas:
            return 0, light8, dark8

        # Smaller contours are noise from the OTSU segmentation edges
        min_significant = F32(F32(cv2.countNonZero(mask8)) * MIN_SIGNIFICANT_AREA_RATIO)
        light_count = _count_components(light_areas, min_significant)
        dark_count = _count_components(dark_areas, min_significant)

        n_components = dark_count + light_count
        # Stripes come in balanced light/dark pairs; a lopsided count means
        # separate shapes on a plain background
        if light_count > 0 and dark_count > 0:
            balance = F32(F32(min(light_count, dark_count)) / F32(max(light_count, dark_count)))
            if balance < COMPONENT_BALANCE_RATIO_THRESHOLD:
                n_components = min(light_count, dark_count)
        return n_components, light8, dark8

    @property
    def is_fail(self) -> bool:
        """Check if pattern failure occurred."""
        return self._is_fail


def _count_components(areas: list[np.float32], min_significant: np.float32) -> int:
    """Count significant contours; skip the small ones when sizes are spread out."""
    parts = partitions_first_and_max(areas, 10)
    if parts[8] > 0 and F32(parts[7] / parts[8]) < UPPER_HALF_PRECISSION_MODIFIER:
        return sum(1 for a in areas if a >= parts[9] and a >= min_significant)
    return sum(1 for a in areas if a >= min_significant)
