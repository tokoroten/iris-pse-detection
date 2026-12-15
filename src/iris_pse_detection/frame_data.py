# Copyright (c) 2026 iris_pse_detection contributors
# SPDX-License-Identifier: MIT
#
# Based on IRIS by Electronic Arts Inc.
# https://github.com/electronicarts/IRIS

"""Frame data structures for IRIS analysis."""

from dataclasses import dataclass

import numpy as np

from iris_pse_detection.result import FlashResult, PatternResult


def ms_to_timespan(ms: int) -> str:
    """Convert milliseconds to HH:MM:SS.ffffff like C++ ``msToTimeSpan``.

    C++ computes the seconds with ``fmodf`` in float, so e.g. 16033 ms gives
    "00:00:16.033001", not "00:00:16.033000".
    """
    seconds = float(np.fmod(np.float32(ms / 1000.0), np.float32(60)))
    minutes = (ms // (1000 * 60)) % 60
    hours = (ms // (1000 * 60 * 60)) % 24
    return f"{hours:02d}:{minutes:02d}:{seconds:09.6f}"


def _to_string(value: float) -> str:
    """``std::to_string(float)``: the float value with 6 decimals."""
    return f"{float(np.float32(value)):f}"


def proportion_to_percentage(proportion: float | np.floating) -> str:
    """Convert proportion (0-1) to a percentage string like C++ IRIS.

    C++ ``FrameData::proportionToPercentage`` multiplies in ``float``, formats
    with ``std::to_string`` (6 decimals) and truncates to 2 decimals, so
    66.6667 % becomes "66.66%", not "66.67%".
    """
    value = np.float32(np.float32(proportion) * np.float32(100))
    text = f"{float(value):f}"
    return text[: text.find(".") + 3] + "%"


@dataclass
class FrameData:
    """Data for a single analyzed frame."""
    frame: int = 0
    time_stamp_ms: str = "00:00:00.000000"
    time_stamp_val: int = 0  # milliseconds

    # Luminance data
    luminance_average: float = 0.0
    luminance_flash_area: str = "0.00%"
    average_luminance_diff: float = 0.0
    average_luminance_diff_acc: float = 0.0

    # Red saturation data
    red_average: float = 0.0
    red_flash_area: str = "0.00%"
    average_red_diff: float = 0.0
    average_red_diff_acc: float = 0.0

    # Transition counts
    luminance_transitions: int = 0
    red_transitions: int = 0

    # Extended fail counts
    luminance_extended_fail_count: int = 0
    red_extended_fail_count: int = 0

    # Results
    luminance_frame_result: FlashResult = FlashResult.Pass
    red_frame_result: FlashResult = FlashResult.Pass

    # Pattern data
    pattern_area: str = "0.00%"
    pattern_detected_lines: int = 0
    pattern_lum_diff: float = 0.0  # light minus dark luminance of a harmful pattern
    pattern_frame_result: PatternResult = PatternResult.Pass
    pattern_risk: float = 0.0

    @classmethod
    def create(cls, frame: int, time_ms: int) -> "FrameData":
        """Create a new FrameData with frame number and timestamp."""
        return cls(
            frame=frame,
            time_stamp_val=time_ms,
            time_stamp_ms=ms_to_timespan(time_ms),
        )

    def to_csv(self) -> str:
        """Convert to CSV row string."""
        return ",".join([
            str(self.frame),
            self.time_stamp_ms,
            _to_string(self.luminance_average),
            self.luminance_flash_area,
            _to_string(self.average_luminance_diff),
            _to_string(self.average_luminance_diff_acc),
            _to_string(self.red_average),
            self.red_flash_area,
            _to_string(self.average_red_diff),
            _to_string(self.average_red_diff_acc),
            str(self.luminance_transitions),
            str(self.red_transitions),
            str(self.luminance_extended_fail_count),
            str(self.red_extended_fail_count),
            str(int(self.luminance_frame_result)),
            str(int(self.red_frame_result)),
            self.pattern_area,
            str(self.pattern_detected_lines),
            _to_string(self.pattern_lum_diff),
            str(int(self.pattern_frame_result)),
        ])

    @staticmethod
    def csv_columns() -> str:
        """Get CSV header row."""
        columns = [
            "Frame",
            "TimeStamp",
            "AverageLuminance",
            "FlashAreaLuminance",
            "AverageLuminanceDiff",
            "AverageLuminanceDiffAcc",
            "AverageRed",
            "FlashAreaRed",
            "AverageRedDiff",
            "AverageRedDiffAcc",
            "LuminanceTransitions",
            "RedTransitions",
            "LuminanceExtendedFailCount",
            "RedExtendedFailCount",
            "LuminanceFrameResult",
            "RedFrameResult",
            "PatternArea",
            "PatternDetectedLines",
            "PatternLumDiff",
            "PatternFrameResult",
        ]
        return ",".join(columns)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "Frame": self.frame,
            "TimeStampString": self.time_stamp_ms,
            "AverageLuminance": self.luminance_average,
            "FlashAreaLuminance": self.luminance_flash_area,
            "AverageLuminanceDiff": self.average_luminance_diff,
            "AverageLuminanceDiffAcc": self.average_luminance_diff_acc,
            "AverageRed": self.red_average,
            "FlashAreaRed": self.red_flash_area,
            "AverageRedDiff": self.average_red_diff,
            "AverageRedDiffAcc": self.average_red_diff_acc,
            "LuminanceTransitions": self.luminance_transitions,
            "RedTransitions": self.red_transitions,
            "LuminanceExtendedFailCount": self.luminance_extended_fail_count,
            "RedExtendedFailCount": self.red_extended_fail_count,
            "LuminanceFrameResult": int(self.luminance_frame_result),
            "RedFrameResult": int(self.red_frame_result),
            "PatternArea": self.pattern_area,
            "PatternDetectedLines": self.pattern_detected_lines,
            "PatternFrameResult": int(self.pattern_frame_result),
        }
