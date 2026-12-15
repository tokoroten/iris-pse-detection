# Copyright (c) 2026 iris_pse_detection contributors
# SPDX-License-Identifier: MIT
#
# Based on IRIS by Electronic Arts Inc.
# https://github.com/electronicarts/IRIS

"""Transition tracking for flash detection."""

from dataclasses import dataclass

from iris_pse_detection.configuration import TransitionTrackerParams
from iris_pse_detection.frame_data import FrameData
from iris_pse_detection.frame_window import Counter, FpsFrameWindow
from iris_pse_detection.result import FlashResult, TotalFlashIncidents


@dataclass
class FlashResults:
    """Possible flash result states."""
    pass_with_warning: bool = False
    flash_fail: bool = False
    extended_fail: bool = False


class TransitionTracker:
    """Tracks flash transitions and evaluates failure criteria."""

    FAIL_TIME_WINDOW = 1  # seconds
    EXTENDED_FAIL_SECONDS = 4  # seconds
    EXTENDED_FAIL_WINDOW = 5  # seconds

    def __init__(self, fps: int, params: TransitionTrackerParams):
        """
        Initialize transition tracker.

        Args:
            fps: Video frames per second
            params: Configuration parameters
        """
        self.fps = fps
        self.params = params

        # Transition counters
        self.luminance_transition_count = Counter()
        self.red_transition_count = Counter()

        # Extended failure counters
        self.luminance_extended_count = Counter()
        self.red_extended_count = Counter()

        # Results
        self.luminance_results = FlashResults()
        self.red_results = FlashResults()

        # Incident counts
        self.luminance_incidents = TotalFlashIncidents()
        self.red_incidents = TotalFlashIncidents()

        # Frame windows, registered in the same order as the C++ constructor
        self.fail_window = FpsFrameWindow(fps * self.FAIL_TIME_WINDOW)
        self.extended_seconds_window = FpsFrameWindow(fps * self.EXTENDED_FAIL_SECONDS)
        self.extended_window = FpsFrameWindow(fps * self.EXTENDED_FAIL_WINDOW)

    def add_frame(self) -> None:
        """Advance all frame windows (called once per frame)."""
        self.fail_window.add_frame()
        self.extended_seconds_window.add_frame()
        self.extended_window.add_frame()

    def set_transitions(
        self,
        lum_transition: bool,
        red_transition: bool,
        data: FrameData,
        frame_pos: int = 0,
    ) -> None:
        """
        Update transition counts for the current frame.

        Args:
            lum_transition: True if a luminance transition occurred
            red_transition: True if a red transition occurred
            data: Frame data to update
            frame_pos: Current frame position
        """
        self._update_counters(frame_pos)

        data.luminance_transitions = self.luminance_transition_count.update_current(lum_transition)
        data.red_transitions = self.red_transition_count.update_current(red_transition)

        # Update extended failure counts
        lum_count = self.luminance_transition_count.current
        lum_in_range = self.params.min_transitions <= lum_count <= self.params.max_transitions
        data.luminance_extended_fail_count = self.luminance_extended_count.update_current(
            lum_in_range
        )

        red_count = self.red_transition_count.current
        red_in_range = self.params.min_transitions <= red_count <= self.params.max_transitions
        data.red_extended_fail_count = self.red_extended_count.update_current(red_in_range)

    def evaluate_frame_moment(self, data: FrameData) -> None:
        """
        Evaluate if the current frame fails flash criteria.

        Args:
            data: Frame data to update with results
        """
        frames_in_four_seconds = self.extended_seconds_window.current_frame_num

        # Luminance evaluation
        if self.luminance_transition_count.current > self.params.max_transitions:
            # FAIL: max allowed transitions exceeded
            self.luminance_results.flash_fail = True
            data.luminance_frame_result = FlashResult.FlashFail
            self.luminance_incidents.flash_fail_frames += 1
        elif (
            self.luminance_extended_count.current >= frames_in_four_seconds
            and self.luminance_transition_count.current >= self.params.min_transitions
        ):
            # EXTENDED FAILURE
            self.luminance_results.extended_fail = True
            data.luminance_frame_result = FlashResult.ExtendedFail
            self.luminance_incidents.extended_fail_frames += 1
        elif self.luminance_transition_count.current >= self.params.warning_transitions:
            # WARNING
            self.luminance_results.pass_with_warning = True
            data.luminance_frame_result = FlashResult.PassWithWarning
            self.luminance_incidents.pass_with_warning_frames += 1

        # Red evaluation
        if self.red_transition_count.current > self.params.max_transitions:
            # FAIL: max allowed transitions exceeded
            self.red_results.flash_fail = True
            data.red_frame_result = FlashResult.FlashFail
            self.red_incidents.flash_fail_frames += 1
        elif (
            self.red_extended_count.current >= frames_in_four_seconds
            and self.red_transition_count.current >= self.params.min_transitions
        ):
            # EXTENDED FAILURE
            self.red_results.extended_fail = True
            data.red_frame_result = FlashResult.ExtendedFail
            self.red_incidents.extended_fail_frames += 1
        elif self.red_transition_count.current >= self.params.warning_transitions:
            # WARNING
            self.red_results.pass_with_warning = True
            data.red_frame_result = FlashResult.PassWithWarning
            self.red_incidents.pass_with_warning_frames += 1

    def _update_counters(self, frame_pos: int) -> None:
        """Update counters when frames exit time windows."""
        # Remove frames that exited 1-second window (0 or 1 frame)
        for _ in range(self.fail_window.frames_to_remove):
            self.luminance_transition_count.update_passed()
            self.red_transition_count.update_passed()

        # Remove frames that exited 5-second window (0 or 1 frame)
        for _ in range(self.extended_window.frames_to_remove):
            self.luminance_extended_count.update_passed()
            self.red_extended_count.update_passed()

    @property
    def flash_fail(self) -> bool:
        return self.luminance_results.flash_fail or self.red_results.flash_fail

    @property
    def extended_failure(self) -> bool:
        return self.luminance_results.extended_fail or self.red_results.extended_fail

    @property
    def lum_pass_with_warning(self) -> bool:
        return self.luminance_results.pass_with_warning

    @property
    def red_pass_with_warning(self) -> bool:
        return self.red_results.pass_with_warning
