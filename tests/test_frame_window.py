# Copyright (c) 2026 iris_pse_detection contributors
# SPDX-License-Identifier: MIT

"""Tests for the shared frame window and counter (C++ FpsFrameManager parity)."""

from iris_pse_detection.frame_window import Counter, FpsFrameWindow


class TestFpsFrameWindow:
    def test_fills_then_removes_one_per_frame(self):
        window = FpsFrameWindow(3)
        removed = []
        for _ in range(6):
            window.add_frame()
            removed.append(window.frames_to_remove)
        assert removed == [0, 0, 0, 1, 1, 1]
        assert window.current_frames == 3

    def test_current_frame_num_is_always_max(self):
        window = FpsFrameWindow(15)
        assert window.current_frame_num == 15
        window.add_frame()
        assert window.current_frame_num == 15

    def test_reset_counts_current_frame(self):
        window = FpsFrameWindow(3)
        for _ in range(5):
            window.add_frame()
        window.reset()
        assert window.frames_to_remove == 0
        assert window.current_frames == 1
        window.add_frame()
        window.add_frame()
        assert window.frames_to_remove == 0
        window.add_frame()
        assert window.frames_to_remove == 1


class TestCounter:
    def test_counts_flagged_frames(self):
        counter = Counter()
        assert [counter.update_current(f) for f in (True, False, True)] == [1, 1, 2]

    def test_sliding_window_matches_cpp_lag(self):
        # Same order as the detectors: add frame, then drop one once full.
        window, counter = FpsFrameWindow(3), Counter()
        currents = []
        for _ in range(8):
            window.add_frame()
            currents.append(counter.update_current(True))
            for _ in range(window.frames_to_remove):
                counter.update_passed()
        # Settles at max_frames + 2, as the C++ Counter does
        assert currents == [1, 2, 3, 4, 5, 5, 5, 5]

    def test_empty_counter_restarts(self):
        counter = Counter()
        counter.update_passed()
        assert counter.current == 0 and counter.passed == 0
        assert counter.update_current(True) == 1
