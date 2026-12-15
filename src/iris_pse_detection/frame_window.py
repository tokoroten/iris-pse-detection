# Copyright (c) 2026 iris_pse_detection contributors
# SPDX-License-Identifier: MIT
#
# Based on IRIS by Electronic Arts Inc.
# https://github.com/electronicarts/IRIS

"""Sliding frame windows shared by the detectors.

These mirror two building blocks of the C++ original:

- :class:`FpsFrameWindow` is one manager of ``FpsFrameManager``
  (``FpsFrameManager.cpp``).
- :class:`Counter` is the cumulative counter used by ``TransitionTracker``
  and ``PatternDetection``.

Keeping a single implementation avoids the drift that caused issue #1, where
one detector reimplemented the window and removed the wrong number of frames.
"""

from collections import deque
from dataclasses import dataclass, field


class FpsFrameWindow:
    """A fixed-length frame window, like one manager of C++ ``FpsFrameManager``.

    Call :meth:`add_frame` once per video frame, before the detector uses the
    window. Once ``max_frames`` frames are in the window, every new frame
    pushes exactly one frame out (:attr:`frames_to_remove` is 0 or 1).
    """

    def __init__(self, max_frames: int):
        self.max_frames = max_frames
        self.current_frames = 0
        self.frames_to_remove = 0

    def add_frame(self) -> None:
        """Register a new frame (``FpsFrameManager::AddFrame``)."""
        if self.current_frames >= self.max_frames:
            self.frames_to_remove = 1
        else:
            self.frames_to_remove = 0
            self.current_frames += 1

    @property
    def current_frame_num(self) -> int:
        """Frames in the window (``GetCurrentFrameNum``).

        The C++ FPS manager always returns ``maxFrames``, not the number of
        frames seen so far.
        """
        return self.max_frames

    def reset(self) -> None:
        """Restart the window (``FpsFrameManager::ResetManager``).

        The frame being added when the reset happens counts as the first one.
        """
        self.frames_to_remove = 0
        self.current_frames = 1


@dataclass
class Counter:
    """Cumulative counter of flagged frames within a sliding window.

    ``count`` holds a running total per frame; ``passed`` is the total of the
    last frame that left the window, so ``current`` is the number of flagged
    frames still inside it. The seed ``0`` and the update order follow the C++
    ``Counter`` exactly, including its lag of up to two frames.
    """

    count: deque[int] = field(default_factory=lambda: deque([0]))
    current: int = 0
    passed: int = 0

    def update_current(self, flagged: bool) -> int:
        """Add the current frame and return the count inside the window."""
        if not self.count:
            # Real-time only in C++: after a big frame drop the window is empty
            self.count.append(int(flagged))
            self.current = int(flagged)
            return self.current

        self.count.append(self.count[-1] + int(flagged))
        self.current = self.count[-1] - self.passed
        return self.current

    def update_passed(self) -> None:
        """Drop the oldest frame from the window."""
        if self.count:
            self.passed = self.count.popleft()

        if not self.count:
            self.passed = 0
            self.current = 0
