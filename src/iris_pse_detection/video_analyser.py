# Copyright (c) 2026 iris_pse_detection contributors
# SPDX-License-Identifier: MIT
#
# Based on IRIS by Electronic Arts Inc.
# https://github.com/electronicarts/IRIS

"""Video analyser for photosensitivity detection."""

import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from iris_pse_detection.configuration import Configuration
from iris_pse_detection.flash_detection import FlashDetection
from iris_pse_detection.frame_data import FrameData
from iris_pse_detection.pattern_detection import PatternDetection
from iris_pse_detection.result import AnalysisResult, Result


@dataclass
class VideoInfo:
    """Video metadata."""
    fps: int = 0
    frame_count: int = 0
    duration: float = 0.0
    frame_size: tuple[int, int] = (0, 0)  # (width, height)
    start_frame: int = 0
    end_frame: int = -1  # -1: no limit (frame count unknown)
    end_requested: bool = False  # end_frame came from the caller, not the metadata


class VideoAnalyser:
    """
    Main video analyser for photosensitivity detection.

    Analyzes video frames for flash and pattern hazards that could
    trigger photosensitive seizures.
    """

    def __init__(self, config: Configuration | None = None):
        """
        Initialize video analyser.

        Args:
            config: Configuration parameters (uses defaults if None)
        """
        print("WARNING: This output report is for informational purposes only "
              "and should not be used as certification or validation of "
              "compliance with any legal, regulatory or other requirements")

        self.config = config or Configuration()
        self.video_info = VideoInfo()

        self._flash_detection: FlashDetection | None = None
        self._pattern_detection: PatternDetection | None = None

        # Output paths
        self._result_json_path: str = ""
        self._frame_data_json_path: str = ""
        self._frame_data_path: str = ""

    def analyse_video(
        self,
        source_video: str,
        output_json: bool = False,
        progress_callback: Callable[[float], None] | None = None,
        start_frame: int | None = None,
        end_frame: int | None = None,
    ) -> Result:
        """
        Analyze a video file for photosensitivity hazards.

        Args:
            source_video: Path to video file
            output_json: If True, save results to JSON files
            progress_callback: Optional callback(progress: float) for updates
            start_frame: First frame position to analyse (C++ ``SetStartFrame``)
            end_frame: Frame position to stop before (C++ ``SetEndFrame``).
                Must be below the frame count. Without it the video is read
                to the end, whatever frame count the container reports.

        Raises:
            RuntimeError: The video cannot be read, or the requested range
                could not be read to its end.

        Returns:
            Result with analysis outcome
        """
        video = cv2.VideoCapture(source_video)

        if not self._video_is_open(source_video, video):
            raise RuntimeError(f"Could not open video: {source_video}")

        try:
            self._set_video_frame_range(start_frame, end_frame)
        except ValueError:
            video.release()
            raise
        if self.video_info.start_frame > 0:
            video.set(cv2.CAP_PROP_POS_FRAMES, self.video_info.start_frame)

        if self.video_info.fps <= 0:
            video.release()
            raise RuntimeError(
                f"Could not determine the frame rate of {source_video}; "
                "every time window depends on it"
            )

        # The C++ build's OpenCV (vcpkg) has no Intel IPP, and the IPP code
        # paths in OpenCV-Python round differently enough to change pattern
        # results, so IPP is switched off for the analysis and restored after.
        use_ipp = cv2.ipp.useIPP()
        cv2.ipp.setUseIPP(False)
        try:
            self._init(source_video, output_json)
            self._set_optimal_cv_threads(self.video_info.frame_size)

            # The first frame is analysed as position start (CSV "Frame"
            # start + 1) and the loop runs to the end of the range. Upstream
            # 6b901de starts one position late and drops the last frame
            # (tools/cpp_reference/UPSTREAM_ISSUES.md U-02).
            num_frames = self.video_info.start_frame
            ret, frame = video.read()
            if not ret or frame is None:
                raise RuntimeError("Could not read first frame")
            # Only a requested end limits the loop. The container's frame
            # count can be an estimate: C++ stops there and can leave the end
            # of the video unanalysed; the port reads to the end of the video.
            end = self.video_info.end_frame if self.video_info.end_requested else -1
            assert self._flash_detection is not None
            self._flash_detection.start_frame = num_frames

            last_percentage = 0

            print("Video analysis started")
            start_time = time.time()

            # Data collection
            all_frame_data: list[FrameData] = []
            non_pass_data: list[FrameData] = []

            # Open CSV file for writing
            csv_path = Path(self._frame_data_path)
            csv_path.parent.mkdir(parents=True, exist_ok=True)

            # LF line endings on every platform, like the C++ data logger
            with open(csv_path, "w", newline="\n") as csv_file:
                csv_file.write(FrameData.csv_columns() + "\n")

                while ret and frame is not None and (end < 0 or num_frames < end):
                    # Create frame data
                    time_ms = int(1000.0 * num_frames / self.video_info.fps)
                    data = FrameData.create(num_frames + 1, time_ms)

                    # Resize if enabled
                    if self.config.frame_resize_enabled:
                        frame = cv2.resize(frame, self.video_info.frame_size)

                    # Analyze frame
                    self._analyse_frame(frame, num_frames, data)

                    # Write to CSV
                    csv_file.write(data.to_csv() + "\n")

                    # Collect for JSON
                    if output_json:
                        all_frame_data.append(data)
                        if (
                            int(data.luminance_frame_result) > 0
                            or int(data.red_frame_result) > 0
                            or int(data.pattern_frame_result) > 0
                        ):
                            non_pass_data.append(data)

                    # Update progress
                    num_frames += 1
                    # Some containers report no frame count: skip progress then
                    if self.video_info.frame_count > 0:
                        analysed = num_frames - self.video_info.start_frame
                        progress = min(100.0, analysed / self.video_info.frame_count * 100)
                        if progress_callback:
                            progress_callback(progress)

                        if int(progress) % 10 == 0 and int(progress) != last_percentage:
                            last_percentage = int(progress)
                            print(f"Analysed {last_percentage}%")

                    # Read next frame
                    ret, frame = video.read()

            end_time = time.time()
            elapsed_ms = int((end_time - start_time) * 1000)
            print("Video analysis ended")
            self._check_frames_read(num_frames)
            print(f"Elapsed time: {elapsed_ms} ms")

            # Build result
            result = self._build_result(elapsed_ms)

            # Output overall result
            if result.overall_result == AnalysisResult.Fail:
                print("Video Overall Result: FAIL")
            elif result.overall_result == AnalysisResult.PassWithWarning:
                print("Video Overall Result: PASS WITH WARNING")
            else:
                print("Video Overall Result: PASS")

            # Write JSON if requested
            if output_json:
                self._serialize_results(result, all_frame_data, non_pass_data)

            return result

        finally:
            self._deinit()
            video.release()
            cv2.ipp.setUseIPP(use_ipp)

    def _init(self, video_path: str, output_json: bool) -> None:
        """Initialize detection components."""
        # Apply frame resize if enabled
        frame_size = self.video_info.frame_size
        if self.config.frame_resize_enabled:
            prop = self.config.frame_resize_proportion
            print(f"Resizing frames at: {prop * 100}%")
            frame_size = (
                # float multiplication as in C++
                int(np.float32(frame_size[0]) * np.float32(prop)),
                int(np.float32(frame_size[1]) * np.float32(prop)),
            )
            self.video_info.frame_size = frame_size

        # Initialize flash detection
        # Note: frame_size for detection is (height, width)
        detection_size = (frame_size[1], frame_size[0])
        self._flash_detection = FlashDetection(
            fps=self.video_info.fps,
            frame_size=detection_size,
            config=self.config,
        )

        # Initialize pattern detection if enabled
        if self.config.pattern_detection_enabled:
            self._pattern_detection = PatternDetection(
                fps=self.video_info.fps,
                frame_size=detection_size,
                params=self.config.get_pattern_detection_params(),
            )

        # Set up output paths
        video_filename = Path(video_path).name
        results_dir = Path(self.config.results_path) / video_filename
        results_dir.mkdir(parents=True, exist_ok=True)

        self._frame_data_path = str(results_dir / "framedata.csv")

        if output_json:
            self._result_json_path = str(results_dir / "result.json")
            self._frame_data_json_path = str(results_dir / "frameData.json")

        print(f"Pattern Detection: {self.config.pattern_detection_enabled}")
        print(f"Frame Resize: {self.config.frame_resize_enabled}")
        print(f"Safe Area Proportion: {self.config.area_proportion}")
        print(f"Write json file: {output_json}")

    def _deinit(self) -> None:
        """Clean up detection components."""
        if self._pattern_detection is not None:
            self._pattern_detection.close_metrics_dump()
        self._flash_detection = None
        self._pattern_detection = None

    def _analyse_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        data: FrameData,
    ) -> None:
        """
        Analyze a single frame.

        Args:
            frame: BGR frame from video
            frame_index: Frame number
            data: FrameData to populate with results
        """
        assert self._flash_detection is not None

        # Flash detection
        self._flash_detection.set_current_frame(frame)
        self._flash_detection.analyse_frame(frame_index, data)

        # Pattern detection
        if self._pattern_detection is not None and self._flash_detection is not None:
            # Get luminance frame from flash detection
            luminance = self._flash_detection.luminance.current_frame
            if luminance is not None:
                self._pattern_detection.check_frame(
                    luminance, frame_index, data, bgr_frame=frame
                )

    def _check_frames_read(self, num_frames: int) -> None:
        """Compare the frames read with the range and fix up the frame count.

        ``num_frames`` is the position after the last analysed frame.
        """
        info = self.video_info
        if info.end_requested:
            if num_frames < info.end_frame:
                # Passing on a range that was not fully read would hide content
                raise RuntimeError(
                    f"Could only read frames {info.start_frame} to {num_frames - 1} "
                    f"of the requested range {info.start_frame} to {info.end_frame - 1}"
                )
            return
        if num_frames == info.end_frame:
            return
        if info.end_frame >= 0:
            print(
                f"WARNING: the video reports {info.end_frame} frames but "
                f"{num_frames} could be read; the result covers the frames read",
                file=sys.stderr,
            )
        # The result describes what was analysed (also when no count was reported)
        info.end_frame = num_frames
        info.frame_count = num_frames - info.start_frame
        info.duration = num_frames / info.fps

    def _video_is_open(self, source_video: str, video: cv2.VideoCapture) -> bool:
        """Check if video is open and get metadata."""
        if not video.isOpened():
            print(f"Error: Video {source_video} could not be opened")
            return False

        self.video_info.fps = self._get_video_fps(video.get(cv2.CAP_PROP_FPS))
        self.video_info.frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_info.frame_size = (
            int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self.video_info.duration = (
            self.video_info.frame_count / self.video_info.fps
            if self.video_info.fps > 0
            else 0
        )

        print(f"Video: {source_video} opened successfully")
        print(f"Video FPS: {self.video_info.fps}")
        print(f"Total frames: {self.video_info.frame_count}")
        print(f"Video resolution: {self.video_info.frame_size[0]}x{self.video_info.frame_size[1]}")
        print(f"Duration: {self.video_info.duration:.2f}s")

        return True

    def _set_video_frame_range(self, start_frame: int | None, end_frame: int | None) -> None:
        """Validate the analysed range (C++ ``SetVideoFrameRange``).

        The frame count afterwards is the length of the range, as in C++.
        """
        info = self.video_info
        total = info.frame_count
        # -1 means "not set", as in C++
        start_frame = None if start_frame == -1 else start_frame
        end_frame = None if end_frame == -1 else end_frame
        start = 0 if start_frame is None else start_frame
        if start < 0 or (start_frame is not None and total > 0 and start >= total):
            raise ValueError("Start frame is greater than the total number of frames in video")
        if end_frame is None:
            end = total if total > 0 else -1
        elif end_frame < 0 or (total > 0 and end_frame >= total):
            raise ValueError("End frame is greater than the total number of frames in video")
        else:
            end = end_frame
        if 0 <= end <= start:
            # C++ would go on with a negative frame count; reject instead
            raise ValueError("End frame must be greater than the start frame")
        info.start_frame, info.end_frame = start, end
        info.end_requested = end_frame is not None
        if end >= 0:
            info.frame_count = end - start

    @staticmethod
    def _get_video_fps(raw_fps: float) -> int:
        """Convert the container frame rate to the integer FPS used for analysis.

        The C++ original reads ``avg_frame_rate`` with FFmpeg and rounds it
        (``round(num / (float)den)``), so 29.97 fps becomes 30. Truncating
        with ``int()`` would give 29 and shift every time window.
        ``math.floor(x + 0.5)`` matches ``std::round`` for positive values
        (Python's ``round`` rounds halves to even).
        """
        if not math.isfinite(raw_fps) or raw_fps <= 0:
            return 0
        # C++ divides in float: round to float32 first (29.499999 -> 29.5 -> 30)
        return int(math.floor(float(np.float32(raw_fps)) + 0.5))

    def _set_optimal_cv_threads(self, frame_size: tuple) -> None:
        """Set optimal OpenCV thread count based on resolution."""
        import os

        max_threads = os.cpu_count() or 1
        height = frame_size[1]

        if height <= 1080:
            num_threads = 6
        else:
            num_threads = min(10, 6 + (height - 1080) // 270)

        threads_used = min(max_threads, num_threads)
        cv2.setNumThreads(threads_used)
        print(f"Number of threads used: {threads_used}")

    def _build_result(self, elapsed_ms: int) -> Result:
        """Build final result from detection components."""
        assert self._flash_detection is not None

        result = Result()
        result.video_len = self.video_info.duration * 1000
        result.analysis_time = elapsed_ms
        result.total_frames = self.video_info.frame_count
        result.frame_start = self.video_info.start_frame
        result.frame_end = max(self.video_info.end_frame, 0)

        # Flash results
        if self._flash_detection.flash_fail:
            result.overall_result = AnalysisResult.Fail

            # Determine specific failure type
            if self._flash_detection.luminance_incidents.flash_fail_frames > 0:
                result.results.append(AnalysisResult.LuminanceFlashFailure)
            if self._flash_detection.luminance_incidents.extended_fail_frames > 0:
                result.results.append(AnalysisResult.LuminanceExtendedFlashFailure)
            if self._flash_detection.red_incidents.flash_fail_frames > 0:
                result.results.append(AnalysisResult.RedFlashFailure)
            if self._flash_detection.red_incidents.extended_fail_frames > 0:
                result.results.append(AnalysisResult.RedExtendedFlashFailure)

        elif self._flash_detection.extended_failure:
            result.overall_result = AnalysisResult.Fail
            if self._flash_detection.luminance_incidents.extended_fail_frames > 0:
                result.results.append(AnalysisResult.LuminanceExtendedFlashFailure)
            if self._flash_detection.red_incidents.extended_fail_frames > 0:
                result.results.append(AnalysisResult.RedExtendedFlashFailure)

        elif (
            self._flash_detection.transition_tracker.lum_pass_with_warning
            or self._flash_detection.transition_tracker.red_pass_with_warning
        ):
            # Like C++ FlashDetection::setResult: the warning is reported in
            # overall_result and the incident counts, not in results
            result.overall_result = AnalysisResult.PassWithWarning

        # Copy incident counts
        result.total_luminance_incidents = self._flash_detection.luminance_incidents
        result.total_red_incidents = self._flash_detection.red_incidents

        # Pattern results
        if self._pattern_detection is not None and self._pattern_detection.is_fail:
            result.overall_result = AnalysisResult.Fail
            result.results.append(AnalysisResult.PatternFailure)
            result.pattern_fail_frames = self._pattern_detection.pattern_fail_frames

        return result

    def _serialize_results(
        self,
        result: Result,
        all_frame_data: list[FrameData],
        non_pass_data: list[FrameData],
    ) -> None:
        """Write results to JSON files."""
        # Result JSON
        result_dict = result.to_dict()
        with open(self._result_json_path, "w") as f:
            json.dump(result_dict, f, indent=2)
        print(f"Results Json written to {self._result_json_path}")

        # Frame data JSON
        frame_data_dict = {
            "NonPassFrameData": [d.to_dict() for d in non_pass_data],
            "LineGraphFrameData": [
                {
                    "Frame": d.frame,
                    "LuminanceTransitions": d.luminance_transitions,
                    "RedTransitions": d.red_transitions,
                    "LuminanceFrameResult": int(d.luminance_frame_result),
                    "RedFrameResult": int(d.red_frame_result),
                    "PatternFrameResult": int(d.pattern_frame_result),
                }
                for d in all_frame_data
            ],
        }
        with open(self._frame_data_json_path, "w") as f:
            json.dump(frame_data_dict, f, indent=2)
        print(f"Frame Data Json written to {self._frame_data_json_path}")

    @property
    def result_json_path(self) -> str:
        """Get result JSON file path."""
        return self._result_json_path

    @property
    def frame_data_json_path(self) -> str:
        """Get frame data JSON file path."""
        return self._frame_data_json_path

    @property
    def frame_data_path(self) -> str:
        """Get frame data CSV file path."""
        return self._frame_data_path
