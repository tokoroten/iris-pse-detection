"""Tests for the VideoAnalyser frame loop."""

import csv

import cv2
import numpy as np
import pytest

from iris_pse_detection.configuration import Configuration
from iris_pse_detection.video_analyser import VideoAnalyser

N_FRAMES = 12
FPS = 30


@pytest.fixture
def video_path(tmp_path):
    path = tmp_path / "grey.avi"
    # Uncompressed so every frame decodes and the frame count is exact
    writer = cv2.VideoWriter(str(path), 0, FPS, (64, 48))
    assert writer.isOpened()
    for i in range(N_FRAMES):
        writer.write(np.full((48, 64, 3), 10 * i, dtype=np.uint8))
    writer.release()
    return path


def _analyse(video_path, tmp_path, **kwargs):
    config = Configuration()
    config.results_path = str(tmp_path / "Results")
    analyser = VideoAnalyser(config)
    analyser.analyse_video(str(video_path), **kwargs)
    with open(analyser.frame_data_path, newline="") as f:
        return list(csv.DictReader(f))


def test_every_frame_is_analysed_from_frame_one(video_path, tmp_path):
    # Upstream 6b901de starts at Frame 2 and drops the last frame (U-02)
    rows = _analyse(video_path, tmp_path)
    assert [int(r["Frame"]) for r in rows] == list(range(1, N_FRAMES + 1))
    assert rows[0]["TimeStamp"] == "00:00:00.000000"


def test_frame_range_starts_at_start_frame(video_path, tmp_path):
    rows = _analyse(video_path, tmp_path, start_frame=3, end_frame=8)
    assert [int(r["Frame"]) for r in rows] == [4, 5, 6, 7, 8]
    # The first analysed frame has no previous frame to compare against
    assert float(rows[0]["AverageLuminance"]) > 0
    assert float(rows[0]["AverageLuminanceDiff"]) == 0
    assert float(rows[1]["AverageLuminanceDiff"]) != 0


def _report_frame_count(monkeypatch, count):
    """Make the container report ``count`` frames, as an estimate might."""
    original = VideoAnalyser._video_is_open

    def video_is_open(self, source_video, video):
        ok = original(self, source_video, video)
        self.video_info.frame_count = count
        return ok

    monkeypatch.setattr(VideoAnalyser, "_video_is_open", video_is_open)


def test_video_is_read_past_a_low_frame_count(video_path, tmp_path, monkeypatch, capsys):
    _report_frame_count(monkeypatch, 5)
    config = Configuration()
    config.results_path = str(tmp_path / "Results")
    result = VideoAnalyser(config).analyse_video(str(video_path))
    assert (result.total_frames, result.frame_start, result.frame_end) == (N_FRAMES, 0, N_FRAMES)
    assert "reports 5 frames but 12 could be read" in capsys.readouterr().err


def test_unknown_frame_count_reports_the_frames_read(video_path, tmp_path, monkeypatch):
    _report_frame_count(monkeypatch, 0)
    rows = _analyse(video_path, tmp_path)
    assert len(rows) == N_FRAMES


def test_unknown_frame_count_result(video_path, tmp_path, monkeypatch):
    _report_frame_count(monkeypatch, 0)
    config = Configuration()
    config.results_path = str(tmp_path / "Results")
    result = VideoAnalyser(config).analyse_video(str(video_path), start_frame=3)
    summary = (result.total_frames, result.frame_start, result.frame_end)
    assert summary == (N_FRAMES - 3, 3, N_FRAMES)


def test_requested_range_that_cannot_be_read_is_an_error(video_path, tmp_path, monkeypatch):
    # Passing on part of the requested range would hide the rest
    _report_frame_count(monkeypatch, 20)
    with pytest.raises(RuntimeError, match="Could only read frames 3 to 11"):
        _analyse(video_path, tmp_path, start_frame=3, end_frame=15)


def test_progress_covers_the_requested_range(video_path, tmp_path):
    progress = []
    _analyse(video_path, tmp_path, start_frame=3, end_frame=8, progress_callback=progress.append)
    assert progress == pytest.approx([20, 40, 60, 80, 100])
