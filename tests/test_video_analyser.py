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
