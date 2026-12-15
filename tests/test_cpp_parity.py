# Copyright (c) 2026 iris_pse_detection contributors
# SPDX-License-Identifier: MIT

"""Regression tests for differences from C++ IRIS found in the Codex review."""

import json
import math

import numpy as np

from iris_pse_detection import pattern_detection
from iris_pse_detection.configuration import Configuration, _strip_json_comments
from iris_pse_detection.flash_detection import FlashDetection
from iris_pse_detection.frame_data import proportion_to_percentage
from iris_pse_detection.pattern_detection import PatternDetection
from iris_pse_detection.result import AnalysisResult
from iris_pse_detection.video_analyser import VideoAnalyser


class TestSimilarContours:
    """M-04: like C++, contour 0 is compared against but never seeds a group."""

    def test_contour_zero_does_not_seed_a_group(self, monkeypatch):
        # Contour 0 is similar to every other contour; the others are not
        # similar to each other. Seeding from 0 would give a group of 6.
        contours = [np.array([[[i, i]]], dtype=np.int32) for i in range(6)]

        def fake_match_shapes(a, b, method, parameter):
            ids = {int(a[0, 0, 0]), int(b[0, 0, 0])}
            return 0.0 if 0 in ids else 1.0

        monkeypatch.setattr(pattern_detection.cv2, "matchShapes", fake_match_shapes)
        detection = PatternDetection(30, (180, 320), Configuration().get_pattern_detection_params())

        _, n_components = detection._get_similar_contours(contours)

        assert n_components == 2  # seed i (i >= 1) plus contour 0


class TestResultWarning:
    """M-08: a warning sets overall_result but is not listed in results."""

    def _analyser(self) -> VideoAnalyser:
        analyser = VideoAnalyser(Configuration())
        analyser._flash_detection = FlashDetection(30, (10, 10), Configuration())
        return analyser

    def test_warning_only(self):
        analyser = self._analyser()
        analyser._flash_detection.transition_tracker.luminance_results.pass_with_warning = True

        result = analyser._build_result(0)

        assert result.overall_result == AnalysisResult.PassWithWarning
        assert result.results == []


class TestVideoFpsEdgeCases:
    """M-07: unusable frame rates are reported as 0 instead of crashing."""

    def test_nan_and_negative(self):
        assert VideoAnalyser._get_video_fps(math.nan) == 0
        assert VideoAnalyser._get_video_fps(math.inf) == 0
        assert VideoAnalyser._get_video_fps(-30.0) == 0


class TestPercentage:
    """L-07: truncate to two decimals like C++ std::to_string + substr."""

    def test_truncates_instead_of_rounding(self):
        assert proportion_to_percentage(2 / 3) == "66.66%"
        assert proportion_to_percentage(0.24999) == "24.99%"
        assert proportion_to_percentage(1 / 3) == "33.33%"

    def test_exact_values(self):
        assert proportion_to_percentage(0.0) == "0.00%"
        assert proportion_to_percentage(0.25) == "25.00%"
        assert proportion_to_percentage(1.0) == "100.00%"


class TestJsonComments:
    """L-11: comments are removed only outside strings."""

    def test_keeps_double_slash_inside_strings(self):
        text = '{\n  "ResultsPath": "//server/share/results/" // trailing comment\n}'
        assert json.loads(_strip_json_comments(text)) == {
            "ResultsPath": "//server/share/results/"
        }

    def test_block_comments_and_escaped_quotes(self):
        text = '{ /* block\n comment */ "a": "x\\" // y", "b": 1 // c\n}'
        assert json.loads(_strip_json_comments(text)) == {"a": 'x" // y', "b": 1}

    def test_original_appsettings_style(self):
        text = '{\n  "PatternDetection": {\n    "MinStripes": 6, //min stripes\n  ' \
               '  "AreaProportion": 0.25\n  }\n}'
        assert json.loads(_strip_json_comments(text)) == {
            "PatternDetection": {"MinStripes": 6, "AreaProportion": 0.25}
        }


class TestMissingConfig:
    """M-12: a missing appsettings.json falls back to defaults with a warning."""

    def test_warns_and_uses_defaults(self, tmp_path, capsys):
        config = Configuration.from_json(str(tmp_path))

        assert "not found" in capsys.readouterr().out
        assert config.pattern_min_stripes == Configuration().pattern_min_stripes
