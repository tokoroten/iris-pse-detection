# Copyright (c) 2026 iris_pse_detection contributors
# SPDX-License-Identifier: MIT

"""Regression tests for differences from C++ IRIS found in the Codex review."""

import json
import math

from iris_pse_detection.configuration import Configuration, _strip_json_comments
from iris_pse_detection.flash_detection import FlashDetection
from iris_pse_detection.frame_data import proportion_to_percentage
from iris_pse_detection.result import AnalysisResult
from iris_pse_detection.video_analyser import VideoAnalyser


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
