# Copyright (c) 2026 iris_pse_detection contributors
# SPDX-License-Identifier: MIT

"""Tests for Configuration class."""

import numpy as np
import pytest

from iris_pse_detection.configuration import (
    DEFAULT_SRGB_VALUES,
    Configuration,
    FlashParams,
    PatternDetectionParams,
    TransitionTrackerParams,
)


class TestConfiguration:
    """Test Configuration class."""

    def test_default_values(self):
        """Test default configuration values."""
        config = Configuration()

        # Luminance defaults
        assert config.luminance_flash_threshold == 0.1
        assert config.luminance_dark_threshold == 0.8

        # Red saturation defaults
        assert config.red_flash_threshold == 20.0
        assert config.red_dark_threshold == 321.0

        # Area proportion
        assert config.area_proportion == 0.25

        # Transition tracker defaults
        assert config.max_transitions == 6
        assert config.min_transitions == 4
        assert config.extended_fail_seconds == 4
        assert config.extended_fail_window == 5
        assert config.warning_transitions == 4

        # Pattern detection defaults
        assert config.pattern_detection_enabled is False

    def test_srgb_values_loaded(self):
        """Test sRGB lookup table is loaded correctly."""
        config = Configuration()

        assert len(config.srgb_values) == 256
        assert config.srgb_values[0] == 0.0
        assert config.srgb_values[255] == 1.0
        assert config.srgb_values.dtype == np.float32

    def test_get_luminance_params(self):
        """Test getting luminance parameters."""
        config = Configuration()
        params = config.get_luminance_params()

        assert isinstance(params, FlashParams)
        assert params.flash_threshold == 0.1
        assert params.area_proportion == 0.25
        assert params.dark_threshold == 0.8

    def test_get_red_saturation_params(self):
        """Test getting red saturation parameters."""
        config = Configuration()
        params = config.get_red_saturation_params()

        assert isinstance(params, FlashParams)
        assert params.flash_threshold == 20.0
        assert params.area_proportion == 0.25
        assert params.dark_threshold == 321.0

    def test_get_transition_tracker_params(self):
        """Test getting transition tracker parameters."""
        config = Configuration()
        params = config.get_transition_tracker_params()

        assert isinstance(params, TransitionTrackerParams)
        assert params.max_transitions == 6
        assert params.min_transitions == 4

    def test_get_pattern_detection_params(self):
        """Test getting pattern detection parameters."""
        config = Configuration()
        params = config.get_pattern_detection_params()

        assert isinstance(params, PatternDetectionParams)
        assert params.min_stripes == 8
        assert params.relevant_area == 15.0
        assert params.luminance_difference == 0.8


class TestDefaultSrgbValues:
    """Test DEFAULT_SRGB_VALUES constant."""

    def test_length(self):
        """Test sRGB LUT has 256 entries."""
        assert len(DEFAULT_SRGB_VALUES) == 256

    def test_range(self):
        """Test sRGB values are in valid range."""
        assert all(0 <= v <= 1 for v in DEFAULT_SRGB_VALUES)

    def test_monotonic(self):
        """Test sRGB values are monotonically increasing."""
        for i in range(1, len(DEFAULT_SRGB_VALUES)):
            assert DEFAULT_SRGB_VALUES[i] >= DEFAULT_SRGB_VALUES[i - 1]

    def test_endpoints(self):
        """Test sRGB LUT endpoints."""
        assert DEFAULT_SRGB_VALUES[0] == 0
        assert DEFAULT_SRGB_VALUES[255] == 1


class TestFromJson:
    """Loading appsettings.json."""

    def _load(self, tmp_path, data):
        import json

        (tmp_path / "appsettings.json").write_text(json.dumps(data), encoding="utf-8")
        return Configuration.from_json(str(tmp_path))

    def test_values_are_read(self, tmp_path):
        config = self._load(tmp_path, {
            "PatternDetection": {"MinStripes": 10.0, "LuminanceDifference": 0.5},
            "VideoAnalyser": {"PatternDetectionEnabled": True},
        })
        assert config.pattern_min_stripes == 10
        assert isinstance(config.pattern_min_stripes, int)
        assert config.pattern_luminance_difference == 0.5
        assert config.pattern_detection_enabled is True

    def test_missing_sections_keep_defaults(self, tmp_path):
        config, default = self._load(tmp_path, {}), Configuration()
        assert config.get_pattern_detection_params() == default.get_pattern_detection_params()
        assert config.get_luminance_params() == default.get_luminance_params()
        assert config.results_path == default.results_path

    @pytest.mark.parametrize("value", [None, "0.8", True, [0.8], float("nan")])
    def test_a_threshold_that_is_not_a_number_is_rejected(self, tmp_path, value):
        # null would become NaN, and a NaN threshold never fires
        with pytest.raises(ValueError, match="PatternDetection.LuminanceDifference"):
            self._load(tmp_path, {"PatternDetection": {"LuminanceDifference": value}})

    def test_a_flag_that_is_not_a_bool_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="VideoAnalyser.PatternDetectionEnabled"):
            self._load(tmp_path, {"VideoAnalyser": {"PatternDetectionEnabled": "false"}})

    def test_srgb_values_must_be_256_numbers(self, tmp_path):
        with pytest.raises(ValueError, match="sRGBValues"):
            self._load(tmp_path, {"FlashDetection": {"sRGBValues": [0.0, 1.0]}})
