# IRIS-PSE-Detection Usage Guide

IRIS-PSE-Detection is a Python port of EA's [IRIS](https://github.com/electronicarts/IRIS) and follows upstream commit 6b901de. [Differences from the C++ IRIS](#differences-from-the-c-iris) lists where the port behaves differently on purpose.

## Basic Usage

### Command Line

```bash
# Flash analysis
iris video.mp4

# Also write result.json and frameData.json
iris video.mp4 --json

# Also detect harmful stripe patterns
iris video.mp4 --pattern-detection

# Downscale frames to 50% before analysis (faster, less precise)
iris video.mp4 --resize 0.5
```

| Option | Meaning |
|--------|---------|
| `-c DIR`, `--config DIR` | Directory containing `appsettings.json` (default: current directory). The defaults are used if the file is missing. |
| `-j`, `--json` | Write `result.json` and `frameData.json` as well as the CSV |
| `-o DIR`, `--output DIR` | Output directory (default: `Results/`) |
| `--pattern-detection` | Enable pattern detection (off by default) |
| `--resize P` | Resize frames by proportion `P` before analysis |

#### Exit codes

Use the exit code to gate a pipeline:

| Code | Meaning |
|------|---------|
| 0 | `Pass` |
| 1 | `Fail`: the video is harmful |
| 2 | `PassWithWarning` |
| 3 | Error: video not found or unreadable, invalid `appsettings.json`, or analysis error |

### Python API

```python
from iris_pse_detection import AnalysisResult, Configuration, VideoAnalyser

config = Configuration()
config.pattern_detection_enabled = True
analyser = VideoAnalyser(config)
result = analyser.analyse_video("video.mp4")

if result.overall_result == AnalysisResult.Fail:
    print("Harmful:", [r.name for r in result.results])
```

`analyse_video` takes these arguments:

| Argument | Meaning |
|----------|---------|
| `source_video` | Path to the video |
| `output_json` | Also write `result.json` and `frameData.json` (default `False`) |
| `progress_callback` | Called after each frame with the progress in percent (0–100). It is not called if the video reports no frame count. |
| `start_frame` | Position of the first frame to analyse (0-based, default 0) |
| `end_frame` | Position to stop before (the range is `start_frame` ≤ position < `end_frame`). It must be below the frame count the video reports. |

It raises `RuntimeError` if the video cannot be opened or read, or if a requested range cannot be read to its end. It raises `ValueError` if the range is invalid.

### Which frames are analysed

- Without `end_frame`, the video is read to its end. Some containers only estimate the frame count, so the reported count is not used as a limit. If it differs from the number of frames read, a warning goes to stderr, and `TotalFrames` and `FrameEnd` report the frames actually read.
- With `end_frame`, the analysis stops there. If the video ends earlier, `analyse_video` raises an error (exit code 3) rather than return a result for part of the range.
- The first analysed frame is compared with nothing, so its flash differences are 0.

---

## Understanding Results

### Overall Result (`AnalysisResult`)

`result.overall_result` is one of:

| Value | Meaning |
|-------|---------|
| `Pass` | No issues detected |
| `PassWithWarning` | Some frames came close to the flash limits, but none failed |
| `Fail` | The video failed. `result.results` lists the reasons below. |

`result.results` lists the failure types found (empty unless the video failed):

| Value | Meaning |
|-------|---------|
| `LuminanceFlashFailure` | Too many luminance (brightness) flashes in one second |
| `LuminanceExtendedFlashFailure` | Luminance flashing near the limit for 4 of 5 seconds |
| `RedFlashFailure` | Too many saturated red flashes in one second |
| `RedExtendedFlashFailure` | Red flashing near the limit for 4 of 5 seconds |
| `PatternFailure` | A harmful stripe pattern |

### Flash Result (Per Frame) - `FlashResult`

Used in `LuminanceFrameResult` and `RedFrameResult`.

| Value | Code | Meaning |
|-------|------|---------|
| `Pass` | 0 | Frame is safe |
| `PassWithWarning` | 1 | 4 or more transitions in the last second |
| `ExtendedFail` | 2 | Extended failure (see [Flash detection](#flash-detection)) |
| `FlashFail` | 3 | More than 6 transitions in the last second |

### Pattern Result (Per Frame) - `PatternResult`

Used in `PatternFrameResult`.

| Value | Code | Meaning |
|-------|------|---------|
| `Pass` | 0 | No harmful pattern |
| `Fail` | 1 | Harmful pattern (see [Pattern detection](#pattern-detection)) |

---

## Result Object Structure

```python
result = analyser.analyse_video("video.mp4")

result.overall_result        # AnalysisResult: Pass, PassWithWarning or Fail
result.results               # list[AnalysisResult]: failure types
result.total_frames          # Number of frames analysed
result.frame_start           # Position of the first analysed frame
result.frame_end             # Position after the last analysed frame
result.video_len             # Video length in milliseconds
result.analysis_time         # Processing time in milliseconds

# Luminance flash incidents
result.total_luminance_incidents.flash_fail_frames         # FlashFail frames
result.total_luminance_incidents.extended_fail_frames      # ExtendedFail frames
result.total_luminance_incidents.pass_with_warning_frames  # PassWithWarning frames
result.total_luminance_incidents.total_failed_frames       # FlashFail + ExtendedFail

# Red flash incidents (same structure)
result.total_red_incidents.flash_fail_frames
result.total_red_incidents.extended_fail_frames
result.total_red_incidents.pass_with_warning_frames
result.total_red_incidents.total_failed_frames

# Pattern detection
result.pattern_fail_frames   # Frames with PatternFrameResult 1
```

---

## Output Files

The files are written to `<results path>/<video file name>/`, for example `Results/video.mp4/`.

### CSV Output (`framedata.csv`)

Always written. It has one row per analysed frame. Read it by column name: the columns follow the C++ IRIS, and new ones may be inserted.

| Column | Description |
|--------|-------------|
| `Frame` | Frame number, 1-based (position + 1) |
| `TimeStamp` | Time of the frame (`HH:MM:SS.ffffff`), position / FPS |
| `AverageLuminance` | Mean relative luminance of the frame (0–1) |
| `FlashAreaLuminance` | Percentage of the frame whose luminance changed |
| `AverageLuminanceDiff` | Change in mean luminance from the previous frame. It is 0 when less than 25% of the frame changed. |
| `AverageLuminanceDiffAcc` | Accumulated luminance change in the current direction (brighter or darker) |
| `AverageRed` | Mean red saturation of the frame |
| `FlashAreaRed` | Percentage of the frame whose red saturation changed |
| `AverageRedDiff` | Change in mean red saturation from the previous frame. It is 0 when less than 25% of the frame changed. |
| `AverageRedDiffAcc` | Accumulated red saturation change in the current direction |
| `LuminanceTransitions` | Luminance transitions in the last second |
| `RedTransitions` | Red transitions in the last second |
| `LuminanceExtendedFailCount` | Frames in the last 5 seconds with 4–6 luminance transitions per second |
| `RedExtendedFailCount` | Same for red |
| `LuminanceFrameResult` | `FlashResult` code (0–3) |
| `RedFrameResult` | `FlashResult` code (0–3) |
| `PatternArea` | Percentage of the frame covered by the harmful pattern |
| `PatternDetectedLines` | Light and dark stripes counted in the harmful pattern |
| `PatternLumDiff` | Mean luminance of the light stripes minus that of the dark stripes |
| `PatternFrameResult` | `PatternResult` code (0–1) |

- Decimal values are written with six decimal places, like the C++ IRIS (`std::to_string`).
- Lines end with LF on every platform.
- `PatternArea`, `PatternDetectedLines` and `PatternLumDiff` are filled only on frames where a harmful pattern was found. Pattern detection runs on some frames only, so a frame can have `PatternFrameResult` 1 and these columns at 0.

### JSON Output (`result.json`)

Written with `--json` or `output_json=True`.

```json
{
  "VideoLen": 10500.0,
  "AnalysisTime": 1234,
  "TotalFrames": 315,
  "FrameStart": 0,
  "FrameEnd": 315,
  "OverallResult": "Fail",
  "Results": ["LuminanceFlashFailure"],
  "TotalLuminanceIncidents": {
    "ExtendedFailFrames": 0,
    "FlashFailFrames": 45,
    "PassWithWarningFrames": 5,
    "TotalFailedFrames": 45
  },
  "TotalRedIncidents": {
    "ExtendedFailFrames": 0,
    "FlashFailFrames": 0,
    "PassWithWarningFrames": 0,
    "TotalFailedFrames": 0
  },
  "PatternFailFrames": 0
}
```

The keys match the fields of the result object.

- `Results` lists the failure types found and is empty when the video passes.
- A warning is reported in `OverallResult` and the `PassWithWarningFrames` counts, not in `Results`, as in the C++ IRIS.

### JSON Output (`frameData.json`)

Written with `--json` or `output_json=True`. It has two lists:

- `NonPassFrameData`: every frame that did not pass, with the CSV fields except `PatternLumDiff`.
- `LineGraphFrameData`: every frame, with `Frame`, the transition counts and the three frame results.

The layout differs from the C++ IRIS's `frameData.json`.

---

## How Detection Works

### Flash detection

Each frame is compared with the previous one, for relative luminance and for saturated red.

1. A change counts only if at least 25% of the frame (`AreaProportion`) changed.
2. Changes in the same direction (brighter or darker) are accumulated. A transition is counted when the accumulated change reaches 0.1 relative luminance (`RelativeLuminanceFlashThreshold`) or 20 for red (`FlashThreshold`). For luminance, the darker of the two frames must also be below 0.8 (`RelativeDarkLuminanceThreshold`). A flash is two opposing transitions.
3. Each frame is then rated on the transitions in the last second:
   - More than 6 (`MaxTransitions`, that is more than 3 flashes) gives `FlashFail`.
   - 4 or more (`WarningTransitions`) gives `PassWithWarning`.
   - 4 to 6 transitions per second (`MinTransitions` to `MaxTransitions`) for 4 of the last 5 seconds gives `ExtendedFail`. The 4 and 5 seconds are fixed, as in the C++ IRIS: `ExtendedFailSeconds` and `ExtendedFailWindow` are read but not used.

### Pattern detection

Pattern detection is off by default. Enable it with `--pattern-detection`, `config.pattern_detection_enabled = True` or `"PatternDetectionEnabled": true`.

1. Frames wider than 480 px (`MinimumScalableResolutionWidth`) are downscaled to 70% (`FrameScaleFactor`).
2. A Fourier transform of the luminance finds periodic structure. If it covers less than 15% of the frame (`MinimumRelevantArea`), the frame has no pattern.
3. The pattern is **harmful** if all three of these hold:
   - It covers at least 25% of the frame (`AreaProportion`).
   - It has at least 8 light and dark stripes counted together (`MinStripes`). If the luminance alone shows too few stripes in a colourful frame, the colour channels are tried as well.
   - Its light stripes are at least 0.8 brighter than its dark ones (`LuminanceDifference`).
4. Not every frame is checked. The time window is `TimeThreshold` × FPS frames (15 at 30 fps), and about 5 frames per window are checked: the positions that are multiples of (window + 4) // 5, every 3rd frame at 30 fps.
5. A frame fails (`PatternFrameResult` 1) while **2 or more harmful frames** were found within the window. At 30 fps, a pattern found on two checked frames 3 frames apart therefore already fails. The pattern does not need to last 0.5 seconds.

---

## Configuration

### Python

| Attribute | Default | Description |
|-----------|---------|-------------|
| `luminance_flash_threshold` | 0.1 | Accumulated luminance change that counts as a transition |
| `luminance_dark_threshold` | 0.8 | The darker frame must be below this for a luminance transition |
| `red_flash_threshold` | 20.0 | Accumulated red saturation change that counts as a transition |
| `red_dark_threshold` | 321.0 | The same for red. Red saturation never exceeds 320, so by default this never blocks a transition. |
| `area_proportion` | 0.25 | Proportion of the frame that must change |
| `max_transitions` | 6 | More transitions than this in one second fail |
| `min_transitions` | 4 | Lower bound of the extended-failure band |
| `warning_transitions` | 4 | This many transitions in one second give a warning |
| `extended_fail_seconds` | 4 | Not used: fixed at 4 seconds, as in the C++ IRIS |
| `extended_fail_window` | 5 | Not used: fixed at 5 seconds, as in the C++ IRIS |
| `pattern_detection_enabled` | False | Enable pattern detection |
| `pattern_min_stripes` | 8 | Light and dark stripes needed for a harmful pattern |
| `pattern_time_threshold` | 0.5 | Pattern time window in seconds |
| `pattern_area_proportion` | 0.25 | Proportion of the frame a harmful pattern must cover |
| `pattern_relevant_area` | 15.0 | Pattern area in % below which a frame has no pattern |
| `pattern_scale_factor` | 70.0 | Downscale percentage for wide frames (an integer percentage) |
| `pattern_minimum_scalable_width` | 480 | Frames wider than this are downscaled for pattern detection |
| `pattern_luminance_difference` | 0.8 | Minimum light minus dark stripe luminance |
| `frame_resize_enabled` | False | Resize frames before analysis |
| `frame_resize_proportion` | 0.2 | Resize proportion |
| `results_path` | `"Results/"` | Output directory |

```python
config = Configuration()
config.area_proportion = 0.30            # Require 30% of the frame
config.pattern_detection_enabled = True
result = VideoAnalyser(config).analyse_video("video.mp4")
```

### `appsettings.json`

`Configuration.from_json(directory)` and `iris -c directory` read the same keys as the C++ IRIS. Missing sections and keys keep their defaults.

```json
{
  "Luminance": { "RelativeLuminanceFlashThreshold": 0.1, "RelativeDarkLuminanceThreshold": 0.8 },
  "RedSaturation": { "FlashThreshold": 20, "RedDarkThreshold": 321 },
  "FlashDetection": { "AreaProportion": 0.25 },
  "TransitionTracker": {
    "MaxTransitions": 6, "MinTransitions": 4, "ExtendedFailSeconds": 4,
    "ExtendedFailWindow": 5, "WarningTransitions": 4
  },
  "PatternDetection": {
    "MinStripes": 8, "TimeThreshold": 0.5, "AreaProportion": 0.25,
    "MinimumRelevantArea": 15.0, "FrameScaleFactor": 70.0,
    "MinimumScalableResolutionWidth": 480, "LuminanceDifference": 0.8
  },
  "VideoAnalyser": {
    "PatternDetectionEnabled": false, "FrameResizeEnabled": false, "ResizeFrameProportion": 0.2
  },
  "ResultsPath": "Results/"
}
```

- Comments (`//`) are allowed, as in the C++ IRIS.
- Every value is checked when the file is loaded. A number given as `null`, a string or `NaN`, or a flag that is not `true` or `false`, raises `ValueError` and makes the CLI exit with 3. Without this check, a `null` threshold would silently switch a check off.
- `FlashDetection.sRGBValues` (256 numbers) replaces the sRGB-to-linear lookup table.
- `PatternDetection.RelativeDarkLuminanceThreshold`, `TransitionTracker.ExtendedFailSeconds` and `TransitionTracker.ExtendedFailWindow` are read but, as in the C++ IRIS, not used.

---

## Interpreting Results

### Safe video

```
Overall Result: Pass
```

### Video with warnings

```
Overall Result: PassWithWarning
```

Some seconds had 4 to 6 transitions, but not for long enough to fail. The CLI prints the warning counts only when a flash failed, so use `result.json` or the `PassWithWarningFrames` counts to see them.

### Failed video

```
Overall Result: Fail

Luminance Flash Failures: 45
Luminance Extended Failures: 12
Luminance Warnings: 5
```

The video contains harmful flashes. Consider:

- Reducing brightness contrast
- Slowing down transitions
- Flashing a smaller part of the screen

---

## Differences from the C++ IRIS

The port matches the C++ IRIS 6b901de exactly on a set of 38 test videos (`tools/cpp_reference/`): `framedata.csv` is byte-identical. It differs on purpose in these places. [tools/cpp_reference/UPSTREAM_ISSUES.md](../tools/cpp_reference/UPSTREAM_ISSUES.md) gives the details and the upstream bug reports.

| | C++ IRIS 6b901de | This package |
|---|---|---|
| Downscaling for pattern detection | `INTER_LINEAR`, because the `INTER_AREA` flag is passed in the wrong argument | `INTER_AREA` ([electronicarts/IRIS#16](https://github.com/electronicarts/IRIS/pull/16)) |
| First and last frame | The first frame is numbered 2 and the last frame is not analysed | Every frame is analysed, from `Frame` 1 ([#17](https://github.com/electronicarts/IRIS/pull/17)) |
| Stripes covering the whole frame | Not detected | Detected ([#18](https://github.com/electronicarts/IRIS/pull/18)) |
| End of the video | Stops at the frame count the container reports | Reads to the end of the video |
| A range that cannot be read to its end | Returns a result for the part read | Error |
| Invalid `appsettings.json` values | Errors or undefined behaviour depending on the value | `ValueError` |

The port also matches the C++ output format: six decimals in the CSV, float32 arithmetic, and Intel IPP switched off in OpenCV during analysis (the C++ build has no IPP).

---

## Upgrading from 1.1.x

- Pattern detection was rewritten to follow IRIS 6b901de, so pattern results change. `MinStripes` is now 8 (was 6).
- `framedata.csv` has a new `PatternLumDiff` column before `PatternFrameResult`. Decimal values have six decimal places, and lines end with LF.
- `result.json` has new `FrameStart` and `FrameEnd` keys. `Result` has new `frame_start` and `frame_end` fields.
- `analyse_video` takes `start_frame` and `end_frame`.
- Videos are read to the end even when the container reports fewer frames.
- The CLI exits with 3 instead of 1 when the video file is missing. Invalid `appsettings.json` values are rejected.
- Flash transitions are computed in float32 like the C++ IRIS. This can change a result only when a change lies within about 1e-7 of a threshold.
- opencv-python 4.10.0.84 or later is required.

---

## References

These documents are background reading. This package is a port of EA's IRIS and uses its thresholds. They are based on publicly available guidelines but are not identical to any one standard, and nothing here has been verified for compliance:

- Flash thresholds follow WCAG 2.x and ITU-R BT.1702 closely, but the area is 25% of the whole frame (WCAG uses 25% of a 10° visual field), and red flashes use the WCAG 2.0 formula `(R-G-B)x320 > 20` rather than the CIE 1976 UCS definition used since WCAG 2.1 (2022).
- WCAG has no criterion for spatial patterns. IRIS's pattern thresholds (0.5 s, 25% area, stripe count) relate to the expert consensus of Harding et al. (Epilepsia, 2005) and Wilkins et al. (2005), and IRIS counts light and dark stripes together rather than light-dark pairs.

- [W3C WCAG 2.1 - Three Flashes or Below Threshold](https://www.w3.org/WAI/WCAG21/Understanding/three-flashes-or-below-threshold.html)
- [ISO 9241-391:2016 - Ergonomics of human-system interaction](https://www.iso.org/standard/56350.html)
- [Original IRIS Project](https://github.com/electronicarts/IRIS)
