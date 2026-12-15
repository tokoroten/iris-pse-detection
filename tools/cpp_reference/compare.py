"""Compare Python results with C++ IRIS reference results.

    python tools/cpp_reference/compare.py <videos dir> <C++ out dir> <Python out dir> [--run]

``<C++ out dir>`` is what ``build_and_run.sh`` wrote: one directory per video
with framedata.csv, result.json and pattern_metrics.csv. With ``--run`` the
Python analysis is run first and writes the same layout to
``<Python out dir>``. Prints, per video, the columns that differ.
"""

import argparse
import contextlib
import csv
import io
import json
import os
import sys
from pathlib import Path

# Columns compared as numbers with a tolerance; the rest must match exactly
FLOAT_TOLERANCE = {
    "AverageLuminance": 1e-5,
    "AverageLuminanceDiff": 1e-5,
    "AverageLuminanceDiffAcc": 1e-5,
    "AverageRed": 1e-4,
    "AverageRedDiff": 1e-4,
    "AverageRedDiffAcc": 1e-4,
    "PatternLumDiff": 1e-5,
    # pattern_metrics.csv
    "area": 1e-3,
    "lumDiff": 1e-5,
}
PERCENT_COLUMNS = {"FlashAreaLuminance", "FlashAreaRed", "PatternArea"}
PERCENT_TOLERANCE = 0.011  # one step of the truncated 2-decimal percentage


def run_python(videos: list[Path], out: Path) -> None:
    from iris_pse_detection import Configuration, VideoAnalyser

    for video in videos:
        target = out / video.name
        target.mkdir(parents=True, exist_ok=True)
        config = Configuration()
        config.pattern_detection_enabled = True
        config.results_path = str(out) + "/"
        os.environ["IRIS_PATTERN_METRICS"] = str(target / "pattern_metrics.csv")
        with contextlib.redirect_stdout(io.StringIO()):
            VideoAnalyser(config).analyse_video(str(video), output_json=True)
        print(f"python: {video.name}", file=sys.stderr)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        text = f.read().replace("\0", "")  # C++ ToCSV appends a NUL
    return list(csv.DictReader(io.StringIO(text)))


def values_match(column: str, a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        if column in PERCENT_COLUMNS:
            return abs(float(a.rstrip("%")) - float(b.rstrip("%"))) <= PERCENT_TOLERANCE
        if column in FLOAT_TOLERANCE:
            return abs(float(a) - float(b)) <= FLOAT_TOLERANCE[column]
        return float(a) == float(b)
    except ValueError:
        return False


def compare_rows(name: str, cpp: list[dict], py: list[dict], key: str) -> list[str]:
    report = []
    if len(cpp) != len(py):
        report.append(f"  {name}: {len(cpp)} rows in C++, {len(py)} in Python")
    cpp_by_key = {row[key]: row for row in cpp}
    py_by_key = {row[key]: row for row in py}
    missing = sorted(set(cpp_by_key) ^ set(py_by_key), key=lambda k: int(k))
    if missing:
        report.append(f"  {name}: {key} only on one side: {missing[:10]}")
    columns = [c for c in (cpp[0].keys() if cpp else []) if c != key]
    for column in columns:
        bad = [
            k for k in cpp_by_key
            if k in py_by_key
            and not values_match(
                column, cpp_by_key[k].get(column, ""), py_by_key[k].get(column, "")
            )
        ]
        if bad:
            k = bad[0]
            report.append(
                f"  {name}.{column}: {len(bad)} rows differ, first {key}={k}: "
                f"C++ {cpp_by_key[k].get(column)!r} vs Python {py_by_key[k].get(column)!r}"
            )
    return report


def summarise_result(path: Path) -> dict:
    data = json.loads(path.read_text())
    keys = ("OverallResult", "Results", "PatternFailFrames", "FrameStart", "FrameEnd")
    out = {k: data.get(k) for k in keys}
    out["TotalFrame"] = data.get("TotalFrame", data.get("TotalFrames"))
    for side in ("TotalLuminanceIncidents", "TotalRedIncidents"):
        out[side] = data.get(side)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", type=Path)
    parser.add_argument("cpp_out", type=Path)
    parser.add_argument("py_out", type=Path)
    parser.add_argument("--run", action="store_true", help="run the Python analysis first")
    parser.add_argument("--only", nargs="*", help="video file names to include")
    parser.add_argument(
        "--strict", action="store_true",
        help="also report CSV files that are not byte-identical (C++ NULs ignored)",
    )
    args = parser.parse_args()

    videos = sorted(
        p for p in args.videos.iterdir()
        if p.is_file() and (not args.only or p.name in args.only)
    )
    unknown = set(args.only or ()) - {p.name for p in videos}
    if unknown:
        parser.error(f"not in {args.videos}: {', '.join(sorted(unknown))}")
    if not videos:
        parser.error(f"no videos to compare in {args.videos}")
    if args.run and args.cpp_out.resolve() == args.py_out.resolve():
        # The Python run would overwrite the C++ output and compare it with itself
        parser.error("cpp_out and py_out must be different directories")
    if args.run:
        run_python(videos, args.py_out)

    differing = 0
    for video in videos:
        cpp_dir, py_dir = args.cpp_out / video.name, args.py_out / video.name
        report = []
        if not cpp_dir.is_dir():
            # A missing reference is a failure, not a video to skip
            report.append("  C++ output: missing")
        for file, key in (("framedata.csv", "Frame"), ("pattern_metrics.csv", "frame")):
            if (cpp_dir / file).exists() and (py_dir / file).exists():
                report += compare_rows(file, read_csv(cpp_dir / file), read_csv(py_dir / file), key)
            else:
                report.append(f"  {file}: missing")
        if args.strict:
            for file in ("framedata.csv", "pattern_metrics.csv"):
                a, b = cpp_dir / file, py_dir / file
                # The C++ data logger ends every row with a NUL; the port does not
                if not (a.exists() and b.exists()):
                    continue
                if a.read_bytes().replace(b"\0", b"") != b.read_bytes():
                    report.append(f"  {file}: not byte-identical (NULs ignored)")
        if not ((cpp_dir / "result.json").exists() and (py_dir / "result.json").exists()):
            report.append("  result.json: missing")
        else:
            cpp_res = summarise_result(cpp_dir / "result.json")
            py_res = summarise_result(py_dir / "result.json")
            for k in cpp_res:
                if cpp_res[k] != py_res[k]:
                    report.append(f"  result.{k}: C++ {cpp_res[k]!r} vs Python {py_res[k]!r}")
        print(f"{'DIFF' if report else 'OK  '} {video.name}")
        print("\n".join(report)) if report else None
        differing += bool(report)
    print(f"{len(videos) - differing}/{len(videos)} videos match")
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
