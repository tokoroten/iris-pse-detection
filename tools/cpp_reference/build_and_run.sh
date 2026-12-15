#!/usr/bin/env bash
# Runs inside the iris-cpp-ref image. Builds IrisApp from the IRIS checkout at
# /src (mounted) and analyses every video in /videos, writing IRIS results to
# /out/<video file name>/ (framedata.csv, result.json, frameData.json) plus the
# per-frame pattern metrics upstream writes when IRIS_PATTERN_METRICS is set
# (/out/<video file name>/pattern_metrics.csv).
#
# Usage (inside the container):
#   build_and_run.sh [pattern(0|1)]
set -euo pipefail

PATTERN="${1:-1}"
BUILD=/build

cmake -S /src -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" \
    -DVCPKG_INSTALLED_DIR=/deps/vcpkg_installed \
    -DVCPKG_MANIFEST_INSTALL=OFF \
    -DVCPKG_TARGET_TRIPLET=x64-linux \
    -DBUILD_EXAMPLE_APP=ON -DBUILD_TESTS=OFF -DEXPORT_IRIS=OFF
cmake --build "$BUILD" --target IrisApp -j "$(nproc)"

APP_DIR="$BUILD/example"
mkdir -p /out
# IrisApp reads appsettings.json and writes Results/ relative to its cwd
RUN_DIR=$(mktemp -d)
cp "$APP_DIR/appsettings.json" "$RUN_DIR/"
cd "$RUN_DIR"
failed=()
for video in /videos/*; do
    [ -f "$video" ] || continue
    name=$(basename "$video")
    echo "== $name"
    mkdir -p "$RUN_DIR/metrics/$name"
    # IrisApp exits with 0 whatever the result, so a crash or a missing
    # output file is the only sign of a failed analysis
    if ! IRIS_PATTERN_METRICS="$RUN_DIR/metrics/$name/pattern_metrics.csv" \
        "$APP_DIR/IrisApp" -v "$video" -p "$PATTERN" -j 1 > "$RUN_DIR/metrics/$name/log.txt" 2>&1 \
        || [ ! -f "$RUN_DIR/Results/$name/framedata.csv" ] \
        || [ ! -f "$RUN_DIR/Results/$name/result.json" ]; then
        echo "   FAILED (see $name/log.txt)"
        failed+=("$name")
    fi
    # Replace, not merge, the previous output so a failed run leaves nothing stale
    rm -rf "/out/$name"
done
cp -r "$RUN_DIR"/metrics/. /out/
[ -d "$RUN_DIR/Results" ] && cp -r "$RUN_DIR"/Results/. /out/
if [ ${#failed[@]} -gt 0 ]; then
    echo "${#failed[@]} video(s) failed: ${failed[*]}" >&2
    exit 1
fi
