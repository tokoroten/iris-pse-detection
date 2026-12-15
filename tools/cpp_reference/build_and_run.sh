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
for video in /videos/*; do
    [ -f "$video" ] || continue
    name=$(basename "$video")
    echo "== $name"
    mkdir -p "$RUN_DIR/metrics/$name"
    IRIS_PATTERN_METRICS="$RUN_DIR/metrics/$name/pattern_metrics.csv" \
        "$APP_DIR/IrisApp" -v "$video" -p "$PATTERN" -j 1 > "$RUN_DIR/metrics/$name/log.txt" 2>&1 \
        || echo "   exit $?"
done
cp -r "$RUN_DIR"/metrics/. /out/
cp -r "$RUN_DIR"/Results/. /out/
