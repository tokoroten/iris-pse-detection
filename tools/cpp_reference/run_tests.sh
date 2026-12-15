#!/usr/bin/env bash
# Runs inside the iris-cpp-ref image: builds and runs upstream's GoogleTest
# suite (test/Iris.Tests) from the IRIS checkout mounted at /src.
#
#   docker run --rm -v <IRIS checkout>:/src:ro -v iris-build-tests:/build \
#       iris-cpp-ref run_tests.sh [gtest filter]
set -euo pipefail

FILTER="${1:-*}"
BUILD=/build

cmake -S /src -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" \
    -DVCPKG_INSTALLED_DIR=/deps/vcpkg_installed \
    -DVCPKG_MANIFEST_INSTALL=OFF \
    -DVCPKG_TARGET_TRIPLET=x64-linux \
    -DBUILD_EXAMPLE_APP=OFF -DBUILD_TESTS=ON -DEXPORT_IRIS=OFF > /dev/null
cmake --build "$BUILD" --target iris_tests copy_data -j "$(nproc)" > /dev/null

# The tests read data/ and appsettings.json relative to the working directory
cd "$BUILD/test/Iris.Tests"
./iris_tests --gtest_filter="$FILTER" --gtest_brief=1
