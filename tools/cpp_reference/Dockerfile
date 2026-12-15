# Build environment for the C++ original (EA IRIS), used to produce reference
# outputs for the Python port. Dependencies come from vcpkg pinned to the
# upstream manifest's builtin-baseline, so OpenCV/FFmpeg match official builds.
#
#   docker build -t iris-cpp-ref tools/cpp_reference
#   docker run --rm -v <IRIS checkout>:/src:ro -v <videos>:/videos:ro \
#       -v <out dir>:/out iris-cpp-ref build_and_run.sh 1
#   docker run --rm -v <IRIS checkout>:/src:ro iris-cpp-ref run_tests.sh
#
# The port fixes three upstream bugs (UPSTREAM_ISSUES.md U-01, U-02, U-16), so its
# reference checkout is upstream 6b901de plus those fixes:
#   git clone -b iris-py-reference https://github.com/tokoroten/IRIS.git

FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential g++ gcc cmake ninja-build git curl zip unzip tar \
        pkg-config ca-certificates python3 python3-venv python3-setuptools autoconf autoconf-archive \
        automake libtool nasm bison flex linux-libc-dev \
    && rm -rf /var/lib/apt/lists/*

# vcpkg; the manifest's builtin-baseline selects the port versions
ENV VCPKG_ROOT=/opt/vcpkg
RUN git clone https://github.com/microsoft/vcpkg.git $VCPKG_ROOT \
    && $VCPKG_ROOT/bootstrap-vcpkg.sh -disableMetrics

# Pre-build the dependencies of the upstream manifest into the image.
# vcpkg.json is upstream's manifest except that OpenCV's Linux-only default
# feature "gtk" (GUI windows, not used by the analysis) is left out, which
# gives the same feature set as upstream's Windows builds.
WORKDIR /deps
COPY vcpkg.json /deps/vcpkg.json
RUN ($VCPKG_ROOT/vcpkg install --x-install-root=/deps/vcpkg_installed \
        --triplet x64-linux \
        || (tail -n 60 $VCPKG_ROOT/buildtrees/*/package-*-out.log \
                       $VCPKG_ROOT/buildtrees/*/install-*-out.log 2>/dev/null; exit 1)) \
    && rm -rf $VCPKG_ROOT/buildtrees $VCPKG_ROOT/downloads $VCPKG_ROOT/packages

COPY build_and_run.sh run_tests.sh /usr/local/bin/
RUN chmod +x /usr/local/bin/build_and_run.sh /usr/local/bin/run_tests.sh

WORKDIR /work
