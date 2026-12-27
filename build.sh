#!/bin/bash
# Build Hyperpan for Linux on aarch64 (NVIDIA DGX Spark GB10 sm_121a): GCC 13/14 + CUDA 13.0, Release.
#
# usage: build.sh <build name> [components|all] [target ...]
#   build name   a folder under the build root (default: build/<build name>).
#   components   "all" (default) or component folders joined with +, e.g. src/text+tests/text
#   target       optional build targets; omitted builds all configured targets.
# Binaries land in <build root>/<build name>/bin (primary binary: hyperpan).
set -euo pipefail
if [ $# -lt 1 ]; then
    echo "usage: build.sh <build name> [components|all] [target ...]" >&2
    exit 2
fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
name=$1
comp=${2:-all}
shift
[ $# -gt 0 ] && shift

cuda=${CUDA_DIR:-/usr/local/cuda-13.0}
if [ ! -x "$cuda/bin/nvcc" ]; then
    cuda=${CUDA_DIR:-/usr/local/cuda}
fi
if [ ! -x "$cuda/bin/nvcc" ]; then
    echo "CUDA 13.0+ nvcc not found in $cuda: install CUDA 13.0 or set CUDA_DIR" >&2
    exit 1
fi

cxx=${HYPERPAN_CXX:-${NIBBLER_CXX:-}}
if [ -z "$cxx" ]; then
    for cand in g++-14 g++-13 g++; do
        if command -v "$cand" >/dev/null 2>&1; then
            cxx=$(command -v "$cand")
            break
        fi
    done
fi
if [ -z "$cxx" ] || ! command -v "$cxx" >/dev/null 2>&1; then
    echo "C++23 compiler not found (tried g++-14, g++-13, g++): set HYPERPAN_CXX" >&2
    exit 1
fi

if [ -n "${HYPERPAN_BUILD_ROOT:-${NIBBLER_BUILD_ROOT:-}}" ]; then
    build_root=${HYPERPAN_BUILD_ROOT:-$NIBBLER_BUILD_ROOT}
elif [[ $root == /mnt/[a-z]/* ]]; then
    build_root=$HOME/hyperpan-build/$(basename "$root")
else
    build_root=$root/build
fi
b=$build_root/$name
mkdir -p "$b"

gen_args=()
if command -v ninja >/dev/null 2>&1; then
    gen_args=(-G Ninja)
fi
jobs=${HYPERPAN_JOBS:-4}

export CUDA_PATH=$cuda CUDAToolkit_ROOT=$cuda CUDACXX=$cuda/bin/nvcc CXX=$cxx PATH=$cuda/bin:$PATH
# HYPERPAN_CMAKE_ARGS / NIBBLER_CMAKE_ARGS: extra cmake options, e.g. -DNIBBLER_RELEASE=ON
extra_cmake="${HYPERPAN_CMAKE_ARGS:-${NIBBLER_CMAKE_ARGS:-}}"
# shellcheck disable=SC2086
if ! cmake -S "$root" -B "$b" "${gen_args[@]}" -DCMAKE_BUILD_TYPE=Release \
        "-DFP4_COMPONENTS=$comp" \
        "-DCMAKE_CXX_COMPILER=$cxx" \
        "-DCMAKE_CUDA_COMPILER=$cuda/bin/nvcc" \
        "-DCMAKE_CUDA_HOST_COMPILER=$cxx" \
        $extra_cmake >"$b/configure.log" 2>&1; then
    cat "$b/configure.log"
    exit 1
fi
if [ $# -gt 0 ]; then
    cmake --build "$b" -j "$jobs" --target "$@"
else
    cmake --build "$b" -j "$jobs"
fi
echo "build.sh: binaries in $b/bin"
