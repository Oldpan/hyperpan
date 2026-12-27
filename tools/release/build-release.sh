#!/bin/bash
# build-release.sh - builds hyperpan for other machines into the build "relbuild": HYPERPAN_RELEASE on (no development
# folders compiled in, src/model/paths.h; no CUDA -lineinfo, whose line tables carry the source files' full paths),
# only the server and what it links. Then tools/release/package.sh makes the archive from it.
# The Linux twin of build-release.ps1.
#   tools/release/build-release.sh [build name]
# HYPERPAN_CMAKE_ARGS adds cmake options, for example -DHYPERPAN_MCPU=<cores> when the machine that builds has other
# cores than the DGX Spark (the root CMakeLists.txt compiles for the building machine's own).
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
name=${1:-relbuild}
case $name in '' | */* | .*) echo "build-release.sh: not a build name: $name" >&2; exit 2 ;; esac
# The components hyperpan needs (the test programs and labs are not built), as build-release.ps1 lists them.
# src/vision (the vision tower) is linked by the server only when it is in the build.
components='src/gpu+src/json+src/net+src/text+src/chat+src/grammar+src/media+src/model+src/load+src/kern/prod+src/kern/moe+'
components+='src/kern/gdn+src/kern/qsa+src/kern/hc+src/kern/head+src/kern/draft+src/kern/ple+src/vision+src/engine+src/server'

# Where build.sh puts its builds (its own rule), named here so that both scripts mean the same folder
if [ -n "${HYPERPAN_BUILD_ROOT:-}" ]; then
    build_root=$HYPERPAN_BUILD_ROOT
elif [[ $root == /mnt/[a-z]/* ]]; then
    build_root=$HOME/hyperpan-build/$(basename "$root")
else
    build_root=$root/build
fi
export HYPERPAN_BUILD_ROOT=$build_root
b=$build_root/$name
# A build folder made without the option would keep its old cache: start it fresh.
if [ -f "$b/CMakeCache.txt" ]; then rm -rf -- "$b"; fi
if ! HYPERPAN_CMAKE_ARGS="-DHYPERPAN_RELEASE=ON ${HYPERPAN_CMAKE_ARGS:-}" bash "$root/build.sh" "$name" "$components" hyperpan; then
    echo 'The release build failed.' >&2
    exit 1
fi
if [ ! -x "$b/bin/hyperpan" ]; then
    echo "The release build made no $b/bin/hyperpan." >&2
    exit 1
fi
# Did the vision tower make it in? src/server/gpu_tower.cpp, built only with src/vision, says so at start.
# A release without it could not read pictures, so it stops here, as build-release.ps1 does.
if ! grep -q -a -F 'src/vision on the GPU' "$b/bin/hyperpan"; then
    echo 'The release build has no vision tower (no src/server/gpu_tower.cpp in hyperpan): it cannot read pictures.' >&2
    exit 1
fi
echo "Release build: $b/bin/hyperpan"
