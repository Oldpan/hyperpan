#!/usr/bin/env bash
set -euo pipefail

# Recommended DGX Spark launcher for Hyperpan + Swift-Qwen4-35B-A3B (Custom GPTQ w4).
# Override any variable below via environment variables or a systemd EnvironmentFile.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

HYPERPAN_BIN="${HYPERPAN_BIN:-$REPO_ROOT/build/spark-cu130/bin/hyperpan}"
HYPERPAN_MODELS="${HYPERPAN_MODELS:-/ai/code/projects/qwen4-nibbler-20261219/models-swift-gptq}"
HYPERPAN_HOST="${HYPERPAN_HOST:-0.0.0.0}"
HYPERPAN_PORT="${HYPERPAN_PORT:-8000}"
HYPERPAN_ALIAS="${HYPERPAN_ALIAS:-Swift-Qwen4-35B-A3B}"
HYPERPAN_CTX="${HYPERPAN_CTX:-1048576}"
HYPERPAN_SLOTS="${HYPERPAN_SLOTS:-8}"
HYPERPAN_KV_GIB="${HYPERPAN_KV_GIB:-32}"
HYPERPAN_SNAPSHOTS="${HYPERPAN_SNAPSHOTS:-128}"
HYPERPAN_PROMPT_SLICE_MS="${HYPERPAN_PROMPT_SLICE_MS:-300}"
HYPERPAN_COPY_CORPUS_MIB="${HYPERPAN_COPY_CORPUS_MIB:-64}"

# SHA-256 of the custom Swift-Qwen4 GPTQ dense-nvfp4 side file (matches tools/swift/dense-nvfp4-swift-gptq.manifest.json).
# Set NIBBLER_W4_FILE=rtn (and unset NIBBLER_W4_SHA256) to use online RTN instead.
export NIBBLER_W4_SHA256="${NIBBLER_W4_SHA256:-d9631ed1386c3f7886c8cda09e8931e4bb070e7b31bca56a9b29f63535cb7fb8}"

read -r -a EXTRA_ARGS <<< "${HYPERPAN_EXTRA_ARGS:-}"

exec "$HYPERPAN_BIN" \
  --models "$HYPERPAN_MODELS" \
  --host "$HYPERPAN_HOST" \
  --port "$HYPERPAN_PORT" \
  --alias "$HYPERPAN_ALIAS" \
  --ctx "$HYPERPAN_CTX" \
  --slots "$HYPERPAN_SLOTS" \
  --kv-gib "$HYPERPAN_KV_GIB" \
  --kv-on-demand \
  --kv8 \
  --copy-wide 128 \
  --copy-corpus "$HYPERPAN_COPY_CORPUS_MIB" \
  --qsa-key16 \
  --prompt-fp4 \
  --prompt-gdn-ba-fp8 \
  --prompt-fp4-bf16 \
  --snapshots "$HYPERPAN_SNAPSHOTS" \
  --prompt-slice-ms "$HYPERPAN_PROMPT_SLICE_MS" \
  --allowed-host "*" \
  --trusted-origin "*" \
  "${EXTRA_ARGS[@]}"
