#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-/home/daspork/models/Qwen4-35B-A3B-EXL3-16GB}"
PLE_GGUF="${PLE_GGUF:-/home/daspork/models/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8095}"
ALIAS="${ALIAS:-qwen4-35b}"
CTX_SIZE="${CTX_SIZE:-262144}"
MOE_CACHE_MIB="${MOE_CACHE_MIB:-2944}"

# Qwen4-35B-A3B EXL3-16GB (2.67 bpw mcg) at 256k context paired with 11 GiB IQ4_NL PLE GGUF shard 2.
# Verified VRAM on 8 GB GPU: ~6,740 MiB reported (with FP16 ckpt=132.5 MiB, ~2,900 tiered MoE slots) + ~450 MiB scratch -> ~1.0 GiB headroom, zero GTT spill.
# Override CTX_SIZE / MOE_CACHE_MIB / MODEL / PLE_GGUF via env or pass any CLI flags directly.
exec "$ROOT/chud" \
    --model "$MODEL" \
    --ple-gguf "$PLE_GGUF" \
    --serve \
    --host "$HOST" \
    --port "$PORT" \
    --alias "$ALIAS" \
    --ctx-size "$CTX_SIZE" \
    --moe-cache-mib "$MOE_CACHE_MIB" \
    --mtp 3 \
    --threads 8 \
    --temp 1.0 \
    --top-p 0.95 \
    --top-k 20 \
    --stats-interval 3 \
    "$@"
