#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-/home/daspork/models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8095}"
ALIAS="${ALIAS:-qwen4-35b}"
CTX_SIZE="${CTX_SIZE:-262144}"
MOE_CACHE_MIB="${MOE_CACHE_MIB:-2688}"

# Qwen4-35B-A3B UD-IQ3_XXS preset for RX 5700 XT 8 GB (darksun):
#   Higher-precision 3-bit MoE experts (IQ3_XXS/IQ3_S/IQ4_XS/Q4_K) for stronger long-context
#   coding & tool-calling accuracy. Dense weights are +255 MiB larger than UD-IQ2_XS; with FP16
#   DeltaNet verify checkpoints (ckpt=132.5 MiB), 2688 MiB cache @ 256k keeps ~0.95 GiB VRAM
#   headroom (~2,051 tiered slots, zero GTT spill).
#   Override ctx/cache via env (e.g. CTX_SIZE=131072 MOE_CACHE_MIB=3200) or pass any CLI flags directly.
exec "$ROOT/chud" \
    --model "$MODEL" \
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
