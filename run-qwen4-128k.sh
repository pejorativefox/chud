#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-/home/daspork/models/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8095}"
ALIAS="${ALIAS:-qwen4-35b}"

# Safe 128k context preset for RX 5700 XT 8 GB (darksun):
#   ~6.19 GiB reported VRAM + ~0.45 GiB scratch/MTP cache (~1.5 GiB headroom, zero GTT spill)
#   3,001 MoE LRU slots + 48 MiB ephemeral prefill stream + Q4_0 KV cache + MTP K=3
exec "$ROOT/chud" \
    --model "$MODEL" \
    --serve \
    --host "$HOST" \
    --port "$PORT" \
    --alias "$ALIAS" \
    --ctx-size 131072 \
    --moe-cache-mib 3072 \
    --mtp 3 \
    --threads 8 \
    --temp 1.0 \
    --top-p 0.95 \
    --top-k 20 \
    --stats-interval 3 \
    "$@"
