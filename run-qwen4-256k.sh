#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-/home/daspork/models/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8095}"
ALIAS="${ALIAS:-qwen4-35b}"

# Safe 256k context preset for RX 5700 XT 8 GB (darksun):
#   ~6.82 GiB reported VRAM + ~0.45 GiB scratch/MTP cache (~0.9 GiB headroom, zero GTT spill)
#   2,751 MoE LRU slots + 48 MiB ephemeral prefill stream + Q4_0 KV cache + MTP K=3
#   Note: 3072 MiB cache at 256k ctx brushes 8 GiB with desktop compositor and spills ~10% to GTT;
#         2816 MiB keeps full ~298 tok/s prefill and ~33.8 ms/step verify speed.
exec "$ROOT/chud" \
    --model "$MODEL" \
    --serve \
    --host "$HOST" \
    --port "$PORT" \
    --alias "$ALIAS" \
    --ctx-size 262144 \
    --moe-cache-mib 2816 \
    --mtp 3 \
    --threads 8 \
    --temp 0.7 \
    --top-p 0.95 \
    --top-k 20 \
    --stats-interval 3 \
    "$@"
