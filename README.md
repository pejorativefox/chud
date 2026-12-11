# `chud`

A standalone, from-scratch LLM inference engine written in **Odin + Vulkan 1.3 (RDNA 1 Wave32) + Zen 3 AVX2 C**, purpose-built to run **Qwen4-35B-A3B (`qwen4exp`)** (and dense **Qwen3.5** models) at **128k–256k context** on an **8 GB GPU** with ReBAR and 32 GB host RAM.

Engineered and benchmarked on **`darksun`**:
- **GPU:** AMD Radeon RX 5700 XT (`Navi 10`, RDNA 1, 40 CUs, 8 GB GDDR6 @ 448 GB/s, 8 GB ReBAR, Mesa RADV)
- **CPU:** AMD Ryzen 7 5700X (8C / 16T, Zen 3, AVX2 + FMA + F16C)
- **RAM:** 31 GiB DDR4

---

## Performance (`Qwen4-35B-A3B-UD-IQ2_XS`, 8 threads)

| Workload | Speed | Notes |
| :--- | ---: | :--- |
| **3.8k Sparse Prefill (128k ctx, 3072 MiB cache)** | **~300 tok/s** | `B=256` chunks, ephemeral GPU MoE streaming, GPU QSA top-K |
| **3.8k Sparse Prefill (256k ctx, 2816 MiB cache)** | **~298 tok/s** | Full `B=256` chunks, zero GTT spill |
| **Chat Decode (`--mtp 3 --greedy`)** | **~76 tok/s** | `verify ~32.4–33.6 ms/step`, MoE GPU fence wait `0.03 ms` |
| **Chat Sampled Decode (`--mtp 3 --temp 0.7 --top-k 20`)** | **~71 tok/s** | GPU Stage-1 radix top-K (zero full-logits PCIe readback) |
| **3.8k Sparse Decode (`--mtp 3 --greedy`)** | **~68 tok/s** | Pure-GPU sparse QSA selection + Split-K FlashDecoding |
| **Non-Speculative Decode (`--mtp 0 --greedy`)** | **~50 tok/s** | `19.9 ms/tok` (`B=1` BDA-fused MoE + async queue chaining) |
| **`Qwen4-35B-A3B-UD-IQ3_XXS` (`--mtp 3`, 256k ctx)** | **~60 tok/s** | Tiered MoE cache (2,326 slots), single-scale Q8_K AVX2 misses |
| **`Qwen4-35B-A3B-EXL3-16GB` (`--mtp 3`, 131k ctx)** | **~65.2 tok/s** | `2.67 bpw mcg` safetensors + paired PLE GGUF, 3,532 MoE slots (`6.6 GiB` VRAM, ~205 tok/s prefill) |
| **Dense `Qwen3.5-4B-Q4_K_M` (`--greedy`)** | **~77 tok/s** | Full VRAM resident |

---

## Supported Architectures & Quant Formats

- **Model architectures (zero-copy multi-shard GGUF):**
  - `qwen4exp` (`Qwen4-35B-A3B`): 40 hybrid layers (30 Gated DeltaNet + 10 Qwen Sparse Attention with Lightning Indexer), Hyper-Connections (`hc=4`), N-gram Per-Layer Embeddings (PLE), 256-expert MoE (top-8 + shared expert), and optional `blk.40` Multi-Token Prediction (MTP) speculative head.
  - `qwen35` (`Qwen3.5-4B` dense): 32 hybrid layers (Gated DeltaNet + full attention).
- **Quantization formats (16 GPU Wave32 + CPU AVX2/scalar formats):**
  - GGUF: `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XS`, `IQ2_S`.
  - EXL3 safetensors (`--model <dir> --ple-gguf <gguf>`): `EXL3_MCG`, `EXL3_MUL1` (`K = 2, 3, 4, 6, 8`, fused Wave32 `WHT128` + trellis GEMV/GEMV4 + Zen 3 AVX2 LUT).
- **KV cache:** `Q4_0` (default, `~7,040 B/tok` across all 11 QSA layers including F16 indexer pool cache) or `F16` (`--kv-f16`).

---

## Prerequisites & Building

### Dependencies
- [Odin](https://odin-lang.org/) compiler (`odin`)
- `glslangValidator` (Khronos GLSL-to-SPIR-V compiler, Vulkan 1.3)
- `gcc` + `ar` (for Zen 3 AVX2 C kernels)
- Vulkan 1.3 runtime (`libvulkan.so.1`, e.g. Mesa RADV)

### Build
```bash
./build.sh          # Release build (-o:speed -no-bounds-check + -O3 -march=znver3)
./build.sh --debug  # Debug build
```
`build.sh` compiles all GLSL compute shaders in `shaders/*.comp` (plus multi-token `gemv4_*` and BDA MoE `moe_gu/dn/gu1/dn1_*` variants) into `shaders/spv/*.spv`, builds `build/libavx2_kernels.a`, and links `./chud`.

---

## Quick Start

### 1. Recommended Server Launch Scripts (`--serve`)
Pre-tuned launch scripts are included for 8 GB VRAM (`darksun`):

```bash
# UD-IQ2_XS at 128k context (~6.2 GiB + scratch, 3,239 tiered MoE slots)
./run-qwen4-128k.sh

# UD-IQ2_XS at 256k context (~6.8 GiB + scratch, zero GTT spill)
./run-qwen4-256k.sh

# UD-IQ3_XXS at 256k context (~60 tok/s, 2,326 tiered MoE slots)
./run-qwen4-iq3.sh

# EXL3-16GB (2.67 bpw mcg safetensors + paired IQ4_NL PLE GGUF) at 131k context (3,532 MoE slots)
./run-qwen4-exl3.sh

# EXL3-16GB at 256k context (6,733 MiB reported + ~450 MiB scratch -> ~1.0 GiB headroom, 2,775 MoE slots)
./run-qwen4-exl3-256k.sh
```

Both scripts expose an OpenAI-compatible HTTP server on `http://127.0.0.1:8095` and support env overrides (`MODEL`, `HOST`, `PORT`, `ALIAS`) plus arbitrary extra CLI flags:
```bash
PORT=8080 MODEL=/path/to/model.gguf ./run-qwen4-256k.sh --stats-interval 5
```

### 2. Dashboard & JSON Profiles
`profiles/*.json` describe launch configurations (the same presets as the scripts above). The dashboard lists them, loads the selected one **in-process** on an engine thread, serves the OpenAI-compatible API on the profile's `host:port`, and shows live stats read directly from the engine:

```bash
./chud --dashboard                    # profiles from ./profiles (run from the repo root: shaders load from shaders/spv)
./chud --dashboard --profiles ~/my-profiles
./chud --profile profiles/qwen4-iq3-256k.json             # headless: same as --serve with the profile's settings
./chud --profile profiles/qwen4-iq3-256k.json --port 8080 # any flag overrides the profile
```

The dashboard shows prefill progress/ETA, decode tok/s (live trace), MTP acceptance, prefix-cache level (`live`/`prev`/`sys`/`cold`), context use, MoE hit/fetch/CPU-miss/promotion rates, the VRAM breakdown, process CPU/RSS, GPU/CPU sensors and per-request history. One model runs at a time: switching profiles stops the server, unloads the model and loads the next one; a stop requested during a request takes effect when it finishes. Before loading, the dashboard checks that the port is free, so it never loads a second model next to a server that already holds the port; such profiles show "Port … in use" and `x` can kill that process. Engine output goes to the log view (`L`) and `~/.local/state/chud/dashboard.log`.

| Key | Action |
| :--- | :--- |
| `↑`/`↓`, `j`/`k` | Select a profile |
| `Enter` | Launch it, or switch to it (confirm) |
| `s` | Stop: finish the request in flight, then stop the server and unload the model (confirm) |
| `x` | Kill: abort the request in flight now (prefill/decode) and unload (confirm). With no model loaded here, kills the process holding the selected profile's port (SIGTERM, SIGKILL after 10 s) |
| `m` | Override MTP draft depth for the next launch (profile → 0 … 4) |
| `p` / `h` / `l` | Profile details & equivalent command / request history / engine log |
| `r` | Reload profiles from disk |
| `q` | Quit (confirm when a model is loaded) |

Profile keys (JSON5: comments and trailing commas are fine; unknown keys and wrong types are errors). Anything omitted keeps the CLI default; `model` is required. Paths may start with `~/` or be relative to the profile file:

```json5
{
  "name": "Qwen4 35B · IQ3_XXS · 256k",   // shown in the dashboard (default: file name)
  "notes": "free text",
  "model": "~/models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
  "ple_gguf": "",                          // EXL3 directories only
  "host": "127.0.0.1", "port": 8095, "alias": "qwen4-35b",
  "ctx_size": 262144, "moe_cache_mib": 2688, "mtp": 3, "threads": 8, "kv_f16": false,
  "prefill_chunk": 256,                    // tokens per prefill microbatch (64..1024; ~0.6 MiB VRAM per token above 256)
  "temp": 1.0, "top_p": 0.95, "top_k": 20, "greedy": false,
  "presence_penalty": 0, "frequency_penalty": 0, "repeat_penalty": 1.0, "repeat_last_n": 256,
  "reasoning_effort": "high", "stats_interval": 3,
  "vision": false, "image_max_tokens": 576, // EXL3 only: CPU vision encoder, per-image token cap
  "env": {"CHUD_MOE_ADMIT": "1"}           // runtime tuning variables, set while this profile runs
}
```

### 3. HTTP Server Endpoints (`--serve`)
- `GET /health` or `GET /v1/health` — liveness check
- `GET /v1/models` — lists the loaded model alias
- `POST /v1/chat/completions` — OpenAI-compatible chat completions with:
  - Streaming SSE (`"stream": true`) and non-streaming responses
  - Reasoning (`<think>...</think>`) and tool-call parsing (`src/server/qwen_chat.odin`)
  - 3-level prefix cache for multi-turn agent workflows

Example request:
```bash
curl -s http://127.0.0.1:8095/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b",
    "messages": [{"role": "user", "content": "Write quicksort in Python."}],
    "max_tokens": 256,
    "temperature": 0.7,
    "stream": true
  }'
```

### 4. CLI Generation & Benchmarking
```bash
# Interactive chat template generation with MTP K=3
./chud \
  --model /home/daspork/models/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --ctx-size 131072 --moe-cache-mib 3072 --threads 8 \
  --chat --mtp 3 --temp 0.7 --top-k 20 --max-tokens 256 \
  --prompt "Write a clean, well-commented quicksort implementation in Python."

# Greedy benchmark with detailed per-phase [prof] and [mtp] breakdown (suppresses token stdout)
./chud \
  --model /home/daspork/models/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --ctx-size 131072 --moe-cache-mib 3072 --threads 8 \
  --chat --mtp 3 --greedy --bench --max-tokens 256 \
  --prompt "Write a clean, well-commented quicksort implementation in Python."
```

---

## CLI Flags & Environment Variables

### CLI Flags
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model <path.gguf>` | — | Path to GGUF model (shard 1 auto-discovers shard 2) |
| `--prompt <text>` | — | Input prompt for CLI mode |
| `--chat` | `false` | Wrap prompt in Qwen ChatML (`<\|im_start\|>user ...`) |
| `--max-tokens <N>` | `64` | Maximum tokens to generate |
| `--ctx-size <N>` | `4096` | Context window length (e.g. `131072` or `262144`) |
| `--moe-cache-mib <MiB>` | `256` | Trunk VRAM MoE LRU cache budget (`3072` @ 128k, `2816` @ 256k) |
| `--prefill-chunk <N>` | `256` | Tokens per prefill microbatch (`64`-`1024`). Larger chunks give each CPU-missed expert more tokens per decode; costs ~0.6 MiB VRAM per token above 256 |
| `--mtp <K>` | `3` | Multi-Token Prediction draft depth (`0` disables speculation, max `4`) |
| `--threads <N>` | `8` | Worker threads for AVX2 CPU MoE misses and PLE gathers |
| `--greedy` | `false` | Greedy argmax decoding |
| `--temp <f32>` | `0.7` | Sampling temperature (`<= 0` selects greedy; forwarded as `--serve` default) |
| `--top-p <f32>` | `0.95` | Nucleus sampling threshold (forwarded as `--serve` default) |
| `--top-k <N>` | `20` | Top-K sampling cutoff (`<= 64` uses GPU radix top-K; forwarded as `--serve` default) |
| `--presence-penalty <f32>` | `0.0` | OpenAI presence penalty over recent tokens (CLI & `--serve` default) |
| `--frequency-penalty <f32>` | `0.0` | OpenAI frequency penalty per occurrence in window (CLI & `--serve` default) |
| `--repeat-penalty <f32>` | `1.0` | Multiplicative repetition penalty (`1.0` disables; CLI & `--serve` default) |
| `--repeat-last-n <N>` | `256` | Token window size for repetition/frequency/presence penalties (`0` disables) |
| `--kv-f16` | `false` | Store QSA KV cache in FP16 instead of `Q4_0` |
| `--serve` | `false` | Run OpenAI-compatible HTTP server |
| `--host <addr>` | `127.0.0.1` | HTTP bind host |
| `--port <N>` | `8095` | HTTP bind port |
| `--alias <name>` | basename | Model ID reported by `/v1/models` |
| `--reasoning-effort <lvl>` | `high` | Default Qwen4 `--serve` effort when omitted (`off`, `low`, `high`, `xhigh`) |
| `--vision` | `false` | EXL3 only: load the BF16 vision tower from the safetensors and run it on the CPU (no VRAM). Images arrive as OpenAI `image_url` (or Anthropic `image` / `input_image`) content parts with base64 `data:` URLs; PNG, JPEG, BMP, QOI, TGA |
| `--image-max-tokens <N>` | `576` | Per-image cap: images are resized (aspect kept, sides multiple of 32) to at most `N * 32 * 32` px, one token per 32x32 block. 576 ≈ 768x768, ~4 s CPU encode; 256 ≈ 512x512, ~1.4 s |
| `--dashboard` | `false` | Interactive TUI that launches `profiles/*.json` in-process (see Dashboard & JSON Profiles) |
| `--profiles <dir>` | `profiles` | Profile directory for `--dashboard` |
| `--profile <file.json>` | — | Load settings (and `env`) from a JSON profile; implies `--serve` unless `--prompt` is given; other flags override |
| `--stats-interval <sec>` | `3` (`--serve`), `0` (CLI) | Periodic `[stats]` log interval (`0` disables) |
| `--bench` | `false` | Suppress token output and print detailed prefill/decode `[prof]` stats |
| `--parity-check` | `false` | Teacher-forced `B=1` vs `B=4` verify logit parity check |
| `--test-vk` | `false` | Verify Vulkan 1.3 Wave32, ReBAR, and async timeline transfer |
| `--test-quant` | `false` | Verify all 14 quant formats + `Q8_K` + `IQ4_NL` PLE vs scalar reference |
| `--test-vision [image]` | — | CPU only (no Vulkan): vision GEMM kernel check, then a timed encode of `image` (or a synthetic one) with `--model <exl3_dir>` |
| `--test-moe-cache` | `false` | Stress-test hybrid GPU-hit / CPU-miss MoE cache parity |
| `--vk-validation` | `false` | Enable Vulkan validation layers |

### Runtime Tuning Environment Variables
| Variable | Default | Purpose |
| :--- | :---: | :--- |
| `CHUD_CPU_Q8K` | `1` | Zen 3 AVX2 integer `Q8_K` dot products for CPU MoE misses (`0` = FP32) |
| `CHUD_EPHEM_PREFILL` | `1` | 48 MiB ephemeral VRAM streaming for `B>=32` prefill misses |
| `CHUD_FUSED_MOE` | `1` | BDA-unified grouped `moe_gu/dn` GPU dispatches (`B < 8`) |
| `CHUD_MOE_SPLIT_DMA` | `1` | Submit resident hits before promotion copy + Transfer Queue DMA |
| `CHUD_SMALLB_PROMO` | `2` | Max misses/layer pre-promoted during `2 <= B < 8` (MTP verify) |
| `CHUD_MOE_ADMIT` | `1` | TinyLFU decayed frequency admission gate on full cache eviction |
| `CHUD_MOE_REBAR` | `0` | Place MoE cache slots directly in ReBAR (opt-in; off by default) |
| `CHUD_MOE_TS` | `0` | Per-layer GPU timestamp profiling in `[prof] moe gpu` (forces sync wait) |
| `CHUD_GEMV4` | `1` | Weight-reusing 4-token `gemv4_*` kernels for `2 <= B < gemm_min_batch` |
| `CHUD_GEMM_MIN_B` | `8` | Batch threshold switching from `gemv4_*` to `B_TILE=32` `gemm_*` |
| `CHUD_EXL3_GEMM_MIN_B` | `32` | EXL3 GPU: smallest batch for `exl3_gemm_*` (decodes each trellis tile once per 32 tokens; also needs >= 32 workgroups). `0` = always `exl3_gemv4_*` |
| `CHUD_PLE_PREFETCH` | `1` | Async `MADV_WILLNEED` prefetch of the prompt's PLE table pages during prefill |
| `CHUD_PREFILL_TS` | `0` | Prefill GPU timestamps in `--bench`: `1` = busy/idle + dense/MoE split per chunk, `2` = also a per-kernel table |
| `CHUD_PREFIX_CACHE` | `1` | Persistent system-prompt checkpoints (`--serve`, Qwen4). `0` disables |
| `CHUD_PREFIX_CACHE_DIR` | `~/.cache/chud/prefix` | Where checkpoints are saved (a subfolder per model + KV format). Empty = RAM only. Honors `XDG_CACHE_HOME` |
| `CHUD_PREFIX_CACHE_MIB` | `1536` | RAM budget for checkpoints (least recently used dropped first; reloaded from disk on demand) |
| `CHUD_PREFIX_DISK_MIB` | `16384` | Disk budget for checkpoint files (least recently used removed first) |
| `CHUD_PREFIX_CKPT_INTERVAL` | `4096` | Extra checkpoint every N tokens inside a long system block |
| `CHUD_EXL3_CPU_WIDE_MIN_B` | `5` | EXL3 CPU misses: smallest batch that decodes each tile once per 32 tokens (16 for codebooks without an AVX2 decoder). `0` = always the 1-4 token kernels |

---

## How `chud` Works

### Memory & Execution Architecture
A 35B MoE model + 11 GB N-gram PLE table cannot fit in 8 GB of VRAM, so `chud` splits tensors across NVMe, Host RAM, and VRAM according to access frequency:

```text
+----------------------------------+     +---------------------------------------------+
|  NVMe SSD (mmap + MADV_RANDOM)   |     |  31 GiB Host RAM (Ryzen 7 5700X, 8T AVX2)   |
|  Shard 2: per_layer_token_embd   |     |  - Shard 1 mmap: all 40x256 routed experts  |
|  (11 GB IQ4_NL, lazy page-in)    |     |  - Integer Q8_K AVX2 CPU miss executor      |
+-----------------+----------------+     +----------------------+----------------------+
                  | IQ4_NL gather (KB/tok)                      |
                  | via ReBAR ring                              |  Cache misses run on CPU
                  v                                             |  concurrently with GPU hits;
+---------------------------------------------------------------+  partials merged via ReBAR;
|             RX 5700 XT 8 GB VRAM (448 GB/s GDDR6, 8 GB ReBAR) |  hot experts promoted via
|  - Dense Backbone (~1.93 GiB): DeltaNet, QSA, HC, Shared Exp  |  async Transfer Queue DMA
|  - State + KV (~0.94 GiB @ 128k / ~1.82 GiB @ 256k, Q4_0 KV)  |
|  - Verify Checkpoints (~252 MiB for MTP rollback)             |
|  - Trunk MoE LRU Cache (3072 MiB @ 128k / 2816 MiB @ 256k)    |
|  - Dedicated blk.40 MTP MoE Cache (128 MiB)                   |
|  - Ephemeral Prefill Stream Buffer (48 MiB, zero LRU impact)  |
+---------------------------------------------------------------+
```

### Per-Layer Hybrid MoE Flow
1. GPU computes the layer's dense block (Hyper-Connections → DeltaNet or QSA → Hyper-Connections → Router + Shared Expert Gate) and copies `cur` + `router_logits` + `shexp_gate` into `HOST_CACHED` `readback_buf` (read zero-copy on CPU).
2. Host runs top-8 routing and partitions experts into **GPU hits**, **promoted/ephemeral experts**, and **CPU misses**.
3. **Concurrent heterogeneous execution:**
   - **GPU (`compute_cmd_moe`):** Immediately launches Shared Expert + already-resident GPU hits via BDA-unified shaders with zero DMA wait.
   - **Split-DMA (`transfer_cmds[0..1]` + `compute_cmd2`):** While GPU chews through resident hits, CPU parallel-copies promoted (and during `B>=32` prefill, ephemeral) experts into a 2-slot double-buffered staging ring and submits async PCIe DMA + a second compute pass waiting on the DMA timeline semaphore.
   - **CPU (8-thread spin pool):** Quantizes `x` once into 32-element-sub-block `Q8_K` and evaluates all remaining miss experts from Host RAM using Zen 3 AVX2 integer dot products, then parallel AVX2-scatters weighted partials into a tiny ReBAR buffer.
4. **Async Queue Chaining:** MoE does **not** stall on a CPU fence at layer end — Layer `L+1`'s dense command buffer runs a `COMPUTE → COMPUTE` barrier and folds the ReBAR CPU-miss partial directly inside `hc_combine` on GPU.

---

## Key Techniques Used

### GPU / Vulkan 1.3 (RDNA 1 Wave32)
- **Explicit Wave32 locking (`VK_EXT_subgroup_size_control`):** Locks `requiredSubgroupSize = 32` across all compute pipelines, matching RDNA 1 native SIMD width with zero Wave64 lane waste.
- **3-Tier Quantized Matmul Dispatch (`src/quant/backend.odin`):**
  - `B = 1`: `gemv_*` (coalesced `uint16_t`/`uint32_t` weight loads, `subgroupShuffle` scale broadcast, SWAR 5-bit unpacking, branchless bitwise sign-OR for IQ formats).
  - `2 <= B < 8`: `gemv4_*` (reuses each weight load across up to 4 tokens in VGPRs + 4 KB cooperative LDS `X` tiles for `Q4_K`/`Q5_K`/`Q6_K` to avoid RDNA 1 16 KB L0 cache thrashing).
  - `B >= 8`: `gemm_*` (`B_TILE = 32` cooperative 16 KB LDS tiled GEMM using `vec4` FP32 tiles for `F32`/`BF16`/`Q8_0` and `f16vec4` tiles with FP32 accumulators for `Q4_K..IQ2_S`).
- **64-bit BDA-Unified MoE (`GL_EXT_buffer_reference`):** Keeps VRAM allocations in 512 MiB slabs (avoiding RADV Navi10 GTT spill on multi-GB BOs) while executing all hit experts across all slabs in at most 2 dispatches per stage (`moe_gu1/dn1` + `moe_gu/dn`). At `B <= 4`, reads directly from `cur_buf` via packed token indices (eliminating `moe_gather_tokens`), overlaps Shared Expert with routed hits, and fuses `moe_scale_shexp` into `moe_scatter_add`.
- **Ping-Pong Descriptor Pools & Async Queue Chaining:** Dedicated `desc_pool_dense` / `desc_pool_moe` and `compute_cmd_moe` allow MoE Layer `L` to overlap with Layer `L+1` recording/submission, dropping MoE GPU fence wait to `0.03 ms/step`.
- **Double-Buffered Staging Ring & Ephemeral Prefill Streaming:** `2 × 48 MiB` staging slots with per-slot timeline semaphores overlap PCIe Gen4 DMA across layers. During `B >= 32` prefill, up to ~30 extra cold miss experts/layer stream into a dedicated 48 MiB ephemeral VRAM buffer without evicting hot decode LRU slots — cutting prefill CPU MoE time by >2×.
- **Pure-GPU Sparse QSA Top-K (`shaders/qsa_topk.comp`):** 4-pass 256-bin radix select finds the exact top-512 pools (`2,048` tokens) directly in VRAM with sub-batching inside the 16 MiB score buffer and wave-level overlap (`idx_q_proj` with QKV, `qsa_qnorm` with `qk_rope`, `qsa_index` with `kv_write`). Removes all mid-layer GPU→CPU syncs and unlocks full `B=256` prefill chunks at 256k context.
- **Multi-Query Dense QSA Prefill & Split-K FlashDecoding:** `qsa_attn_prefill.comp` shares K/V LDS tiles across 4 query tokens × 8 GQA heads (4× fewer `Q4_0` KV loads/dequants); `qsa_attn_split.comp` uses `uint16_t` `Q4_0` loads + 4-token block softmax for low-latency sparse decode.
- **Register-Resident Gated DeltaNet & Vectorized Hyper-Connections:** `deltanet_step.comp` keeps each `128×128` recurrent state matrix purely in VGPRs across the entire batch (1 VRAM load + 1 VRAM store per chunk). `hc_grouped_norm.comp` caches `2 × vec4` (8 floats/thread) in VGPRs to halve VRAM reads, and `hc_combine.comp` reads `BLK`/`EXT` (including ReBAR partials) once across all 4 streams.
- **GPU Argmax & Stage-1 Radix Top-K Sampling (`logits_argmax.comp`, `logits_topk.comp`):** Reduces 248,320 logits per token to 2 KB (greedy) or 10 KB (`top_k=20` sampled) in VRAM before readback.

### CPU / Zen 3 AVX2
- **32-Element Sub-Block `Q8_K` Integer Kernels (`src/cpu/avx2_kernels.c`):** Quantizes activations once into 320-byte `chud_block_q8_k` blocks (`float d[8]`, 32 elements/sub-block to preserve Qwen4 SwiGLU outlier accuracy) and computes `vpmaddubsw`/`vpmaddwd` integer dot products (`M=1..4` register-tiled) with zero-copy indexed token lookup across `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, and `Q4_K`.
- **Lock-Free Spin-Wait Thread Pool (`src/cpu/thread_pool.odin`):** Dekker spin-wait fast path avoids ~120 futex wakeups per decode step during low-latency decode while parking cleanly when idle.
- **TinyLFU Decayed Frequency Admission (`src/model/moe_cache.odin`):** Tracks decayed usage counts across all routed experts and only evicts the LRU tail when a candidate is strictly hotter, preventing decode cache thrashing.

### Speculative Decoding & Multi-Turn Serving
- **Multi-Token Prediction (`blk.40`, `src/model/qwen4_mtp.odin`):** Drafts `K=3` tokens via `blk.40` (with a dedicated 128 MiB `Q4_K` MoE cache), verifies all `K+1 = 4` tokens in one batched trunk pass using lossless Leviathan rejection sampling (or exact greedy match), fuses GPU recurrent state rollback + `idx_raw_ring` restore into one submit (`~0.2 ms`), and **merges accepted-draft `blk.40` catch-up into the next step's `draft d=0`** as a single causal pass (`catchup = 0.0 ms`).
- **3-Level Prefix Cache (`src/server/http_server.odin`):** Maintains `live_tokens` (0 ms exact append), `turn_snaps` (~4 ms host snapshot restore of one of the last 4 pre-generation boundaries, immune to assistant re-encoding drift and to side requests that branch off the conversation), and a persistent tree of system-prompt checkpoints (`src/server/prefix_cache.odin`).
- **Persistent System-Prompt Cache:** DeltaNet layers can only resume from a saved recurrent state, so the server checkpoints the leading system block (chud's effort + tools header, each system message, and every 4096 tokens) as it prefills it: the state blob (~63 MiB) plus the attention KV segment since the previous checkpoint. Any later request restores the deepest checkpoint matching its prompt and prefills only the rest, so several clients (e.g. `pi` and `opencode`) each keep their system prompt cached, and an edit near the end of a system prompt (date, working directory) re-processes only from the last checkpoint before it. Checkpoints are written to `~/.cache/chud/prefix` and survive restarts. Changing the reasoning effort changes the first system tokens, so each effort level caches separately.

---

## Testing & Parity Verification

```bash
# Vulkan 1.3 Wave32 + ReBAR + async transfer self-test
./chud --test-vk

# All 14 quant formats (GPU Wave32 + AVX2 + Q8_K indexed + IQ4_NL PLE vs scalar ref)
./chud --test-quant --threads 8

# Hybrid MoE cache concurrent GPU/CPU stress test (Q8_K and strict FP32)
./chud --test-moe-cache --moe-cache-mib 256 --threads 8
CHUD_CPU_Q8K=0 ./chud --test-moe-cache --moe-cache-mib 256 --threads 8

# Full-model teacher-forced B=1 vs B=4 MTP verify parity check
./chud \
  --model /home/daspork/models/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --ctx-size 131072 --moe-cache-mib 3072 --threads 8 \
  --parity-check --mtp 3 --max-tokens 128 --chat \
  --prompt "Write a clean, well-commented quicksort implementation in Python."
```

---

## Project Layout

```text
chud/
├── build.sh                     # Shader + AVX2 C + Odin build script
├── run-qwen4-128k.sh            # Safe 128k context --serve launch script (3072 MiB cache)
├── run-qwen4-256k.sh            # Safe 256k context --serve launch script (2816 MiB cache)
├── profiles/*.json              # Launch profiles for --dashboard / --profile
├── shaders/                     # GLSL 4.60 / Vulkan 1.3 Wave32 compute shaders
│   ├── common.glsl, gemv_main.glsl
│   ├── gemv_*.comp              # B=1, B=4 (gemv4), and BDA MoE (moe_gu/dn/gu1/dn1) kernels
│   ├── gemm_*.comp              # B_TILE=32 cooperative LDS tiled prefill GEMM kernels
│   ├── deltanet_*.comp          # Fused Gated DeltaNet conv1d + register-resident step
│   ├── qsa_*.comp               # QSA pool, index, GPU radix top-K, prefill & Split-K attn
│   ├── hc_*.comp, ple_*.comp    # Hyper-Connections & N-gram PLE kernels
│   └── logits_{argmax,topk}.comp, moe_*.comp, mtp_eh_fuse.comp
└── src/
    ├── main.odin                # CLI entry point, self-tests, parity check, benchmarks
    ├── dashboard.odin           # --dashboard: TUI, engine thread, log capture
    ├── profile.odin             # JSON profile loader/validator (--profile, --dashboard)
    ├── dash/                    # Raw-mode terminal + cell canvas, host sensors (sysfs/RAPL)
    ├── telemetry/               # Mutex-guarded live engine snapshot (published by model + server)
    ├── vk/                      # Vulkan 1.3 context, slab/ReBAR/staging memory, pipelines
    ├── gguf/                    # Zero-copy multi-shard GGUF mmap loader
    ├── tokenizer/               # Embedded GGUF BPE tokenizer
    ├── quant/                   # Pluggable Quant_Backend, IQ tables, scalar reference
    ├── cpu/                     # Zen 3 AVX2 C kernels (Q8_K + FP32) & lock-free thread pool
    ├── model/                   # Qwen4, Qwen4 MTP, Hybrid MoE cache, Qwen3.5, Sampler, stats
    └── server/                  # OpenAI-compatible HTTP/SSE server & Qwen ChatML/tool parser
```
