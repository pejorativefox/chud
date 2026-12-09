# Implementation Plan: `chud` — Odin + Vulkan Inference Engine for RX 5700 XT (`darksun`)

## Goal Description

Build a standalone, from-scratch LLM inference engine (`chud`) in **Odin + Vulkan + GLSL/SPIR-V** (with 8-thread AVX2 CPU kernels for MoE cache misses), specifically engineered for **`darksun`** (**AMD Ryzen 7 5700X + AMD Radeon RX 5700 XT 8 GB w/ ReBAR + 31 GiB RAM**).

- **Primary Model & Quant Target:** **Qwen4-35B-A3B** (`general.architecture = qwen4exp`) using your existing **GGUF `UD-IQ3_XXS` / `UD-IQ2_XS`** shards in `darksun:~/models`, targeting text-only decode/prefill in v1 and benchmarking directly against your current `run-qwen4-35b.sh` baseline (**~45 tok/s** at 131k context).
- **Core Execution Architecture:** **All routed MoE experts live in Host RAM**, paired with a **3072 MiB VRAM LRU Cache** on the RX 5700 XT:
  - **Cache-hit experts** execute on the **RX 5700 XT** (Vulkan Wave32, 448 GB/s GDDR6).
  - **Cache-miss experts** execute immediately on the **Ryzen 7 5700X** (8 threads, AVX2) from RAM without stalling the GPU over PCIe, while hot experts are lazily promoted into the 3072 MiB VRAM cache.
- **Future-Proofing for EXL3:** All linear/MoE matmul dispatch goes through a clean **`Quant_Backend` interface**, allowing **EXL3** (`mul1`/`mcg` trellis + `WHT128`) to be plugged in as a second quant backend later without rewriting the model graph, MoE cache, or Vulkan runtime.

---

## Target Hardware & Verified GGUF Schema (`darksun`)

### `darksun` Hardware Envelope
| Spec | Verified `darksun` Value | Design Implication |
| :--- | :--- | :--- |
| **CPU** | AMD Ryzen 7 5700X (8C / 16T, Zen 3, AVX2) | 8-thread worker pool (`--threads 8`) for MoE cache-miss execution and CPU-side `IQ4_NL` N-gram PLE lookups. |
| **GPU** | AMD Radeon RX 5700 XT (`Navi 10` rev c1, `gfx1010`, 40 CUs / 20 WGPs) | Vulkan 1.3 via Mesa RADV (`/usr/lib64/libvulkan.so.1.4.363`). Lock **Wave32** (`subgroupSize = 32`), packed `f16vec2` VALU FMA, FP32 accumulators, ≤16–32 KB LDS per workgroup. No WMMA (`VK_KHR_cooperative_matrix`). |
| **VRAM & ReBAR** | **8 GB GDDR6 (448 GB/s)**, **8 GB ReBAR enabled** (`Region 0 [size=8G]`) | Zero-copy/direct CPU→VRAM writes for tiny per-token uploads (N-gram PLE slices, router weights, CPU-miss partial sums) + Transfer Queue DMA for bulk MoE expert promotions. |
| **Host RAM** | **31 GiB DDR4** | Holds all routed MoE experts (~12–16 GB) + OS page cache for lazy `mmap` of shard 2 (`per_layer_token_embd`, 11 GB). |

### Verified Tensor Quant Types (`Qwen4-35B-A3B-UD-IQ3_XXS`)
Inspected directly from `darksun:~/models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-0000{1,2}-of-00002.gguf` (`arch = qwen4exp`):

| Role | GGML Types Present | Count | Execution Target |
| :--- | :--- | :---: | :--- |
| **Routed MoE Experts** (`ffn_{gate,up,down}_exps`, 256 experts/layer) | `IQ3_XXS` (48), `IQ3_S` (40), `Q4_K` (25), `IQ4_XS` (24) *(+ `IQ2_XS` for `UD-IQ2_XS`)* | 137 | **RAM-resident**; **Vulkan Wave32** on 3 GB VRAM cache hit, **AVX2 CPU** on cache miss |
| **Dense Backbone** (DeltaNet, QSA, Shared Experts, Hyper-Connections `hc_*`, `ple_key`, `ple_conv1d`, Routers, Norms) | `Q8_0` (382), `F32` (335), `Q6_K` (31), `BF16` (24), `F16` (1) | 773 | **Pinned in RX 5700 XT VRAM** (Vulkan Wave32) |
| **Token & N-gram PLE Embeddings** (`token_embd`, shard 2 `per_layer_token_embd` `(128, 160003584)`) | `IQ4_NL` (2 tensors, ~11 GB for PLE) | 2 | **CPU `mmap` (`MADV_RANDOM`, lazy)** → gather active rows → upload KB/token over ReBAR |
| **QSA KV Cache (131k ctx)** | `Q4_0` | 10 layers | **Pinned in RX 5700 XT VRAM** |

### Hybrid RAM-MoE + 3 GB VRAM Cache Architecture

```mermaid
flowchart LR
    subgraph Disk["NVMe SSD (mmap + MADV_RANDOM)"]
        PLE["Shard 2: per_layer_token_embd\n11 GB IQ4_NL (lazy page-in)"]
    end

    subgraph RAM["31 GiB Host RAM (Ryzen 7 5700X, 8 Threads AVX2)"]
        AllMoE["All Routed MoE Experts (Shard 1 mmap)\nIQ3_XXS / IQ3_S / IQ4_XS / Q4_K"]
        CPUMiss["AVX2 CPU MoE Executor\nEvaluates cache-miss experts\nconcurrently with GPU hits"]
    end

    subgraph VRAM["RX 5700 XT 8 GB VRAM (448 GB/s, 8 GB ReBAR)"]
        Dense["Pinned Dense Layers (~1.5 GB)\nQ8_0 / Q6_K / BF16 / F32"]
        State["131k Q4_0 QSA KV Cache\n+ 30 DeltaNet States (~3.0 GB)"]
        Cache["3072 MiB MoE Expert LRU Cache\nVulkan Wave32 GEMV on cache hits"]
    end

    PLE -->|"IQ4_NL gather (KB/tok) via ReBAR"| Dense
    AllMoE -->|"Cache Misses"| CPUMiss
    CPUMiss -->|"Sum partial outputs via ReBAR"| Dense
    AllMoE -.->|"Async LRU Promotion (Transfer Queue)"| Cache
    Cache <--> Dense
    State <--> Dense
```

> [!IMPORTANT]
> **Why GPU-hit + CPU-miss concurrency is the secret to ~45 tok/s:**
> When the router picks 8 experts for a layer, say 5 are **hits** in the 3072 MiB VRAM cache and 3 are **misses** in RAM:
> 1. The **RX 5700 XT** immediately dispatches the 5 hit experts + 1 shared expert at 448 GB/s.
> 2. Simultaneously, the **Ryzen 7 5700X (8 threads)** evaluates the 3 miss experts in RAM using AVX2, then writes the small FP32 partial sum vector (`2048 floats = 8 KB`) straight into ReBAR VRAM to be reduced with the GPU output.
> 3. Hot miss experts are asynchronously promoted into the 3072 MiB VRAM LRU cache via the Transfer Queue so subsequent tokens hit VRAM.

---

## User Review Required

> [!NOTE]
> **Toolchain Verified:**
> - Local dev box: `odin version dev-2026-10:c6ea676c6`, `glslangValidator`, `gcc`/`g++`, `python3` all verified working.
> - Target box (`darksun`): `/usr/lib64/libvulkan.so.1.4.363`, `glslangValidator`, `gcc`/`g++`, and `python3` installed, ready to run deployed binaries and `.spv` shaders directly on the RX 5700 XT.

---

## Proposed Changes

All code will live in `/home/daspork/repos/chud`.

### Component 1: Build System & Project Layout

#### [NEW] `build.sh`
- Compiles all `shaders/*.comp` → `shaders/spv/*.spv` with `glslangValidator -V --target-env vulkan1.3`.
- Compiles the optional tiny C/AVX2 SIMD helper library (`src/cpu/avx2_moe.c` with `gcc -O3 -march=znver3 -mavx2 -mfma -mf16c`) linked into Odin via `foreign` — giving us guaranteed Zen 3 AVX2 throughput for MoE cache misses without fighting compiler auto-vectorization.
- Builds the Odin binary (`odin build src -out:chud`).

---

### Component 2: Vulkan 1.3 RDNA 1 Runtime (`src/vk/`)

#### [NEW] `src/vk/context.odin`
- Uses `vendor:vulkan` (dynamic `libvulkan.so.1`).
- Enforces the RDNA 1 feature contract: `shaderFloat16`, `shaderInt8`, `storageBuffer16BitAccess`, `shaderSubgroupExtendedTypes`, `timelineSemaphore`, `bufferDeviceAddress`, `subgroupSizeControl` (locked to **Wave32**).
- Detects **8 GB ReBAR** (`DEVICE_LOCAL_BIT | HOST_VISIBLE_BIT | HOST_COHERENT_BIT` heap ≥ 4 GB) for direct low-latency small uploads, plus creates a dedicated **Transfer Queue** for async MoE expert promotion.

#### [NEW] `src/vk/memory.odin` & `src/vk/pipeline.odin`
- Explicit pool allocator: `VRAM_PINNED`, `VRAM_MOE_CACHE` (default `3072 MiB`), `REBAR_UPLOAD` (tiny per-token ring for PLE + CPU-miss partial sums), and `HOST_STAGING`.
- Compute pipeline loader locking `requiredSubgroupSize = 32` (`VK_EXT_subgroup_size_control`).

---

### Component 3: Zero-Copy GGUF Loader & Pluggable Quant Interface (`src/gguf/`, `src/quant/`)

#### [NEW] `src/gguf/loader.odin`
- Zero-copy `mmap` loader supporting multi-shard GGUF files (`00001-of-00002`, `00002-of-00002`).
- Applies `madvise(MADV_RANDOM)` to `per_layer_token_embd` (shard 2, 11 GB `IQ4_NL`) and `madvise(MADV_WILLNEED)` / normal paging to shard 1 routed experts.
- Parses all `qwen4exp` hyperparameters + embedded BPE tokenizer metadata directly from GGUF KV pairs.

#### [NEW] `src/quant/backend.odin`
- Clean pluggable quant interface decoupling the model graph & MoE cache from any single quantization format:
```odin
Quant_Format :: enum {
    F32, F16, BF16,
    Q4_0, Q8_0, Q4_K, Q6_K,
    IQ2_XS, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL,
    EXL3_MUL1, EXL3_MCG, // Phase 4 plug-in
}

// Dispatches batch=1 GEMV or batch>1 GEMM on GPU (Vulkan) or CPU (AVX2)
Quant_Linear_VTable :: struct {
    gpu_gemv: proc(ctx: ^vk.Context, cmd: vk.CommandBuffer, w: Tensor_View, x, y: vk.Buffer, m, n, k: u32),
    gpu_gemm: proc(ctx: ^vk.Context, cmd: vk.CommandBuffer, w: Tensor_View, x, y: vk.Buffer, m, n, k: u32),
    cpu_gemv: proc(w_ptr: rawptr, x: []f32, y: []f32, n, k: int, threads: ^Thread_Pool),
}
```

---

### Component 4: Vulkan Wave32 Shaders (`shaders/`) & Zen 3 AVX2 CPU Kernels (`src/cpu/`)

#### [NEW] `shaders/gemv_q8_0.comp`, `shaders/gemv_q6_k.comp`, `shaders/gemv_q4_k.comp`, `shaders/gemv_bf16.comp`
- Dense backbone GEMV (`M=1`) and tiled GEMM (`M>1`) kernels tuned for RX 5700 XT Wave32 (40 CUs, ≤16 KB LDS, FP32 accumulation).

#### [NEW] `shaders/gemv_iq3_xxs.comp`, `shaders/gemv_iq3_s.comp`, `shaders/gemv_iq4_xs.comp`, `shaders/gemv_iq2_xs.comp`
- Vulkan Wave32 dequant-on-the-fly GEMV kernels for **VRAM cache-hit MoE experts**.
- Constant 256-entry IQ grid LUTs stored in uniform/storage buffers (cached in RDNA 1 L0/L1 scalar/vector cache).

#### [NEW] `src/cpu/avx2_moe.c` & `src/cpu/thread_pool.odin`
- 8-thread spin-wait thread pool (`--threads 8`, zero OS sleep jitter during decode).
- Hand-tuned Zen 3 AVX2 (`-march=znver3`) `vec_dot` kernels for `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `IQ2_XS` (MoE cache misses) and `IQ4_NL` (N-gram PLE row gather).

---

### Component 5: Hybrid RAM-MoE + 3072 MiB VRAM LRU Cache (`src/model/moe_cache.odin`)

#### [NEW] `src/model/moe_cache.odin`
- Fixed-slot LRU table in `VRAM_MOE_CACHE` (default `3072 MiB`), indexed by `(layer_idx, expert_id)`.
- Per-layer MoE execution flow:
  1. Router computes top-8 `expert_ids` + weights on GPU, writes the 8 IDs/weights to ReBAR-visible buffer.
  2. Host partitions top-8 into `gpu_hits` and `cpu_misses`.
  3. **In parallel:**
     - GPU runs `shared_expert` + `gpu_hits` (Vulkan Wave32).
     - 8-thread Zen 3 AVX2 pool runs `cpu_misses` directly from RAM-resident shard 1.
  4. CPU writes its partial output (`2048 × f32 = 8 KB`) to ReBAR; GPU adds it to the GPU sum and continues to the next layer.
  5. Frequency-gated LRU policy promotes hot miss experts into `VRAM_MOE_CACHE` on the Transfer Queue (avoiding thrashing on one-off cold experts).

---

### Component 6: `qwen4exp` Forward Pass (`src/model/`, `shaders/`)

#### [NEW] `shaders/deltanet_step.comp` & `src/model/deltanet.odin`
- 30 Gated DeltaNet layers (3 of every 4 layers): short `conv1d` state + recurrent state matrix $\mathbf{S}_t$ update in VRAM (`α` decay, `β` delta write gate, output projection).

#### [NEW] `shaders/qsa_index.comp`, `shaders/qsa_attn_q4.comp` & `src/model/qsa.odin`
- 10 Qwen Sparse Attention layers (every 4th layer):
  - **Q4_0 quantized KV cache** sized for **131,072-token context** in VRAM.
  - Block indexer + selective Flash-style sparse attention over top-$K$ blocks.

#### [NEW] `src/model/qwen4.odin`
- Orchestrates the 40-layer `qwen4exp` graph:
  - `IQ4_NL` `token_embd` + `per_layer_token_embd` (CPU `mmap` + `ple_conv1d` / `ple_key`).
  - **Hyper-Connections / 4-stream Gated Residuals** (`hc_attn_down_inject`, etc.).
  - 3:1 DeltaNet / QSA alternation + Hybrid MoE cache + top-k/top-p/temperature sampler.

---

### Component 7: Phase 4 Plug-in — EXL3 Backend (Deferred Until `qwen4exp` Matches Baseline)
- Drop in `shaders/exl3_wht128.comp`, `shaders/exl3_gemv.comp` (Wave32, referencing `darksun:~/models/exl3-vulkan/ggml/src/ggml-vulkan/vulkan-shaders/exl3_common.glsl`), and `src/cpu/avx2_exl3.c` behind the exact same `Quant_Linear_VTable`.

---

## Verification Plan

### Automated Tests

1. **Phase 1 — Vulkan RDNA 1 & Quant Kernel Parity**
   - Command: `./build.sh && ./chud --test-vk && ./chud --test-quant`
   - Verifies: Wave32 subgroup locking, ReBAR detection, and bit-accurate parity between Vulkan Wave32 shaders, Zen 3 AVX2 CPU kernels, and scalar reference for `Q8_0`, `Q6_K`, `Q4_K`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL` (`max_abs_err < 1e-3`).

2. **Phase 2 — Small GGUF Bring-Up + MoE Cache Stress Test**
   - Command (on `darksun`): `./chud --model ~/models/Qwen3.5-4B-Q4_K_M.gguf --prompt "Hello" --max-tokens 32 --greedy`
   - Command: `./chud --test-moe-cache --moe-cache-mib 256`
   - Verifies: End-to-end GGUF loading, tokenizer, GPU compute, and concurrent GPU-hit + CPU-miss MoE reduction under artificial cache eviction pressure.

3. **Phase 3 — `Qwen4-35B-A3B-UD-IQ3_XXS` Parity & Throughput Benchmark on `darksun`**
   - Command (on `darksun`):
     `./chud --model ~/models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf --ctx-size 131072 --moe-cache-mib 3072 --threads 8 --bench`
   - Verifies:
     - Layer-by-layer output parity against `llama.cpp` reference dump (`max_abs_err < 2e-3`).
     - Zero OOM within 8 GB VRAM + 31 GiB RAM at 131k context.
     - Measures `tok/s`, MoE cache hit rate, GPU vs. CPU miss overlap time, and compares directly against `run-qwen4-35b.sh` (~45 tok/s).

### Manual Verification
- Run `./chud --vk-validation --test-quant` to confirm zero Vulkan synchronization hazards or out-of-bounds descriptor accesses.
- Compare coherent multi-turn text generation output on `darksun` against your current `llama-server` instance.

---

## Active Handoff: Qwen4 `blk.40` MTP Speculative Decoding (Gitea Issue #1)

**Session Handoff Snapshot (2026-12-08)**
- **Repo:** `/home/daspork/repos/chud` on `main` (HEAD `2f00a96`, **dirty / uncommitted** with working MTP v2 implementation).
- **Goal:** Implement & optimize Qwen4 `blk.40` Multi-Token Prediction (MTP) speculative decoding (Gitea issue #1: `https://pjfox.xyz/git/daspork/chud/issues/1`) to beat `llama.cpp` 3-token MTP (~45 tok/s) and reach **~50–65+ tok/s** on `Qwen4-35B-A3B-UD-IQ2_XS` @ 131k ctx on `darksun`.
- **Completed & Pushed Prior Milestones (`origin/main`):**
  - `2b128c5`: Phases 1–3 (Vulkan 1.3 Wave32 + ReBAR, multi-shard GGUF loader, 14-format GPU/AVX2 Quant Backend, Hybrid MoE VRAM LRU Cache, `Qwen3.5-4B` 32/32 exact match, `Qwen4-35B-A3B` 131k ctx).
  - `0091e7b`: Batched `B=256` prefill (`8x16` XOR-swizzled LDS-tiled Wave32 GEMM, VGPR-resident DeltaNet, expert-grouped hybrid MoE prefill + batched async pre-promotion -> `158.8–184.6 tok/s`, beating `llama-completion` b12977 by +73.6%).
  - `b18ed9a`: OpenAI HTTP/SSE server (`--serve --port 8095 --alias qwen4-35b`), exact Qwen4 chat template + canonical sorted-key `<tools>` JSON + XML `<tool_call>` parser, 3-level prefix cache, batched QSA sparse prefill (`pos >= 2052`), `pi` agent integration (`~/.pi/agent/models.json` `local-chud`).
  - `2f00a96`: FlashDecoding Split-K + GQA-grouped Wave32 QSA attention (`qsa_attn_split.comp` / `qsa_attn_reduce.comp`), boosting 2,391-tok sparse context decode `18.72 -> 32.30 tok/s` (+72.5%).
- **Strict Boundary:** NEVER read `/home/daspork/models/exl3-vulkan/src/models/qwen4exp.cpp`. (Reading GGUF headers in `~/models` and fetching public upstream `ggml-org/llama.cpp` is fine.)
- **Build Note (Sandbox):** Shaders (`glslangValidator`), AVX2 C kernels (`gcc`), and Vulkan self-tests (`--test-vk`, `--test-quant`, `--test-moe-cache`) run inside the sandbox. `odin` (`/home/daspork/repos/Odin/odin`) and `/home/daspork/models/...` are outside the workspace sandbox mount, so run `odin build src -out:chud -o:speed -no-bounds-check -extra-linker-flags:"-lm -lpthread"` and model runs with `BypassSandbox: true`.

### 0. Session 2 Progress (2026-12-08) — verify 82 -> 52 ms, decode 33 -> 49 tok/s

- **Branch:** MTP v2 checkpointed as `31d5b68` on branch `mtp-wip` (`main` untouched at `2f00a96`). Session-2 changes below are uncommitted on top.
- **Profiler:** `qwen4_forward_batch_ext` now prints `[prof]` per-call wall-clock (prep / DeltaNet layers / QSA layers / qsa_sel / route / MoE / head) bucketed B=1, B=2..8, B>8, plus a small-B MoE breakdown (bucket / promo memcpy / record / CPU misses / GPU wait). Reset after prefill, printed at end of `--bench`.
- **Findings at B=4 verify (before):** DeltaNet 30.0 ms vs 12.6 at B=1, QSA 9.5 vs 3.5, head 4.6 vs 1.9, MoE 38 vs 10.4 (of which ~31 ms were AVX2 CPU misses: ~7.5 miss experts/layer at B=4 vs ~1.6 at B=1). `prep` is NOT a bottleneck (one-off noise). Just raising the gemm threshold made it worse (plain `gemv_*` re-reads weights per token).
- **Fix 1 — `gemv4_*` multi-token kernels:** all 14 `gemv_*.comp` rewritten around `GEMV_PROLOGUE/EPILOGUE` (`shaders/common.glsl`); `build.sh` also compiles each with `-DGEMV_NB=4` -> `gemv4_*.spv`. Each dequantized weight is reused for 4 tokens in VGPRs (no LDS/barriers); partial tiles clamp the X row (branch-free). Backend: B=1 `gemv`, 2 <= B < `gemm_min_batch` (default **8**) `gemv4`, else `gemm`. Env: `CHUD_GEMV4=0`, `CHUD_GEMM_MIN_B=N`. `--test-quant` now checks every format at B = 1,2,3,4,5,7,23 (all three paths) with poisoned outputs.
- **Fix 2 — small-batch MoE pre-promotion:** `moe_forward_prefill` can now pre-promote misses for 2 <= B < 8 (min count 1). Trunk cache default **2/layer** (`moe_cache_set_small_b_promo`, env `CHUD_SMALLB_PROMO`); MTP-head cache unaffected. Sweep 0/2/4/8/16 -> 38.3 / 49.2 / 47.9 / 45.6 / 35.6 tok/s.
- **Parity tool:** `--parity-check --mtp 3 --max-tokens 128 --prompt ...` teacher-forces the same tokens through B=1 twice and B=4 verify and reports max |dlogit| + argmax agreement. Result: 128/128 argmax agreement; B=1 vs B=4 diff (0.295) == B=1 vs B=1 replay noise floor (0.291). The noise is MoE cache state (GPU-hit vs AVX2-miss evaluation), pre-existing; it is why greedy `--mtp 0` vs `--mtp 3` text can split at near-ties (the old build split too, on chat at byte 323).
- **Benchmarks (UD-IQ2_XS, 131k ctx, 3072 MiB, greedy, 256 tok, warm):**

  | decode tok/s | mtp 0 | mtp 2 | mtp 3 | mtp 4 |
  |---|---|---|---|---|
  | chat quicksort (25-tok prompt) | 35.2 | 47.9 | **49.1** | 40.9 |
  | raw prose (135-tok prompt)     | 36.6 | 44.8 | **45.6** | 36.5 |

  Keep default `--mtp 3`. Verify B=4 breakdown now: DeltaNet 15.6, QSA 5.0, MoE 27.7, head 3.6 ms.
- **Session 3 — expert-dispatch fusion (uncommitted on top of `439c799`):**
  - `gemv_*.comp` bodies are now `row_dot()` + shared `shaders/gemv_main.glsl`; `build.sh` emits per format: `gemv_`, `gemv4_`, `moe_gu_`/`moe_dn_` (4-token tiles), `moe_gu1_`/`moe_dn1_` (single-token groups). `moe_gu_*` = gate (subgroups 0,1) + up (subgroups 2,3) + SwiGLU via LDS in one dispatch over all hit groups; `moe_dn_*` = down. Used for 2 <= B < 8 when a layer's hit experts share formats (`moe_use_grouped`/`moe_record_grouped`); env `CHUD_FUSED_MOE=0` = old per-expert path. Bit-identical (`--parity-check` unchanged).
  - **Result: fusion does NOT speed up the GPU** (gate/up ~134-137 us, down ~73-75 us per layer either way); it only trims ~0.4 ms/verify of CPU recording. Each expert dispatch takes ~3.8 us regardless of grouping.
  - Ruled out (measured, reverted): one 3 GiB cache buffer (5x slower kernels + 4x slower load, BO likely lands in GTT; keep 512 MiB slabs); 4x unrolling the IQ block loop for ILP (no change); GPU DPM (clocks sit at 2100/875 MHz during decode).
  - Kept: GPU timestamps in `[prof] moe gpu ...` (small-B MoE command buffer stages); promotion memcpy split into 128 KiB chunks over all threads (4.7 -> 4.4 ms/verify); opt-in `CHUD_MOE_REBAR=1` (expert slots host-visible -> direct-ReBAR promotion: removes ~2.5 ms DMA wait but copy over PCIe costs +2.4 ms and dense kernels get ~3% slower -> net neutral, off by default).
  - Per-layer MoE critical path at B=4 (~675 us): bucket 13, promo memcpy 110, record 35, CPU misses ~270 (3.1 experts x ~87 us), then ~190 us waiting on a GPU that only needs ~240 us but starts ~220 us late (promotion DMA, ~7 GB/s effective).
  - Bench now: chat 35.5 (mtp0) / 49.9 (mtp3), raw 40.1 / 47.8 tok/s (within run-to-run noise of session 2).
- **Next targets (MoE is now >50% of verify):**
  0. Get a real GPU profile (RGP via `RADV_THREAD_TRACE`) of one verify step to learn why an expert GEMV takes ~3.8 us for ~0.3 MB (~80 GB/s) before more kernel work; and take the promotion DMA off the critical path (submit hits + shared expert first, promoted experts in a second submit).
  1. ~~Fuse per-expert dispatches~~ — done in session 3, no GPU gain (see above).
  2. ~~Split promotion copies / direct ReBAR~~ — done/measured in session 3; remaining lever is overlapping the DMA with the hit submit (item 0).
  3. `--mtp 4` (B=5) pays for two gemv4 tiles: add an NB=8 variant if K=4 becomes worthwhile.
  4. Draft 9.3 ms/step and handoff items 3–5 below are still open.

#### Session 4 — leaks, live stats, cache admission
- Temp-arena leaks fixed (`DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD` per forward/layer, periodic `free_all` in decode loops): prefill RSS 4.76 GB -> 112 MiB.
- `--stats-interval N` (default 3 s with `--serve`): `src/model/live_stats.odin` prints tok/s, MTP acceptance, `moe hit / fetch / cpu-miss / promo / rej`, CPU% and RSS.
- `gpu_hits` now counts only experts already resident; experts copied in on demand for the current verify step are `fetch_hits`. The old "hit %" included them, which hid the churn.
- Cache thrash (pi session: ~1,270 promotions/s with 3,001 slots): `mc.freq` only counted misses and never decayed, B<8 ran two promotion paths, and eviction was pure LRU. Now TinyLFU-style:
  - every routed expert bumps `freq` (min(cnt,4)), all counts halve every `num_slots*16` bumps;
  - a full cache only replaces the LRU victim if the candidate is strictly hotter (`moe_admit`);
  - step-4 post-promotion is skipped when small-B pre-promotion ran.
  - `CHUD_MOE_ADMIT=0` disables admission.
- Server A/B (2 turns, ~6k-token code prompts, 2000 gen tokens, temp 0.7): decode 35.2 -> 38.3 tok/s, promotions in decode -85% (2,553 -> 370 per 3 s), prefill 88.8 s -> 80.8 s total. With `--bench` at temp 1.0 it is neutral (34.0 -> 34.7 tok/s).

#### Session 5 — Breaking 60+ tok/s (`52.45 -> 70.1–72.0 tok/s` chat, `44.1 -> 57.5 tok/s` raw, `35.2 -> 46.6 tok/s` `--mtp 0`)
- **Vectorized GPU quant GEMV/GEMV4/MoE shaders (`shaders/common.glsl`, `shaders/gemv_*.comp`):**
  - Replaced byte-by-byte `uint8_t` weight loads (`rd_u16`/`rd_u32`) and scalar `X.x` loads with coalesced `uint16_t`/`uint32_t`/`vec4` weight loads, `vec4`/`vec2` activation loads, SWAR 5-bit unpacking (`Q5_K`), and branchless bitwise sign-OR (`IQ2_XS/S`, `IQ3_XXS/S`) across all hot formats (`Q6_K`, `Q5_K`, `Q4_K`, `Q8_0`, `F32`, `BF16`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`).
  - Added 4 KB cooperative LDS `X` tile caching for `gemv4_q6_k`, `gemv4_q5_k`, and `gemv4_q4_k` to eliminate RDNA 1 16 KB L0 cache thrashing at `B=4` (`output.weight` `head`: `3.73 -> 2.13 ms`, `dn_qkv_gate`: `122.9 -> 102.2 us/layer`). Measured and kept LDS off for `Q8_0` and `MOE_GU`/`MOE_DN` where barrier overhead outweighed L0 savings.
- **MTP submit fusion + GPU argmax (`shaders/logits_argmax.comp`, `src/model/qwen4_mtp.odin`, `src/model/qwen4.odin`):**
  - Eliminated 5 redundant `vkQueueSubmit` round-trips per MTP step (pass `mtp_pending_h_buf` directly on `d==0`, fuse `idx_raw_ring` save and `mtp_res_hc -> mtp_draft_h` copy into `qwen4_mtp_forward_block`, fuse trunk rollback + `mtp_pending_h` + ring restore into `qwen4_mtp_finish_verify`).
  - Added `shaders/logits_argmax.comp` writing `2 KB/token` directly into `ctx.readback_buf` (eliminating `7 MB/step` of PCIe logits readbacks and CPU scans under `--greedy`).
- **Zen 3 AVX2 CPU MoE misses + lock-free thread pool (`src/cpu/avx2_kernels.c`, `src/cpu/thread_pool.odin`):**
  - Replaced 6-op `apply_8_signs()` with an 8 KB L1D-resident 256-entry `SIGN_MASKS_F32` LUT (1 `vxorps`), direct memory `vpmovzxbd` loads, factored sub-block scales, dual FMA accumulators, and fused in-register `batch_m = 2..4` IQ2/IQ3 kernels (eliminating `float w_row[4096]` stack round-trips).
  - Upgraded `thread_pool.odin` to a lock-free Dekker spin-wait fast path (~1–2 ms spin before parking), eliminating ~120 mutex/futex wakeups per verify step (`cpu` miss time `16.4 -> 8.8–11.0 ms`).
- **Split-DMA MoE overlap (`src/vk/context.odin`, `src/vk/pipeline.odin`, `src/model/moe_cache.odin`):**
  - Added `compute_cmd2`/`compute_fence2` and split small-B MoE into `cmd` (shared expert + already-resident hits submitted immediately with zero DMA wait) overlapped concurrently with `promo_copy_parallel` + async Transfer Queue DMA + `cmd2` (promoted experts) + CPU misses (`CHUD_MOE_SPLIT_DMA=0` disables). Also clears completed `slot.ready_timeline` to skip redundant semaphore waits.
- **Batched Split-K QSA (`B <= 5`), barrier-reduced `deltanet_step`, and parallel PLE gather (`shaders/qsa_attn_{split,reduce}.comp`, `shaders/deltanet_step.comp`, `src/model/qwen4.odin`):**
  - Extended FlashDecoding Split-K QSA attention from `B==1` to `B<=5` (`attn`: `4.68 -> 3.45–3.52 ms`; 2,331-tok sparse ctx decode `48.60 tok/s`, prefill `193.07 tok/s`).
  - Halved `deltanet_step.comp` workgroup barriers from 10 -> 5 per token (`29.6 us/layer`).
  - Parallelized `gather_ple_rebar_batch` across the 8-thread pool so cold shard-2 NVMe PLE faults issue at QD=8.
- **Benchmarks (`UD-IQ2_XS`, 131k ctx, 3072 MiB cache, 256 tok):**
  - Chat quicksort `--mtp 3 --greedy`: **`70.1–72.0 tok/s`** (`verify=35.2 ms`, `draft=6.2 ms`) vs `52.45 tok/s` baseline (+34%).
  - Chat quicksort `--mtp 3` (sampled `temp=0.7`): **`67.6 tok/s`**.
  - Chat quicksort `--mtp 0 --greedy`: **`46.6 tok/s`** vs `35.2 tok/s` baseline (+32%).
  - Raw prose `--mtp 3 --greedy`: **`57.5 tok/s`** (`verify=31.6 ms`, `draft=6.0 ms`) vs `44.1 tok/s` baseline (+30%).
  - 2,331-tok sparse context `--mtp 3 --greedy`: prefill **`193.1 tok/s`**, decode **`48.6 tok/s`**.

### 1. What Is Already Implemented & Verified Working (Uncommitted)

**Modified / New Files:**
- **New:**
  - `shaders/mtp_eh_fuse.comp` — RMSNorm `enorm` (2048), single RMSNorm `hnorm` over all 8192 floats of trunk `res_hc`, concat `[e_norm ; h_norm[s]]` -> `[B*4, 4096]`
  - `src/model/qwen4_mtp.odin` — `qwen4_mtp_load_head`, `qwen4_mtp_destroy`, `qwen4_mtp_forward_block`, `qwen4_mtp_sync_trunk_batch`, `qwen4_restore_verify_ckpt`, `qwen4_mtp_step`
- **Modified:**
  - `shaders/{deltanet_conv1d,deltanet_step,ple_conv_add,qsa_pool_update}.comp` — GPU verify checkpoint writes via `save_ckpts` + `CKPT` binding
  - `src/model/qwen35.odin` — updated dummy checkpoint bindings for `deltanet_*`
  - `src/model/sampler.odin` — lossless speculative rejection sampling (`Sampler_Dist`, `build_sampler_dist`, `sample_from_dist`, `verify_draft_probabilistic`)
  - `src/model/qwen4.odin` — `blk.40` loader, `ckpt_pool` (252.5 MiB for `MTP_MAX_DRAFT=4`), dedicated 128 MiB `mtp_moe_cache` (`~75` `Q4_K` slots, restoring all **3,001** trunk slots in `m.moe_cache`), `qwen4_forward_batch_ext`, MTP snapshot save/restore (`mtp_pending_h`, `mtp_idx_ring`)
  - `src/cpu/avx2_kernels.c`, `src/quant/backend.odin`, `src/model/moe_cache.odin` — `chud_avx2_gemm_packed_rows` + 8-core row-parallel CPU miss workers when `len(miss_groups) < 16`
  - `src/main.odin` — `--mtp <N>` (default `3`, `0` to disable) + per-phase `[mtp]` timing printout
  - `src/server/http_server.odin` — wired MTP decode path into `--serve`

**Verified Passing on Current Binary (`./chud`):**
- `./chud --test-vk` — **PASS**
- `./chud --test-quant --threads 8` — **PASS** (all 14 formats + `IQ4_NL` PLE)
- `./chud --test-moe-cache --moe-cache-mib 256 --threads 8` — **PASS** (`637.7 us/lyr`)
- `Qwen4-35B-A3B-UD-IQ2_XS` @ 131k ctx, 3072 MiB cache, `--mtp 3`:
  - Loads in **370 ms**, **3,001 trunk slots** restored (`TOTAL=6193.6 MiB` + 128 MiB `mtp_moe_cache`, ~1.8 GiB headroom on 8 GB VRAM).
  - Trunk MoE GPU hit rate restored to **85.2%** (`avg_gpu=6.9ms/tok`, `avg_cpu=5.2ms/tok`, CPU misses fully hidden behind GPU).
  - Verified **67–81.5% acceptance rate (`3.00–3.44 tok/step`)** on chat/code prompts in v1 runs.

### 2. Current Profiling Findings (Why Decode Is Still `24.4 tok/s` Instead of `55+ tok/s`)

Latest benchmark (`UD-IQ2_XS`, 131k ctx, 147-tok raw completion prompt + 256 tok decode, `--mtp 3 --greedy --bench`):
```text
[perf] prefill: 147 tok in 1390.7 ms (105.70 tok/s) | decode: 256 tok in 10452.9 ms (24.40 tok/s)
[mtp]  steps=112 | drafted=333 | accepted=142 (42.6%) | avg_tok/step=2.27 | draft=9.3ms verify=82.4ms rb=0.4ms catchup=1.0ms /step
[moe]  routed=189760 | gpu_hits=161650 (85.2%) | cpu_misses=28110 | promotions=5634 | evictions=2633 | avg_gpu=6.9ms/tok avg_cpu=5.2ms/tok
```

**The Bottleneck Is Overwhelmingly `verify = 82.4 ms/step` for `B = 4` tokens** (`rb = 0.4 ms` and `catchup = 1.0 ms` are already negligible):
- Compare against `B = 1` decode (`~29.5 ms/tok` = `33.9 tok/s`):
  - `B = 1` MoE GPU = `~9.1 ms`, non-MoE trunk = `~20.4 ms`.
  - `B = 4` MoE GPU = `6.9 ms/tok * 4 = 27.6 ms/step`, **non-MoE trunk = `82.4 - 27.6 = 54.8 ms/step` (`2.69x` of `B = 1`!)**.
- Target: cut `verify` from **`82.4 ms` -> `~38–45 ms`** and `draft` from **`9.3 ms` -> `~5–6 ms`**. At `45–50 ms/step`:
  - `2.27 tok/step` (raw prompt) -> **`~46–50 tok/s`**
  - `3.00–3.20 tok/step` (`--chat` / code prompts) -> **`~60–70 tok/s`**!

### 3. Root Causes Identified & Concrete Optimization Plan (Start Here!)

1. **`use_gemm` threshold in `src/quant/backend.odin:151` (`batch_size > 1`):**
   - Currently `use_gemm := (batch_size > 1) && (len(vt.gemm_shader) > 0)` forces our `8x16` LDS-tiled `gemm_*` kernels for `B = 2, 3, 4`!
   - Those `gemm_*` shaders allocate **16 FP32 accumulators/thread**, load a full **16 KB LDS tile** with `barrier()` per K-block, launch **2x fewer workgroups** (`rows/8` vs `rows/4`), and execute 16-wide FMA loops when only 2–4 tokens exist (75–87.5% wasted work + massive VGPR/occupancy drop).
   - This hits EVERY dense projection (`hc_*`, `attn_qkv_gate`, `dn_ssm_out`, `attn_q/k/v/output`, `output.weight` `248,320x2048` `Q6_K`) AND every `moe_forward_prefill` hit group with `hg.cnt == 2..4`!
   - **Action:**
     1. First instrument `qwen4_forward_batch_ext` at `B = 4` (dense/HC/DeltaNet, QSA, MoE, `save_verify_ckpts`, `output.weight` `Q6_K`, readback) to see exact ms per component.
     2. Test raising `use_gemm` threshold (e.g. `batch_size >= 8`) vs adding a dedicated small-batch **`4x4` register-only Wave32 micro-GEMM** (`gemv4_*` or specialized `B <= 4` path: zero 16 KB LDS, 1 weight load reused across `B <= 4` tokens in VGPRs, `rows/4` workgroups for full 40-CU occupancy!).
2. **`output.weight` (`248,320 x 2048` `Q6_K`) at `B = 4`:**
   - With `--mtp 3`, `compute_all_logits = true` evaluates `output.weight` (`~160 MiB`) for `B = 4` tokens. Plain `gemv_q6_k` (`gz = 4`) reads `output.weight` **4 times (`640 MiB`)**, whereas a `B <= 4` weight-reusing kernel reads `160 MiB` **ONCE** (saving `~3–6 ms` on `output.weight` alone, and similarly across all 40 layers of dense `Q8_0`/`Q4_K`/`Q5_K`/`IQ2_XS` weights).
3. **`save_verify_ckpts` overhead inside `shaders/deltanet_step.comp`:**
   - Verify whether saving `3 * 60 MiB = 180 MiB` of DeltaNet recurrent state checkpoints during `B = 4` verify adds noticeable latency, and check store coalescing in `deltanet_step.comp`.
4. **`moe_forward_prefill` at `B = 4` (`src/model/moe_cache.odin:688-1108`) & Split-K QSA at `B <= 5` (`src/model/qwen4.odin:1103`):**
   - Use the `B <= 4` weight-reusing kernel for `hg.cnt = 2..4` hit groups (avoiding both 16-wide LDS `gemm_*` waste and repeated weight reads) and trim redundant dispatches/barriers at small `B`.
   - Extend Split-K FlashDecoding (`qsa_attn_split` / `qsa_attn_reduce`) from `batch_b == 1` to `batch_b <= 5` (adding batch dimension to `qsa_split_buf` / `qsa_reduce`) so **2k–131k sparse context** stays fast under MTP.
5. **Fuse extra `vkQueueSubmit` round-trips in `src/model/qwen4_mtp.odin` (`draft = 9.3 ms/step`):**
   - Fuse `mtp_res_hc_buf -> mtp_draft_h_buf` and `idx_raw_ring -> mtp_ring_save_buf` copies into `qwen4_mtp_forward_block`'s final command buffer (eliminating 4+ extra submits/step).
   - Fuse `mtp_pending_h_buf` copy + `mtp_ring_save_buf` restore into `qwen4_restore_verify_ckpt` (1 submit instead of 2).
6. **Tune default `--mtp K` (`K = 2, 3, 4`):**
   - Benchmark `--mtp 0`, `2`, `3`, `4` on both raw completion and `--chat` / coding prompts (where acceptance is 67–81%) to choose the fastest default on `darksun`.

### 4. Remaining Verification Before Commit & Closing Issue #1
1. **Parity & Regression Tests:**
   - `--test-vk`, `--test-quant --threads 8`, `--test-moe-cache --moe-cache-mib 256 --threads 8`.
   - `Qwen3.5-4B` greedy 32/32 exact match vs `llama.cpp` (verifies `qwen35.odin` `deltanet_*` binding changes).
   - `Qwen4-35B-A3B-UD-IQ2_XS` & `UD-IQ3_XXS`: greedy parity (`--mtp 0` vs `--mtp 3`, plus `--kv-f16`).
2. **Benchmarks (Warm):**
   - 158+512-tok (`UD-IQ2_XS` & `UD-IQ3_XXS`, `--mtp 0` vs `--mtp 3`, `--chat` and raw) vs `llama-completion` b12977.
   - 2,400-tok sparse context (`--mtp 3`) verifying Split-K QSA stays fast under MTP.
3. **Live `--serve` + `pi` Agent Verification:**
   - Test `--serve --mtp 3` streaming SSE + tool calls + 3-level prefix cache (`live_tokens`, `prev_prompt_snap`, `sys_snap`) across multi-turn requests.
4. **Cleanup & Docs:**
   - Remove `/tmp/mtp0.txt` and `/tmp/mtp3.txt`, update walkthrough, and commit/push + close Gitea issue #1 when requested.

---

## Next Up: Long-Context Agentic Loop & `--serve` Prefix-Cache Fixes

Diagnosed from a real `pi` agent session running `run-qwen4-256k.sh` (`UD-IQ2_XS`, 256k ctx):
- The engine ran cleanly at ~70 tok/s up through 110k tokens (no 256k QSA/KV/VRAM bug), accurately fixing a JS syntax bug at 79.7k tokens before falling into a 236-turn alternating tool-call loop (80k → 110k tokens) where `<think>` explicitly planned to call `bash`, yet `<tool_call>\n<function=` repeatedly sampled `edit`.
- Aborting mid-loop and sending a follow-up user message (`"stop trying the edit"`) then stalled for 45 s with 0 tokens because `prev_prompt_snap` missed and forced a full 110k-token cold re-prefill from `sys_snap`.

### Completed Fixes (2026-12-09)
1. **Forward CLI Sampling Flags into `--serve` & Raise Default Temperature (`src/main.odin`, `src/server/http_server.odin`, `src/server/qwen_chat.odin`, `run-qwen4-*.sh`):**
   - Added `Sampling_Defaults` to `Server_Config`, forwarding CLI `--temp`, `--top-p`, `--top-k`, `--greedy`, and penalty flags into `parse_chat_request` whenever the client JSON omits them.
   - Updated `run-qwen4-128k.sh` / `run-qwen4-256k.sh` default temperature from `0.7` → `1.0`.
2. **Add `presence_penalty`, `frequency_penalty`, and `repeat_penalty` (`shaders/logits_penalty.comp`, `src/model/sampler.odin`, `src/model/qwen4.odin`, `src/model/qwen4_mtp.odin`, `src/server/qwen_chat.odin`, `src/main.odin`):**
   - Parsed `presence_penalty`, `frequency_penalty`, `repeat_penalty`/`repetition_penalty`, and `repeat_last_n` (default `256`) from both OpenAI JSON requests and CLI flags.
   - Added sparse in-place GPU shader `shaders/logits_penalty.comp` (runs right before `logits_argmax.comp` / `logits_topk.comp` with zero overhead when disabled) and non-mutating CPU fallback in `sampler.odin`, applying identical per-position sliding windows across MTP draft (`blk.40`) and batched verify (`B = K+1`).
3. **Fix L2 `prev_prompt_snap` Boundary for Post-Abort User Steering (`src/server/http_server.odin`, `src/server/qwen_chat.odin`, `src/model/qwen4.odin`):**
   - `encode_qwen_chat_prompt` now returns `pre_gen_prefix_len` (right before `<|im_start|>assistant\n<think>`), and `handle_chat_completions` prefills up to `pre_gen_prefix_len` (`compute_last_logits = false`), saves `prev_prompt_snap`, then prefills the trailing generation prompt.
   - Verified with `--serve`: aborting a 445-token turn mid-stream and sending a follow-up user message hit L2 at `cached=441, new=15` instead of falling back to L3/cold.

### Phase 4 Completed: EXL3 Quant Backend Plug-in (2026-12-09)
- **GPU Wave32 EXL3 (`shaders/exl3_gemv.comp`, `shaders/exl3_splitk_reduce.comp`, `src/quant/backend.odin`):**
  - Single-dispatch fused `WHT128(X * suh)` + 16×16 trellis GEMV/GEMV4 (`K = 2, 3, 4, 6, 8` × `mcg`/`mul1`, `NB = 1, 4`) + fused output `WHT128 * (svh / 128)` with zero register spill (`64 VGPRs`, `0` scratch) and non-atomic `split_k = 8` for narrow-row wide-K projections (`hc_down` `[256, 8192]`).
- **Zen 3 AVX2 EXL3 (`src/cpu/avx2_exl3.c`):**
  - 65,536-entry exact FP16-rounded LUTs (`3inst`, `mcg`, `mul1`), AVX2 `fwht128_avx2`, and specialized `bm = 1..4` direct-dot for `K = 2, 3` (zero `W[16][16]` staging). Verified bit-accurate (`max_abs_err <= 2.10e-05`) via `--test-exl3`.
- **Zero-Copy Safetensors Loader + Qwen4 EXL3 (`src/safetensors/loader.odin`, `src/model/qwen4_exl3.odin`, `src/model/moe_cache.odin`, `run-qwen4-exl3.sh`):**
  - Loads all 128,514 tensors of `Qwen4-35B-A3B-EXL3-16GB` (`2.67 bpw mcg`) in ~460 ms paired with `--ple-gguf` for the 11 GiB `IQ4_NL` PLE table, with split `hc_attn_inj`/`hc_ffn_inj`, split `dn_in_z`, grouped DeltaNet head order (`dn_repeat_mode = 1`), tiered EXL3 MoE VRAM cache (`3,532` slots at `3584 MiB`), and full `mtp.layers.0` (`--mtp 3`) support.
  - Verified on `darksun` (145 W cap, 131k ctx, `6,621 MiB` total VRAM): coherent generation, `70.0%` MTP acceptance (`avg_tok/step = 3.10`), `92.1%` GPU hit rate, **65.15 tok/s** decode (512 tok incl. cold fill, `80`-VGPR `exl3_gemv4` at 12 waves/SIMD + `split_k=16` on `hc_down`, `verify=39.1 ms`, `moe cpu=7.9 ms`), and **204.6 tok/s** cold prefill (700 tok). Also verified at 256k ctx (`run-qwen4-exl3-256k.sh`, `2816 MiB` cache = `2,775` slots, `6,733 MiB` total VRAM).

### Remaining Optional / Future Items
- **BDA-fused EXL3 MoE shader (`moe_gu`/`moe_dn` for EXL3):** eliminate the `~2.7 ms/step` CPU Vulkan command-recording overhead (~1,400 individual `vkCmdDispatch` calls/step) and `down` barriers on EXL3 (~+3–4 tok/s).
- Expose `--preserve-thinking` / server default control (currently hardcoded `true` in `qwen_chat.odin`).
- Keep `UD-IQ3_XXS` (`run-qwen4-iq3.sh`) and `EXL3-16GB` (`run-qwen4-exl3.sh` / `run-qwen4-exl3-256k.sh`) as higher-precision alternatives to `UD-IQ2_XS` for long agentic coding sessions.

---

### Phase 5: `UD-IQ3_XXS` Targeted Performance Pass (2026-12-09)
Follow-up to commit `9e1873c` (tiered VRAM cache, single-scale `Q8_K`, 2-row `_r2` AVX2 for `IQ3_XXS`/`IQ3_S`/`IQ4_XS`, AVX2 SwiGLU). Targets the remaining `UD-IQ3_XXS`-specific bottlenecks where ~30% fewer VRAM cache slots and mixed `IQ3_XXS`/`IQ3_S`/`IQ4_XS`/`Q4_K` experts put heavier pressure on CPU misses and GPU IQ3 kernels:

1. **CPU AVX2 `Q8_K` Miss Kernels (`src/cpu/avx2_kernels.c`) — DONE (compiled cleanly, `-Wall -Wextra`):**
   - [x] Added `dot_q4_k_q8k_r2_m1` / `dot_q4_k_q8k_r2_m2` (2-row simultaneous `Q4_K`, covering the 25 `Q4_K` MoE tensors in `UD-IQ3_XXS`).
   - [x] Extended 2-row `_r2` path across all 4 `UD-IQ3_XXS` formats (`IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`) for both `chud_avx2_gemv_q8k_rows` (`--mtp 0` / `B=1` decode misses) and `batch_m == 1, 2` in `chud_avx2_gemm_q8k_indexed_rows` (MTP verify miss groups).
   - [x] Vectorized `IQ3XXS_GRID` (1 KB) and `IQ3S_GRID` (2 KB) LUT loads with `gather_iq3xxs_grid8` / `gather_iq3s_grid8` (`_mm256_i32gather_epi32`) in `dot_iq3_xxs_q8k*` and `dot_iq3_s_q8k*`.
2. **GPU IQ3 Wave32 Shaders (`shaders/gemv_iq3_{xxs,s}.comp`, `shaders/gemm_iq3_{xxs,s}.comp`) — DONE (all 129 SPIR-V variants compiled cleanly):**
   - [x] Deduplicated shared per-block metadata loads (`d`, `aux32`, `sc_nib`, `qhb`, `signs`) into a single coalesced wave-wide `uint16_t` fetch + `subgroupShuffle` (`GL_KHR_shader_subgroup_shuffle`) in `gemv_iq3_xxs.comp`, `gemv_iq3_s.comp`, `gemm_iq3_xxs.comp`, and `gemm_iq3_s.comp` (dropping `IQ3_S` from 5 global loads/block to 2).
   - [x] Switched `gemm_iq3_xxs.comp` and `gemm_iq3_s.comp` inner 32-token dot loops to packed `f16vec2` FMA (`fma(w_lo.xy, x0.xy, ...)`), scaling by `db` and accumulating in FP32.
3. **Verification & Benchmark Results (`darksun`, 2026-12-09):**
   - [x] `./chud --test-quant --threads 8` — **PASS** (all 14 quant formats + `Q8_K` indexed `Q4_K`/`IQ4_XS`/`IQ3_XXS`/`IQ3_S`/`IQ2_XS`/`IQ2_S` + `IQ4_NL` PLE verified; `IQ3_XXS` `gemv=7.63e-06`, `gemm_rel=3.74e-04`, `cpu=7.63e-06`, `Q8_K=3.88e-03`; `IQ3_S` `gemv=7.63e-06`, `gemm_rel=3.79e-04`, `cpu=1.14e-05`, `Q8_K=3.92e-03`).
   - [x] `./chud --test-moe-cache --moe-cache-mib 256 --threads 8` — **PASS** (`wall=563.4 us/lyr` vs `637.7 us/lyr` baseline, `-11.7%`).
   - [x] `UD-IQ3_XXS` (`262k ctx`, `2560 MiB` = 1,939 tiered slots, `--chat --mtp 3 --greedy --bench --max-tokens 256`, warm):
     - `CHUD_SMALLB_PROMO=0`: `40.49 tok/s` (`verify=56.5 ms`, `moe cpu=22.31 ms`)
     - `CHUD_SMALLB_PROMO=2`: `41.77 tok/s` (`verify=47.4 ms`, `moe cpu=17.02 ms`)
     - `CHUD_SMALLB_PROMO=3`: `46.75 tok/s` (`verify=45.5 ms`, `moe cpu=16.19 ms`)
     - `CHUD_SMALLB_PROMO=4`: `44.76 tok/s` (`verify=42.0 ms`, `moe cpu=15.90 ms`)
     - `CHUD_SMALLB_PROMO=6`: `49.63 tok/s` (`verify=42.7 ms`, `moe cpu=16.98 ms`)
   - [x] `UD-IQ3_XXS` (`131k ctx`, `3072 MiB` = 2,326 tiered slots, `--max-tokens 512`, warm):
     - `CHUD_SMALLB_PROMO=2`: **`55.59 tok/s`** (`verify=39.23 ms`, `moe=18.54 ms`, `cpu=15.32 ms`, `wait=0.03 ms`, `72.4%` GPU hits)
     - `CHUD_SMALLB_PROMO=4`: **`57.28 tok/s`** (`verify=39.02 ms`, `moe=18.40 ms`, `cpu=15.24 ms`, `wait=0.03 ms`, `72.6%` GPU hits)
   - [ ] Remaining observation: `moe cpu = 15.24 ms/verify` vs `gpu wait = 0.03 ms` — CPU misses remain 39% of `UD-IQ3_XXS` verify time (TinyLFU `admit_rej ~43k` keeps steady-state `promo ~0.6/layer` even at `PROMO=4`).
4. **Phase 5b: Shrinking the `15.2 ms` CPU Miss Wall (Verified & Measured, 2026-12-09):**
   - [x] **4-row (`_r4`) AVX2 + Fused `gate + up + SwiGLU` (`src/cpu/avx2_kernels.c`, `src/quant/backend.odin`, `src/model/moe_cache.odin`):** added `dot_{iq3_xxs,iq3_s,iq4_xs,q4_k}_q8k_r4` (4 rows sharing 1 `x_q8` load for `down` & `B=1` decode) and `chud_avx2_gemm_q8k_gu_swiglu_indexed_rows` (computes 2 gate + 2 up rows for `m==1` or 1 gate + 1 up for `m==2` in a single `x_q8` pass + immediate L1D-hot AVX2 SwiGLU).
   - [x] **Inline `act_q8` quantization (`prefill_cpu_miss_gu_q8_blk_worker` in `src/model/moe_cache.odin`):** when `len(miss_groups)*(d_ff/256) >= 8`, quantizes each 256-row `Q8_K` block inline right after fused `gate+up+SwiGLU`, eliminating 40 mid-layer `quant_x_worker` thread-pool barriers/verify.
   - [x] **Cost-weighted tiered cache budgeting (`CHUD_TIER_BIAS` in `src/model/moe_cache.odin`, default `0.5`):** weights per-layer tier slot counts by `(max_slot_bytes / slot_bytes)^bias` (`2,326 -> 2,344` slots at `3072 MiB`).
   - [x] **Ping-pong small-B ephemeral VRAM streaming (`CHUD_SMALLB_EPHEM`, kept opt-in default `0`):** measured `EPHEM=0..4` (`verify = 42.4 / 42.2 / 43.1 / 45.8 / 49.9 ms`): staging memcpy (`+4.7 to +8.1 ms/verify`) + PCIe DMA stall on next layer's `rec`/`attn` (`+1.6 to +5.9 ms`) cost more than Zen 3 AVX2 evaluation because both are DDR4-bandwidth bound. Kept behind `CHUD_SMALLB_EPHEM=N` (default `0`).
   - [x] **Verification & Benchmark Results (`UD-IQ3_XXS`, 131k ctx, `3072 MiB`, `--max-tokens 512`, `EPHEM=0`):**
     - `--test-quant`: **PASS** (all 14 formats + `Q8_K` + PLE); `--test-moe-cache`: **PASS** (`wall = 539.5 us/lyr` vs `637.7 us/lyr` pre-Phase-5, **`-15.4%`**).
     - `CHUD_TIER_BIAS=0.5` (default): **`verify = 38.22 ms/step`** (down from `39.23 ms`, `moe = 18.11 ms`, `cpu = 15.00 ms`, `73.5%` GPU hits, `54.59 tok/s` @ `2.48 tok/step`).
     - `CHUD_TIER_BIAS=0.0`: `verify = 39.37 ms/step` (`moe = 18.32 ms`, `cpu = 15.20 ms`, `73.3%` GPU hits).
     - `CHUD_TIER_BIAS=-0.5`: `verify = 39.03 ms/step` (`moe = 16.43 ms`, `cpu = 13.54 ms`, `76.7%` GPU hits).
5. **Phase 5c: Lossless MTP Draft Vocab Shortlist (`src/model/qwen4_mtp.odin`, `src/model/qwen4.odin`) — DONE & VERIFIED (2026-12-09):**
   - [x] Truncates `blk.40` draft `output.weight` GEMV + argmax/top-K to `CHUD_MTP_DRAFT_VOCAB` (default **`65536`**, rounded to multiple of 128; `0` = full 248,320 vocab) with **zero extra VRAM** and **100% lossless** full-vocab verification. Cuts `K=3` draft `output.weight` GDDR6 traffic by **75%** (`1.25 GiB -> 313 MiB/step`).
   - [x] Benchmark (`UD-IQ3_XXS`, 131k ctx, `3072 MiB`, `--chat --mtp 3 --greedy --bench --max-tokens 512`):
     - `CHUD_MTP_DRAFT_VOCAB=0` (248,320): `draft = 6.7 ms/step`, `50.3%` accept (`2.50 tok/step`), `53.31 tok/s`
     - `CHUD_MTP_DRAFT_VOCAB=32768`: `draft = 3.2 ms/step`, `50.9%` accept (`2.52 tok/step`), `57.34 tok/s` (**+7.6%**)
     - `CHUD_MTP_DRAFT_VOCAB=65536` (**default**): `draft = 3.7 ms/step`, `50.2%` accept (`2.50 tok/step`), **`57.85 tok/s`** (**+8.5%**)
     - `CHUD_MTP_DRAFT_VOCAB=98304`: `draft = 4.3 ms/step`, `52.0%` accept (`2.56 tok/step`), **`58.46 tok/s`** (**+9.7%**)
6. **Phase 5d: FP16 DeltaNet Verify Checkpoints (`shaders/deltanet_step.comp`, `shaders/f16_to_f32.comp`, `src/model/qwen4*.odin`, `run-qwen4-iq3.sh`) — DONE & VERIFIED (2026-12-09):**
   - [x] Stored `dn_rec_ckpt` (30 DeltaNet layers × `MTP_MAX_DRAFT=4` × `32×128×128`) in FP16 (`float16_t`), halving verify checkpoint VRAM writes (`180 -> 90 MiB/step`) and shrinking `ckpt_pool` from **`252.5 MiB -> 132.5 MiB`** (**`-120.0 MiB` VRAM freed** across both GGUF and EXL3 loaders).
   - [x] Added vectorized `f16vec4 -> vec4` restore shader `shaders/f16_to_f32.comp` in `qwen4_mtp_finish_verify` (`rb = 0.4 ms/step`).
   - [x] Verified parity (`--parity-check --mtp 3 --max-tokens 128` on `UD-IQ3_XXS`: `B=1 vs B=4` `argmax_agree=124/128`, `mean_pos_max=1.0028` vs `B=1` noise floor `123/128`, `mean_pos_max=1.0067`).
   - [x] Reclaimed `+128 MiB` into MoE cache (`run-qwen4-iq3.sh`: `2560 -> 2688 MiB` @ 256k = `1,939 -> 2,051` slots at `6,824.6 MiB` total VRAM; `3072 -> 3200 MiB` @ 131k = `2,344 -> 2,442` slots at `6,456.8 MiB` total VRAM).
7. **Phase 5e: SiLU-Gated `up` Row Skipping on CPU Misses (`src/cpu/avx2_kernels.c`, `src/quant/backend.odin`, `src/model/moe_cache.odin`) — DONE & VERIFIED (2026-12-09):**
   - [x] Computes `gate` first in `chud_avx2_gemm_q8k_gu_swiglu_indexed_rows` and skips reading `up[r]` from DDR4 whenever all tokens in the miss group have `gate[r] <= CHUD_SILU_SKIP` (default **`-3.0`**, where `silu(-3.0) = -0.142`; `-100` disables), then runs packed 4-row/2-row AVX2 `Q8_K` ONLY on active `up` rows.
   - [x] Sweep (`UD-IQ3_XXS`, `131k ctx`, `3200 MiB` = 2,442 slots, `--chat --mtp 3 --greedy --bench --max-tokens 512`):
     - `CHUD_SILU_SKIP=-100` (off): `verify = 40.10 ms`, `moe cpu = 15.84 ms`, `59.91 tok/s`, parity `mean_pos_max=0.9749` (`124/128`)
     - `CHUD_SILU_SKIP=-3.0` (**default**): `verify = 38.72 ms`, `moe cpu = 14.58 ms` (**`-1.26 ms`**), parity `mean_pos_max=0.8872` (below `B=1` noise floor `0.9728`, `121/128`)
     - `CHUD_SILU_SKIP=-2.0`: `verify = 38.46 ms`, `moe cpu = 14.84 ms`, **`60.99 tok/s`**, parity `mean_pos_max=1.1263` (`120/128`)

---

### Phase 6: Hybrid EXL3 GPU + Paired-GGUF IQ CPU Miss Fallback (2026-12-09)

#### Architecture & Handoff Explainer
When running an EXL3 safetensors model (`--model <exl3_dir> --ple-gguf <shard1.gguf>`), `chud` already mmaps the entire paired GGUF (shard 1 contains all IQ-quantized routed experts `blk.{0..40}.ffn_{gate,up,down}_exps.weight`; shard 2 contains the 11 GiB `IQ4_NL` PLE table).

Previously, every `Qwen4_Layer` stored only a single `ram_experts: []Expert_RAM_Desc` pointing at the EXL3 safetensors trellis weights, and `moe_cache.odin` used that same slice for **both** GPU VRAM promotions/ephemeral streaming **and** CPU miss evaluation (`avx2_exl3_*`). Because EXL3 CPU miss evaluation requires per-tile trellis LUT decoding and FWHT rotations, it is slower on CPU than `chud`'s hand-tuned Zen 3 AVX2 integer `Q8_K` + fused `gate+up+SwiGLU` + `silu_skip` kernels for GGUF IQ quants (`IQ2_XS`, `IQ3_XXS`, etc.).

**Design (zero extra VRAM, zero extra copies):**
- **Keep `ram_experts` (EXL3) for all GPU paths:** VRAM LRU cache hits, `promote_expert_async`, `promo_copy_parallel`, and ephemeral GPU streaming stay 100% EXL3.
- **Add `cpu_ram_experts` (paired GGUF IQ) for CPU misses:** `qwen4_load_exl3` slices `blk.{0..39}.ffn_{gate,up,down}_exps.weight` (and `blk.40` for MTP) directly from the already-mmapped `ple_g` into `lyr.cpu_ram_experts`. If a layer's GGUF expert tensors are absent, it logs a warning and gracefully falls back to EXL3 on CPU for that layer.
- **Routing in `moe_cache.odin`:** `moe_forward_layer_ext` (`B=1` decode) and `moe_forward_prefill` (`B<8` MTP verify and `B>=8` prefill) take an optional `cpu_ram_experts: []Expert_RAM_Desc = nil` parameter. Only the CPU miss execution path (`CPU_Miss_Job`, `Prefill_CPU_Job`, `use_q8`, `is_exl3_layer`) reads `cpu_ram_experts`; GPU promotions still read `ram_experts`.
- **Controls (opt-in, default off):**
  - CLI: `--cpu-gguf-fallback` (enables `decode` mode: `B=1` + MTP verify `B<8` on GGUF IQ, prefill stays EXL3 unless `all` is requested)
  - Env: `CHUD_EXL3_CPU_GGUF=0|decode|all|1` (`1` = `decode`, `all` = decode + prefill; env overrides CLI/profile)
  - Profile JSON: `"cpu_gguf_fallback": true`
- **Trade-offs to watch during verification:**
  1. **RAM page cache:** CPU misses fault in GGUF shard 1 pages alongside EXL3 pages faulted in for GPU promotions.
  2. **EXL3 vs. IQ weight delta:** A cached expert runs EXL3 while a missed expert runs the paired GGUF quant. Check `--mtp 3` acceptance rate, output coherence, and decode/prefill tok/s to verify the net speedup.

#### Implementation & Verification Checklist
- [x] **1. Model & Layer Plumbing (`src/model/qwen4.odin`, `src/model/qwen4_mtp.odin`):**
  - Add `cpu_ram_experts: []Expert_RAM_Desc` to `Qwen4_Layer` and `cpu_gguf_fallback_prefill: bool` to `Qwen4_Model`.
  - Free `cpu_ram_experts` in `qwen4_destroy` and `qwen4_mtp_destroy`.
  - Pass `lyr.cpu_ram_experts` into `moe_forward_layer_ext` (`B=1`) and `moe_forward_prefill` (when `batch_b < 8 || m.cpu_gguf_fallback_prefill`).
- [x] **2. MoE Cache Split Path (`src/model/moe_cache.odin`):**
  - Add `cpu_ram_experts: []Expert_RAM_Desc = nil` to `moe_forward_layer_ext` and `moe_forward_prefill`.
  - Route CPU miss workers (`CPU_Miss_Job`, `Prefill_CPU_Job`, `use_q8`, `is_exl3_layer`) to `cpu_exps`, keeping GPU promotions and ephemeral streaming strictly on `ram_experts`.
- [x] **3. EXL3 Loader Population (`src/model/qwen4_exl3.odin`):**
  - Add `CPU_GGUF_Fallback_Mode` (`OFF`, `DECODE`, `ALL`) and zero-copy `gguf_build_ram_experts` helper.
  - Populate `lyr.cpu_ram_experts` for layers `0..<40` and `mtp_layer` (`blk.40`) from `ple_g` when enabled; log active mode and quant formats.
- [x] **4. CLI, Env Var & Profile Wiring (`src/main.odin`, `src/profile.odin`):**
  - Add `--cpu-gguf-fallback` CLI flag, `CHUD_EXL3_CPU_GGUF` env override (`0` / `decode` / `1` / `all`), and `"cpu_gguf_fallback"` profile key.
- [x] **5. Build & Regression Checks:**
  - `./build.sh` compiles cleanly.
  - `./chud --test-moe-cache --moe-cache-mib 256 --threads 8` passes (`wall=567.7 us/lyr`).
- [x] **6. GPU Benchmarks & Quality / MTP Acceptance Check (`Qwen4-35B-A3B-EXL3-16GB` + `UD-IQ2_XS`, 131k ctx, `3712 MiB` = 3,686 slots, warm page cache):**
  - `--chat --mtp 3 --greedy --bench --max-tokens 512`:
    - `CHUD_EXL3_CPU_GGUF=0` (baseline EXL3 CPU): `42.77 tok/s` (`verify = 41.47 ms`, `moe cpu = 12.97 ms`, `draft = 5.0 ms`, `33.7%` MTP accept @ `2.01 tok/step`; prefill `25 tok` in `365.8 ms`, `moe cpu = 177.15 ms`).
    - `--cpu-gguf-fallback` (`decode`, `B < 8`): **`56.37 tok/s`** (**+31.8%**; `verify = 35.35 ms`, `moe cpu = 6.82 ms`, `draft = 3.9 ms`, `41.1%` MTP accept @ `2.23 tok/step`).
    - `CHUD_EXL3_CPU_GGUF=all` (decode + prefill): **`60.09 tok/s`** (**+40.5%**; `verify = 34.86 ms`, `moe cpu = 7.14 ms`, `draft = 3.9 ms`, `45.1%` MTP accept @ `2.35 tok/step`; prefill `25 tok` in `310.3 ms`, `moe cpu = 78.64 ms`, **2.25x faster** prefill CPU misses).
  - `--chat --mtp 0 --greedy --bench --max-tokens 256` (`B=1` decode):
    - `CHUD_EXL3_CPU_GGUF=0` (baseline): `18.29 tok/s` (`B=1 = 54.56 ms`, `moe = 26.57 ms`, `avg_cpu = 23.2 ms/tok`).
    - `--cpu-gguf-fallback`: **`41.19 tok/s`** (**2.25x faster**; `B=1 = 24.18 ms`, `moe = 6.04 ms`, `avg_cpu = 3.2 ms/tok` — **7.25x faster** CPU miss path).
  - Coherence check (`--cpu-gguf-fallback --mtp 3 --greedy --max-tokens 160`): clean, accurate technical output.
  - Note: first run after boot incurs one-time OS page-cache faults for GGUF shard 1 (`~94 ms` `moe cpu` cold -> `6.8 ms` warm).

---

### Phase 7: Prefill-Safe MoE Cache Isolation (Stop Prefill/Decode Cache Thrashing) (2026-12-09)

#### Architecture & Handoff Explainer
When alternating between **prefill** (`batch_b >= 24`, e.g., `B = 256` chunks for tool outputs/user turns) and **decode / MTP verify** (`B = 1` or `2 <= B < 8`), the live MoE GPU cache hit rate repeatedly crashed back to ~60% on state transitions.

**Root causes in `src/model/moe_cache.odin`:**
1. **`mc.freq` halving storm during prefill:** `moe_freq_bump` (`freq_window = num_slots * 16`, ~48k events) was called for every routed expert in `moe_forward_prefill`. A single 256-token prefill chunk touches ~200+ distinct experts/layer × 40 layers, adding ~32k events/chunk and halving the entire `mc.freq` map every ~384 prefill tokens. Decode's hot working set was halved down to `0–1`, while every prefill expert received a fresh `+4` right before admission.
2. **Aggressive persistent evictions before `ephem_buf`:** Once the cache was full (`free_rem == 0`), prefill (`batch_b >= 24`) set `max_promo = min(max(layer_quota / 3, 16), staging_cap)` (~25 slots/layer/chunk → up to ~1,000 evictions/chunk across 40 layers) *before* falling back to `mc.ephem_buf`. Yet `mc.ephem_buf` is already allocated at 48 MiB (matching a full staging slot `STAGING_BUF_BYTES / 2 = 48 MiB`) and runs on the exact same GPU + split-DMA path with zero persistent evictions.
3. **Cross-layer LRU thrashing & recency scrambling:** All layers in a quant tier share one `Cache_Tier` LRU list. Calling `lru_touch` on every prefill hit and evicting from `t_layer.lru_tail` caused layer `L` to evict slots belonging to layers `L+1..39` and pushed decode-hot experts toward `lru_tail`.
4. **Unguarded 1-hit evictions in MTP verify (`small_promo`):** Unlike `B=1` decode (`moe_forward_layer_ext`), `small_promo` (`2 <= B < 8`) did not check `mc.freq[key] >= promote_threshold` before evicting when full, allowing one-off cold misses to evict previously hot experts whenever `mc.freq` was low.

**Design (zero extra VRAM, reversible via env toggle):**
- **Env toggle `CHUD_PREFILL_EVICT` (default `0` / disabled):** `CHUD_PREFILL_EVICT=1` restores the legacy prefill eviction + `freq`/LRU update behavior for A/B benchmarking.
- **Cold startup (`free_rem > 0`):** Prefill still fills free slots (sorted by `cand.cnt`, balanced by `layer_quota`) so the cache warms up immediately on the first prompt.
- **Warm prefill (`batch_b >= 8`, `free_rem == 0`, `!mc.prefill_evict`):**
  - Skip `moe_freq_bump` and `lru_touch` for `batch_b >= 8` so decode's `mc.freq` histogram and LRU ordering survive prefill completely intact.
  - Set `max_promo = 0` for `batch_b >= 24` when `free_rem == 0` so prefill performs **zero persistent evictions** and streams all hot miss experts (`cnt >= 2`) straight into `mc.ephem_buf` (lowering the ephemeral threshold from `batch_b >= 32` to `batch_b >= 24` so 24–31 token prompts still get GPU streaming).
- **MTP verify (`2 <= B < 8`, `small_promo`):** When evicting (`free_rem == 0`) and `!mc.prefill_evict`, require `mc.freq[key] >= u16(mc.promote_threshold)` to match `B=1` decode.

#### Implementation & Verification Checklist
- [x] **1. Add `prefill_evict` config & `CHUD_PREFILL_EVICT` env toggle (`src/model/moe_cache.odin`):**
  - Add `prefill_evict: bool` to `MoE_Cache` (default `false`; `CHUD_PREFILL_EVICT=1` enables legacy behavior).
- [x] **2. Isolate `mc.freq` & LRU from prefill scans (`src/model/moe_cache.odin`):**
  - In `moe_forward_prefill`, skip `moe_freq_bump` and `lru_touch` when `batch_b >= 8 && !mc.prefill_evict`.
- [x] **3. Route warm prefill misses to `ephem_buf` instead of evicting (`src/model/moe_cache.odin`):**
  - When `free_rem == 0 && batch_b >= 24 && !mc.prefill_evict`, leave `max_promo = 0` so all hot misses stream into `mc.ephem_buf` (lower `ephem_buf` prefill threshold from `batch_b >= 32` to `batch_b >= 24`).
- [x] **4. Guard `small_promo` (MTP verify) evictions with `promote_threshold` (`src/model/moe_cache.odin`):**
  - Require `mc.freq[key] >= u16(mc.promote_threshold)` before evicting a resident slot when `small_promo && !mc.prefill_evict`.
- [x] **5. Build Binary (`./build.sh`):**
  - Verify clean Odin compilation with zero errors/warnings.
- [x] **6. Verification & A/B Benchmarks (Verified 2026-12-09):**
  - `--test-moe-cache --moe-cache-mib 256 --threads 8`: **PASS** (`wall=567.0 us/lyr`, `max_rel_err=2.06e-02`).
  - **3-turn alternating prefill ↔ decode A/B** (`Qwen4-35B-A3B-EXL3-16GB` + `UD-IQ2_XS`, `CHUD_EXL3_CPU_GGUF=all`, `131k ctx`, `3712 MiB` = 3,686 slots, `--mtp 3`, `--stats-interval 1`, `temp=0`, 200 gen tok/turn):
    - **Turn 2 Prefill (1,967 new code tok):** `296.7 tok/s` (`6629 ms`, `1168` promos) → **`319.7 tok/s`** (`6153 ms`, `0` promos, **`+7.8%`**).
    - **Turn 2 Decode (first 1.0s after prefill):** `74.5%` hit (`6,368` CPU misses, `64.9 tok/s`, turn avg `62.0 tok/s`) → **`81.5%` hit** (`+7.0%`, `5,188` CPU misses, `73.6 tok/s`, turn avg **`68.4 tok/s`**, **`+10.3%`**).
    - **Turn 3 Prefill (2,232 new code tok):** `311.2 tok/s` (`7172 ms`, `1190` promos) → **`325.5 tok/s`** (`6857 ms`, `0` promos, **`+4.6%`**).
    - **Turn 3 Decode (first 1.0s after prefill):** `76.3%` hit (`6,124` CPU misses, `665` promos, `64.6 tok/s`) → **`90.1%` hit** (**`+13.8%`**, `3,048` CPU misses **`-50.2%`**, `282` promos, **`69.9 tok/s`**).
