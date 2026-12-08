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
