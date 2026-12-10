# Qnow — Phased Project Plan

**Objective:** Run `unsloth/Qwen4-35B-A3B-MLX-4bit` smoothly on a **16 GB Mac M1 Pro** within a **dynamic, user-configurable 4–12 GiB resident RAM budget** (e.g., 4–6 GiB for multitasking alongside IDE/browser, up to 10–12 GiB in dedicated mode; see `RAM_BUDGET.md`), streaming inactive MoE experts and PLE n-gram rows read-only from the NVMe SSD, and using lightweight learned predictors to maximize **cache hit rate** and **prefetch accuracy**.

**Target Ecosystem:** Drop-in MoE replacement for **`mlx-lm`** (with an OpenAI-compatible `/v1` server that plugs directly into **Unsloth Desktop**, Open WebUI, or coding agents).

---

## Ground-Truth Model Specs (from `config.json`)

| Parameter | Value | Impact on Qnow |
| :--- | :--- | :--- |
| Architecture | `Qwen4MoeForConditionalGeneration` | Hybrid **3:1** Gated DeltaNet (linear) + Sparse Full Attention (keeps KV cache small) |
| Layers | `40` | 30 linear attention + 10 full attention (`num_key_value_heads = 2`, `head_dim = 256`) |
| Hidden / Expert Dim | `2048` / `512` (`SwiGLU`, 3 matrices) | `3,145,728` params per routed expert |
| Experts | `256` routed (`top_k = 8`) + `1` shared | `10,240` routed experts total |
| Routed Expert Quant | `gate/up`: **4-bit**, `down`: **5-bit** (`group_size=64`) | **1.8125 MiB per expert** (`18.125 GiB` total routed experts) |
| Backbone Quant | Attention, DeltaNet, shared experts, hyper-connections, embeddings, untied LM head: **8-bit** | **`2.82 GiB`** resident in RAM (`2.87 GiB` with MTP; audited in `RAM_BUDGET.md`) |
| Extra Modules | `model-mtp.safetensors` (`54.53 MiB` backbone + `464 MiB` routed experts), `model-vision.safetensors` (`851.77 MiB`), PLE/Engram (`layers.1.ple`: `21.36 MiB` resident + **`10.73 GiB`** n-gram shards) | Skip vision for text-only; page MTP experts through the same slot bank; SSD-page PLE n-gram shards via row `pread()` |

> **SSD Safety Rule (see `SSD.md`):** Never call eager `mlx_lm.load()` on the full model on 16 GB RAM. Keep all expert streaming strictly **read-only**, pre-allocate fixed-size buffers, and verify `sysctl vm.swapusage` stays flat.

---

## Phase 0: Environment Setup, Model Audit & Exact RAM Budget

**Goal:** Verify the local checkpoint is complete and know the exact byte breakdown of every component before loading a single tensor into RAM.

**Tasks:**
- [x] 1. **Verify model download:** Confirm `model-00001-of-00007.safetensors` through `model-00007-of-00007.safetensors` and `model-mtp.safetensors` are all present in `/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit/`.
- [x] 2. **Zero-RAM metadata audit (`scripts/phase0/inspect_model.py`):** Parse `config.json` and `model.safetensors.index.json` (plus safetensors headers only) to compute exact sizes for:
   * Always-on text backbone (embeddings, LM head, DeltaNet/attention, shared experts, routers, hyper-connections).
   * PLE / Engram n-gram tables (determine whether they fit in RAM or should also be SSD-paged).
   * Routed MoE experts (`switch_mlp`: confirm `1.8125 MiB/expert`).
   * MTP module (`model-mtp.safetensors`: confirm ~80 MB resident backbone vs. ~464 MiB `mtp.layers.0.mlp.switch_mlp` experts to include in the repacked expert store).
- [x] 3. **Lock down the dynamic 4–12 GiB RAM budget tiers (`RAM_BUDGET.md`):** Compute exact allocations across the range (**4 GiB tight**, **6 GiB balanced**, **8 GiB performance**, **10 GiB high-cache**, **12 GiB dedicated**):
   * Always-on backbone (`2.82 GiB`, or `2.87 GiB` with MTP) + exact KV cache & DeltaNet recurrent state (`0.14–0.41 GiB` for 4K–16K context).
   * Configurable **Expert Slot Bank** (scaling from `0.78 GiB` = **11 experts/layer** in 4 GiB tight mode up to `8.42 GiB` = **116 experts/layer**, i.e., **45.3% of all 10,496 routed experts**, in 12 GiB dedicated mode).
   * Runtime + prefetch staging buffers (`220–300 MiB`).
- [x] 4. **Baseline tooling:** Set up Python venv with `mlx`, `mlx-lm`, Unsloth's `mlx_qwen4_moe.py`, and record baseline `smartctl` / `vm.swapusage`.

**Exit Gate:** Exact RAM budget table in repo; zero guesswork on tensor names, shapes, or quantization formats.

---

## Phase 1: One-Time Expert Repacking & Baseline SSD-Streaming `mlx-lm` Runtime

**Goal:** Get `Qwen4-35B-A3B-MLX-4bit` generating coherent text on the 16 GB M1 Pro strictly inside a configurable **3–12 GB RAM cap** with **0 swap growth** using simple baseline caching (`LRU` / `LRFU`).

**Tasks:**
- [x] 1. **One-time repacker (`scripts/phase1/repack_experts.py`):**
   * Stream through the safetensors shards layer-by-layer (never loading the full model) and write routed expert tensors (`model.layers.*.mlp.switch_mlp.*` plus `mtp.layers.0.mlp.switch_mlp.*`) into a contiguous, 4 KB page-aligned per-layer binary store + compact offset index.
   * Result: Any `(layer, expert_id)` across all 40 main layers + 1 MTP layer is fetched in a **single `pread()` syscall** (`1.8125 MiB`).
   * *(Run once to minimize SSD writes per `SSD.md`.)*
- [x] 2. **Lazy backbone loader (`qnow/loader.py`):**
   * Load non-expert text weights into MLX unified memory, skipping `vision_tower` and `switch_mlp` routed weights.
- [x] 3. **Batch-ready drop-in `SparseMoeBlock` + Fixed Slot Bank (`qnow/cache.py`, `qnow/moe_block.py`):**
   * Pre-allocate a fixed-size unified-memory slot bank (reused in place—no dynamic growth).
   * Design `cache.py` and `moe_block.py` from day 1 to accept **`T >= 1` tokens**, deduplicating the **union** of cache-missed experts per layer into batched `pread()` calls (supports prompt prefill immediately and MTP verification in Phase 4 without a rewrite).
   * Implement pluggable eviction policies starting with **LRU** and **LRFU**.
   * On router `top_8` selection: slice hits directly from the slot bank; fetch misses via `pread()` into evicted slots and run `mx.quantized_matmul`.
- [x] 4. **Baseline benchmark (`scripts/phase1/bench_baseline.py`):**
   * Measure wall-clock **tok/s**, **cache hit rate**, **average `pread()` latency per expert**, **RSS / Metal wired memory**, and **macOS swap delta**.

**Exit Gate:** Coherent generation on M1 Pro respecting the configured `--ram-budget` (tested at both low ~4 GB and high ~10 GB ceilings), swap delta $\approx 0$, and reproducible LRU/LRFU baseline numbers.

---

## Phase 2: Routing Trace Collection & MTP-Aware Offline Simulator

**Goal:** Measure the **theoretical ceiling (Belady's OPT)**, **zero-shot prefetch recall**, and **MTP multi-token amortization** offline before spending time training predictors.

**Tasks:**
- [x] 1. **Trace collector (`scripts/phase2/collect_traces.py`):**
   * Run the Phase 1 runtime across a diverse prompt suite (~50k–200k tokens: Python/C++ code, technical chat, `<think>` math reasoning, long prose).
   * Log compact routing traces (`top_8_ids` as `uint8`, `top_8_weights` as `float16` $\approx$ 64 MB total—SSD-safe).
   * For prefetch training data, either subsample `int8`-quantized hidden states $h_L$ (1 in 4–8 tokens) or stream them directly into an in-memory training buffer so raw hidden states don't hammer the SSD.
- [ ] 2. **MTP-aware offline cache simulator (`qnow/sim/cache_sim.py`):**
   * Replay routing traces across the full dynamic range (**1.5 GB, 3 GB, 6 GB, 8 GB, and 10 GB** expert cache budgets) for **both** standard decode ($k = 0$, 1 token/step) and **simulated MTP verification** ($k = 2, 3, 4$ drafted tokens grouped per step at realistic 60–80% acceptance rates).
   * Benchmark:
     * **LRU** (floor)
     * **LRFU** (grid-search decay factor)
     * **S3-FIFO**
     * **Belady's OPT** (clairvoyant oracle—theoretical ceiling)
   * Measure **SSD bytes read per accepted token** across $k = 0, 2, 3, 4$ to find the MTP sweet spot before expert-union blowup.
   * **Per-layer entropy analysis:** Measure expert reuse/entropy per layer and simulate **non-uniform per-layer slot allocation** vs. uniform slots across all 40 layers.
- [ ] 3. **Offline prefetch simulator (`qnow/sim/prefetch_sim.py`):**
   * Measure **zero-shot router reuse** ($W_{L+d} h_L$) recall at lookahead depths $d = 1, 2, 3$ and speculative fetch counts $m = 8, 10, 12$ for both $T = 1$ and MTP mini-batches ($T = k + 1$).

**Exit Gate (Data-Driven Go/No-Go):**
* Quantified hit-rate gap between `LRFU` and `Belady's OPT` under both $k = 0$ and MTP ($k = 2\text{--}4$)—determines whether Goal #2 still needs a neural eviction head once MTP + per-layer budgeting are active.
* Optimal MTP draft length $k^*$ (minimizing SSD bytes per accepted token).
* Quantified zero-shot prefetch recall at $d = 1, 2, 3$ (sets the exact target for Goal #1 to beat).

---

## Phase 3: Train Lightweight Predictors in MLX (Goal #1 & Goal #2)

**Goal:** Train compact, microsecond-latency predictors locally on the M1 Pro that measurably beat the Phase 2 baselines on held-out traces.

**Tasks:**
- [ ] 1. **Goal #1 — Vertical Prefetch Predictor (`qnow/predictors/prefetch.py`):**
   * Architecture: Tiny per-layer bottleneck MLP (`2048 -> 128 -> 256` per layer $\approx$ 15–25 MB total across 40 layers).
   * Input: Layer $L$'s hidden state $h_L$ (optionally concatenated with layer $L$'s routing summary).
   * Target: Layer $L+d$'s router distribution (trained with KL-divergence + top-$k$ binary cross-entropy) for $d = 1, 2$ (and $d = 3$ if Phase 1 SSD latency exceeds 2 layer times).
   * Evaluate **recall@8, recall@10, recall@12** vs. zero-shot router on held-out domains.
- [ ] 2. **Goal #2 — Horizontal Reuse / Eviction Predictor (`qnow/predictors/eviction.py`):** *(proceed if Phase 2 shows meaningful headroom over LRFU)*
   * Architecture: Tiny head taking a rolling `EMA(h_L)` (capturing current topic/domain) + lightweight recency/frequency features $\rightarrow$ predicts probability of reuse within the next $N \in \{16, 32, 64\}$ tokens for each of the 256 experts.
   * Combine with the **non-uniform per-layer cache quotas** discovered in Phase 2.
   * Validate in `cache_sim.py`: must beat `LRFU + per-layer budgeting` on held-out traces.

**Exit Gate:** Trained predictor weights (<30 MB total) beating zero-shot prefetching and LRFU eviction on held-out prompts in simulation.

---

## Phase 4: Live MTP Speculative Decoding, Async Prefetching & Hardware Tuning

**Goal:** Wire live MTP drafting and the trained predictors into the batch-ready `mlx-lm` runtime, and optimize for real M1 Pro unified-memory / NVMe hardware behavior.

**Tasks:**
- [ ] 1. **Live MTP drafting & verification (`qnow/mtp.py`):**
   * Load the ~80 MB MTP backbone into RAM (paging its 256 routed experts through the shared slot bank).
   * Draft $k^*$ candidate tokens (from Phase 2's sweep) and verify all $k^* + 1$ tokens in a single batched forward pass using the Phase 1 batch-ready `moe_block.py`, coalescing unique misses into parallel `pread()` calls.
- [ ] 2. **Async SSD prefetcher (`qnow/prefetcher.py`):**
   * Pre-allocated staging buffers + lightweight background `pread()` worker (C/Cython or `ctypes` wrapper around POSIX `pread` / macOS `dispatch_io` to avoid Python GIL stalls).
   * Trigger layer $L+d$ prefetch right after layer $L$ computes $h_L$; deduplicate against experts already in the slot bank.
- [ ] 3. **Apple Silicon memory-controller A/B test:**
   * Benchmark **overlapped async SSD DMA + Metal GPU compute** vs. **strictly serialized parallel `pread()` $\rightarrow$ GPU compute** (Apple Silicon's unified memory controller can experience DMA/GPU contention, as observed in `flash-moe`).
   * Keep whichever pipeline delivers higher real wall-clock tok/s.
- [ ] 4. **Full ablation benchmark:**
   * Compare: `LRU (k=0)` $\rightarrow$ `LRFU + per-layer budget` $\rightarrow$ `+ Live MTP` $\rightarrow$ `+ Learned Eviction` $\rightarrow$ `+ Learned Prefetch` on **tok/s**, **cache hit rate**, **SSD MB read per accepted token**, and **peak RSS**.

**Exit Gate:** Measurable real-world tok/s and SSD-read-reduction win over baseline LRU/LRFU on the M1 Pro with swap $\approx 0$.

---

## Phase 5: OpenAI-Compatible Serving & Ecosystem Integration

**Goal:** Expose Qnow as a clean daily-driver local server that plugs directly into mature desktop apps and coding agents.

**Tasks:**
- [ ] 1. **OpenAI-compatible server (`qnow/server.py`):**
   * Wire the custom loader, cache manager, predictors, and MTP loop into `mlx_lm.server` exposing `/v1/chat/completions` (including streaming SSE and `<think>` handling).
- [ ] 2. **Client verification:**
   * Verify seamless connection from **Unsloth Desktop**, Open WebUI, and CLI coding agents.
- [ ] 3. **Packaging & docs:**
   * Add a one-command CLI (`qnow serve --ram-budget 6G`, supporting `3G`–`12G` plus optional dynamic shrinking under macOS memory pressure) and document final M1 Pro benchmark curves across the 3–12 GB range in `README.md`.

**Exit Gate:** Usable daily-driver local `/v1` server running Qwen4-35B-A3B cleanly across a configurable 3–12 GB RAM budget on a 16 GB M1 Pro with documented benchmarks.

---

## Proposed Repository Layout

```text
Qnow/
├── README.md
├── SSD.md
├── PLAN.md
├── scripts/
│   ├── phase0/
│   │   └── inspect_model.py    # Phase 0: zero-RAM config + safetensors header audit
│   ├── phase1/
│   │   ├── repack_experts.py   # Phase 1: one-time page-aligned expert packer
│   │   └── bench_baseline.py   # Phase 1: LRU/LRFU tok/s, hit-rate, RSS, swap benchmark
│   └── phase2/
│       └── collect_traces.py   # Phase 2: lightweight routing + hidden-state logger
├── qnow/
│   ├── loader.py               # Lazy MLX backbone loader (skips vision & routed experts)
│   ├── cache.py                # Fixed-size slot bank + LRU / LRFU / Learned eviction
│   ├── prefetcher.py           # Async pread() staging & deduplication
│   ├── moe_block.py            # Drop-in Qwen4MoeSparseMoeBlock for mlx-lm
│   ├── mtp.py                  # Phase 4: MTP speculative drafting & batched verification
│   ├── server.py               # OpenAI-compatible /v1 wrapper
│   ├── sim/
│   │   ├── cache_sim.py        # LRU, LRFU, S3-FIFO, Belady's OPT, per-layer budgeting
│   │   └── prefetch_sim.py     # Zero-shot vs. trained MLP recall@k simulator
│   └── predictors/
│       ├── prefetch.py         # Goal #1: vertical layer L -> L+d MLP (MLX)
│       └── eviction.py         # Goal #2: horizontal reuse predictor (MLX)
└── artifacts/                  # Traces, simulator plots, trained predictor weights (gitignored)
```
