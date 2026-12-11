# Qnow Benchmark & Architecture Summary

Hardware: 16 GB Mac M1 Pro (14-core GPU, 512 GB NVMe SSD), `F_NOCACHE=1` (no OS page-cache double-buffering).  
Model: `unsloth/Qwen4-35B-A3B-MLX-4bit` (~35B total / ~3B active parameters, 33.01 GiB checkpoint, 40 main + 1 MTP MoE layers, 1.8125 MiB per routed expert).

Detailed phase reports:
- [Phase 2 offline simulation & non-uniform budgeting](phase2_task23.md)
- [Phase 3 vertical prefetch & horizontal eviction predictors](phase3.md)
- [Phase 4–6 live MTP, A/B ablations, and pipeline optimization](phase4_results.md)
- [RAM budget & model audit](../RAM_BUDGET.md)
- [Phased project plan](../PLAN.md)

---

## 1. Current M1 Pro Peak Results (16 GB Unified Memory)

Latest peak on `feat/cpp-metal-slot-bank` reaches **14.11 tok/s** sustained over 2,012 `--think` tokens at `10G` with the C++ zero-copy `preadv` slot bank (`qnow/csrc/qnow_native.cpp`, `qnow/native.py`), `--eviction-refresh-interval 8` default, `MTP k=3`, and `prefetch=off`.

| Tier | Workload | Decode | Prefill | Cache Served | Demand SSD | MTP Accept | MLX Active / Peak | Swap Delta |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6G (Phase 6) | 751 toks (`--think`) | 9.37 tok/s | 9.56 tok/s | 73.58% | — | 80.0% | 5.48 / 5.73 GiB | -8.0 MiB |
| 8G (Phase 6) | 751 toks (`--think`) | 9.90–11.61 tok/s | 11.25 tok/s | 81.85–84.89% | — | 82.7% | 7.39 / 7.73 GiB | -72.0 MiB |
| 10G (Phase 6, pre-C++) | 751 toks (`--think`) | 13.60 tok/s | 9.67 tok/s | 89.07% | — | 82.7% | 9.38 / 9.75 GiB | +261.8 MiB |
| 10G (C++ slot bank) | 2,012 toks (`--think`) | **14.11 tok/s** | 18.6 tok/s | 89.0% | 91,223.1 MiB | 83% (1,439/1,725) | 9.59 / 9.60 GiB | 0 pressure |

Notes on the 2,012-token `10G` C++ slot-bank run:
- Cache breakdown: 406,021 resident hits vs. 50,330 demand reads (89.0% served).
- NVMe throughput: 91,223.1 MiB read in 26,340 ms (3.38 GiB/s, 18.5% of total runtime).
- Memory headroom: MLX active/peak was 9.59 / 9.60 GiB (+10 MiB peak overhead, down from +240 MiB pre-C++), with zero RAM pressure.

### Measured 100%-in-RAM GPU Floor (0 SSD Reads, 14-Core M1 Pro)

To separate Metal GPU compute limits from NVMe streaming overhead, we measured the exact MLX forward floor with all weights resident in RAM (0 SSD reads):

| Mode | Step Latency | Raw Throughput | Effective Throughput (incl. draft/rollback at 83% accept) |
| :--- | ---: | ---: | ---: |
| T=1 (`k=0` standard decode) | 59.0 ms/step | 16.9 tok/s | 16.9 tok/s |
| T=4 (`MTP k=3` batched verify) | 89.3 ms/step | 44.8 tok/s | ~29.9 tok/s |

At 14.11 tok/s sustained while streaming 91.2 GiB from NVMe, Qnow reaches ~83% of the `k=0` in-RAM speed and ~47% of the theoretical `MTP k=3` zero-SSD GPU ceiling on 14 GPU cores.

---

## 2. End-to-End Progression Across Phases

The project progressed from a naive `pread` + LRU baseline (3.94 tok/s at `6G`, 4.25 tok/s at `8G`) to 14.11 tok/s at `10G` by stacking algorithmic caching improvements, speculative MTP verification, runtime pipelining, and zero-copy native I/O:

| Phase / Milestone | Key Change | Representative Decode | Cache / SSD Impact |
| :--- | :--- | :--- | :--- |
| Phase 1 Baseline | Contiguous 4 KB repacked store + `LRU (k=0)` | 3.94 tok/s (6G), 4.25 tok/s (8G) | 72.38% hit (6G), 84.61% hit (8G) |
| Phase 2 Simulation | Belady OPT audit, MTP `k*=3`, non-uniform quotas | — | -8.3% to -14.1% SSD reads free via non-uniform layer quotas |
| Phase 3 Predictors | Goal #1 prefetch MLPs (`21.5–22.1 MiB`) + Goal #2 eviction head (`5.71 MiB`) | — | Prefetch `d=1/d=2` R@12: 85.1% / 81.1%; Eviction closes 43–53% of OPT gap |
| Phase 4 v1–v3 | Live MTP (`k=3`), `mx.gather_qmm`, `LayerSlotBank`, `@mx.compile` backbone | 6.91 tok/s (6G), 8.70 tok/s (8G, 128t) | +75.4% (6G) and +54.0% (8G) over LRU; 0 MiB swap at 8G |
| Phase 5 Serving | OpenAI `/v1` server (`qnow serve`), CLI, live TUI (`--tui`, `--record-tui`) | 9.37 tok/s (6G), 11.61 tok/s (8G, 753t) | `-8.0 MiB` swap on 6G sustained `--think` |
| Phase 6 Pipeline | `mx.async_eval`, zero-rerun DeltaNet/PLE rollback, 4 KB `mmap` staging, vectorized eviction | 9.90 tok/s (8G), 13.60 tok/s (10G, 751t) | Cut >2 GiB Python RSS churn; unlocked `10G` on 16 GB Macs |
| Option 2 C++ Slot Bank | Native `preadv()` directly into 9 `MTLBuffer` slot banks + C++ victim select + refresh interval 8 | **14.11 tok/s** (10G, 2,012t) | Prefill 9.8 -> 18.6 tok/s (+90%); MLX peak overhead +240 -> +10 MiB |

---

## 3. Phase-by-Phase Technical Highlights

### Phase 1 & Phase 2: Repacking & Offline Oracle Analysis
- One-time repacking (`scripts/phase1/repack_experts.py`) packs all 40 main + 1 MTP routed MoE layers (10,496 experts, 1.8125 MiB each) into 4 KB page-aligned per-layer binary files so any expert loads in a single read syscall.
- Offline trace replay ([phase2_task23.md](phase2_task23.md)) across 1.5–10 GiB budgets showed Belady's OPT cuts SSD reads by 40–56% over LRFU, non-uniform per-layer slot allocation cuts SSD reads by 8.3–14.1% at zero RAM cost, and `MTP k*=3–4` cuts sequential decode passes by 2.5x–2.8x while lowering SSD bytes per accepted token.

### Phase 3: Lightweight MLX Predictors (`<28 MiB` Total)
- Goal #1 vertical prefetch MLPs (`qnow/predictors/prefetch.py`, [phase3.md](phase3.md)): Bottleneck MLPs (`2048 -> 128 -> 256` per layer) lifted held-out Recall@12 from 68.86% -> 85.12% at `d=1` (`22.05 MiB`) and 58.61% -> 81.12% at `d=2` (`21.49 MiB`), fixing collapsed PLE and attention-boundary layers (e.g., L2 at `d=2` jumped 10.2% -> 62.5%).
- Goal #2 horizontal eviction head (`qnow/predictors/eviction.py`): Rolling `EMA(h_L)` reuse predictor (`5.71 MiB` fp16) paired with non-uniform layer quotas reduced simulated SSD traffic by 21.8% at 6 GiB and 26.4% at 8 GiB, closing 42.6%–53.1% of the Belady OPT gap.

### Phase 4 & Phase 5: Live MTP & Ablation Results
- Live MTP (`qnow/mtp.py`) loads only the 54.53 MiB resident MTP backbone and pages `mtp.0` experts through the shared slot bank, achieving 77–83% draft acceptance across `k=3` verification steps.
- On standard `k=0` decode (128 tokens, [phase4_results.md](phase4_results.md)), Goal #1 async prefetch lifts `8G` speed from 6.48 -> 7.05 tok/s (+8.8%, 90.81% hit rate) and `6G` speed from 4.62 -> 5.89 tok/s (+27.5%).
- Under `MTP k=3`, batched verification already coalesces ~5–6 unique misses/layer into parallel reads, so disabling speculative prefetch (`prefetch=off`) consistently outperforms `--prefetch` (`8.70` vs `8.08 tok/s` at `8G` on 128 tokens; `14.11` vs `12.15 tok/s` at `10G` on 2,012 tokens).

### Phase 6: Runtime & Pipeline Optimization
- `mx.async_eval()` pipelining overlaps Metal MoE execution with Python cache bookkeeping.
- Zero-rerun hybrid-cache rollback replays only the 30 tiny `gated_delta_update` recurrences on accepted slices (`1.07s -> 0.16s` rollback, 6.7x faster) instead of re-running the 40-layer target forward pass.
- 4 KB page-aligned `mmap` staging eliminated >2 GiB of Python `os.pread`/`bytearray` RSS churn, resolving macOS VM compressor thrashing at `10G` on 16 GB Macs and cutting `8G` 256-token `--think` runtime by +35.7% vs. Phase 5 (`7.19 -> 9.76 tok/s`).

### Option 2: C++ Zero-Copy `preadv` Slot Bank (`feat/cpp-metal-slot-bank`)
- `qnow/csrc/qnow_native.cpp` -> `qnow/_native.dylib` (auto-compiled on first import by `qnow/native.py` via `clang++ -O3 -std=c++20 -pthread`).
- A persistent C++ worker pool calls `qnow_preadv_batch()` to issue POSIX `preadv()` syscalls directly into MLX's 9 unified-memory 4 KB page-aligned `MTLBuffer` slot banks (`LayerSlotBank`), eliminating staging buffer RAM, `mx.array` host copies, and `scatter_batch` Metal kernels.
- `qnow_copy_blob_to_slot()` copies pre-fetched expert blobs directly into the 9 `MTLBuffer` slot pointers, and `qnow_select_victim_learned()` executes LRFU/learned victim scoring in C++ (~0.3 us per eviction) with `--eviction-refresh-interval 8` as the default.
- Measured gains over Phase 6 pre-C++: prefill throughput nearly doubled from 9.8 -> 18.6 tok/s (+90%), MLX peak memory overhead dropped from +240 MiB -> +10 MiB (9.59 GiB active / 9.60 GiB peak at `10G`), and sustained `10G` decode reached 14.11 tok/s over 2,012 `--think` tokens.

### Prefetch A/B on the 2,012-Token `10G` C++ Slot-Bank Run

Comparing `prefetch=off` vs `--prefetch` on the exact same 2,012-token `--think` run (`10G`, `--eviction-refresh-interval 8`, `MTP k=3`):

| Configuration | Decode | Cache Served | Demand SSD | Read + Wait Time | Prefetch Precision |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `prefetch=off` (default) | **14.11 tok/s** | 89.0% | 91.2 GiB (91,223.1 MiB) | 26.34s read + 0.00s wait | — |
| `--prefetch` | 12.15 tok/s | 90.3% | 79.9 GiB | 24.53s read + 1.95s wait | 80.1% (5,781 used / 1,434 wasted) |

Even at 80.1% prefetch precision, the 1,434 wasted speculative reads plus 1.95s prefetch wait and extra predictor overhead reduce net decode speed by 1.96 tok/s, confirming `prefetch=off` as the optimal default under `MTP k=3`.
