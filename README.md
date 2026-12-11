# Qnow — Learned Expert Caching, Prefetching & Live MTP for SSD-Backed MoE Inference on Apple Silicon

Run `unsloth/Qwen4-35B-A3B-MLX-4bit` (~35B total / ~3B active parameters, 33 GiB checkpoint) smoothly on a 16 GB Mac M1 Pro at up to **14.11 tok/s** (`10G`), `9.90–11.61 tok/s` (`8G`), or `9.37 tok/s` (`6G`, `-8.0 MiB` swap) inside a configurable 6–10 GiB resident RAM budget, streaming inactive MoE experts and PLE n-gram rows read-only from NVMe SSD.

---

## Measured M1 Pro Benchmarks (16 GB Unified Memory, 14-Core GPU, `F_NOCACHE=1`)

Full phase progression and ablations in [results/summary.md](results/summary.md) ([phase2_task23.md](results/phase2_task23.md), [phase3.md](results/phase3.md), [phase4_results.md](results/phase4_results.md)) and RAM breakdown in [RAM_BUDGET.md](RAM_BUDGET.md).

### 16 GB RAM Sweet Spots (`6G` / `8G` / `10G`, `MTP k=3`, `prefetch=off`)

| Mode | RAM Budget | MLX Active / Peak | Prefill | Sustained Decode (`--think`) | Cache Served | MTP Accept | Swap Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced (Multitasking) | `6G` | 5.48 / 5.73 GiB | 9.56 tok/s | 9.37 tok/s (751 toks) | 73.58% | 80.0% | -8.0 MiB |
| Performance (Daily Driver) | `8G` | 7.39 / 7.73 GiB | 11.25 tok/s | 9.90–11.61 tok/s (751 toks) | 81.85–84.89% | 82.7% | -72.0 MiB |
| Peak (C++ `preadv` Slot Bank) | `10G` | 9.59 / 9.60 GiB | 18.6 tok/s | **14.11 tok/s** (2,012 toks) | 89.0% | 83% (1,439/1,725) | 0 pressure |

Why `10G` runs cleanly on 16 GB Macs: Phase 6 cut >2 GiB of Python RSS churn (lifting pre-C++ `10G` to 13.60 tok/s on 751 tokens, `+261.8 MiB` swap), and the C++ zero-copy `preadv` slot bank (`qnow/csrc/qnow_native.cpp`) then eliminated staging buffers and Metal scatter copies—dropping MLX peak overhead from `+240 MiB` to `+10 MiB` (`9.59 / 9.60 GiB`) and nearly doubling prefill (`9.8 -> 18.6 tok/s`). On the same 2,012-token `10G` run, `prefetch=off` beats `--prefetch` (`14.11` vs `12.15 tok/s`).

For comparison, the 100%-in-RAM GPU floor on the 14-core M1 Pro (0 SSD reads) is `59.0 ms/step` (`16.9 tok/s`) at `T=1` (`k=0`) and `89.3 ms/step` (`44.8 raw tok/s`, `~29.9 tok/s` effective with 83% MTP accept) at `T=4` (`k=3`).

### Progression Summary (`8G` & `10G`, see [results/summary.md](results/summary.md))

| Milestone | Decode tok/s | Notes |
| :--- | ---: | :--- |
| Phase 1 `LRU (k=0)` | 3.94 (6G) / 4.25 (8G) | Contiguous 4 KB repacked expert store |
| Phase 4 v3 (`MTP k=3` + Learned Eviction + Non-Uniform) | 6.91 (6G) / 8.70 (8G) | 128-token greedy parity baseline (`0 MiB` swap at 8G) |
| Phase 6 Pipeline (751 toks `--think`) | 9.90 (8G) / 13.60 (10G) | `mx.async_eval`, zero-rerun DeltaNet rollback, `mmap` staging |
| Option 2 C++ `preadv` Slot Bank (2,012 toks `--think`) | **14.11** (10G) | Zero-copy `preadv()` into `MTLBuffer`s, `--eviction-refresh-interval 8` |

---

## Quick Start

### 1. One-Time Setup & Expert Repacking (Run Once — SSD-Safe per [SSD.md](SSD.md))
```bash
uv sync
uv run python scripts/phase1/repack_experts.py
```
`qnow/native.py` auto-compiles `qnow/csrc/qnow_native.cpp` into `qnow/_native.dylib` on first import (requires Apple `clang++`).

### 2. Run a Prompt Inline (Streaming Output + Stats)
```bash
uv run qnow run "Write a concise Python LRU cache." --ram-budget 8G
# Or with <think> reasoning enabled:
uv run qnow ask "Find all positive integers n where n^2 + 20n + 11 is a square." --think --ram-budget 10G
```

Add `--tui` for a live view of expert routing, cache occupancy, SSD reads, throughput, and MLX memory.

```bash
uv run qnow run "Explain how mixture-of-experts routing works." --ram-budget 8G --no-mtp --prefetch --tui
```

Use Up/Down or Page Up/Page Down to select a layer, and press `q` to exit. The expert map shows the latest unique IDs routed for that layer. `H` marks a resident hit, `P` marks a claimed prefetch, and `M` marks a demand read. Claimed prefetches count toward the served rate and may still incur wait time. Phase counters reset when prefill ends. The final view remains open for inspection.

Add `--record-tui FILE` to save a JSONL trace with or without the dashboard. Use a new path for each run.

```bash
uv run qnow run "Explain how mixture-of-experts routing works." --ram-budget 8G --tui --record-tui routing.jsonl
```

Each `layer` record includes the expert IDs routed for each input position, the batch's hit/prefetch/miss lists (`layers[0].last_lookup`), slot occupancy, and cumulative phase statistics. Use `forward_id` to join layer and output-token records to the `forward` record with the input IDs and zero-based starting position. MTP verification can emit several tokens from one forward pass, and the trace also includes draft and replay passes. The file contains token IDs and generated text.

### MLX graph routing (on by default)

Run the greedy comparison first. Each mode gets a fresh engine. The script checks
every generated token ID and reports decode throughput. Use `--budget 6` or
`--budget 10` to change the GiB budget, or `--no-mtp` for single-token decode.

```bash
uv run python -m scripts.bench_graph_route --budget 8 --tokens 128
uv run qnow run "Explain MoE routing." --ram-budget 8G --no-graph-route
```

Graph routing defaults to on for `run`, `ask`, `gen` and `serve`. Use
`--no-graph-route` to disable it or `--graph-route` to enable it explicitly.
Both flags override `QNOW_GRAPH_ROUTE` (`0` disables it, `1` enables it).
The first build uses Apple Clang, nanobind and the installed MLX headers.
Qnow falls back to Python routing if the extension cannot load or if the
native slot bank or learned eviction is unavailable.

For eligible target layers, MLX schedules a CPU operation after GPU routing.
It resolves slots and fills misses before the GPU gathers weights. This removes
the Python router readback while retaining the cross-device dependency.
Prefill, drafting, TUI, trace recording, prefetch and layers with fewer slots
than the maximum routed IDs per batch use the original path. For MTP k=3
the threshold is 32 slots. Run `uv run python tests/test_route.py` to test
native slot selection and reads without Metal.

### 3. Start the OpenAI-Compatible Local Server (`/v1`)

Balanced multitasking (`6G`, `9.37 tok/s` sustained):
```bash
uv run qnow serve --ram-budget 6G --port 8080
```

Daily driver (`8G`, `9.90–11.61 tok/s` sustained, `-72 MiB` swap) or peak 16 GB speed (`10G`, `14.11 tok/s` sustained):
```bash
uv run qnow serve --ram-budget 8G --port 8080
```
(Or invoke directly via `uv run python -m qnow.cli serve --ram-budget 8G --port 8080`.)

### 4. Connect Clients (Unsloth Desktop, Open WebUI, Coding Agents, `curl`)
- Base URL: `http://127.0.0.1:8080/v1`
- Model ID: `qwen4-35b-a3b-qnow`
- API Key: any non-empty string (e.g. `qnow`)
- Supports streaming SSE, `<think>...</think>` -> `reasoning_content` parsing, `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health`.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-qnow",
    "messages": [{"role": "user", "content": "Write a concise Python LRU cache."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

---

## Default Configuration

| Flag / Setting | Default | Description |
| :--- | :--- | :--- |
| `--ram-budget` | `6G` | Target resident RAM cap (`6G` multitasking, `8G` daily driver, `10G` peak 16 GB speed) |
| `--policy` | `auto` (`learned`) | Uses Phase 3 Goal #2 `EMA(h_L)` + LRFU eviction when `eviction_head.npz` is present |
| `--eviction-refresh-interval` | `8` | Re-evaluates the learned eviction EMA head every 8 evictions per layer |
| `--w-ctx` | `0.6` | Context reuse weight for learned eviction (`0.4` LRFU + `0.6` EMA head) |
| Non-uniform quotas | enabled | Phase 2 per-layer slot allocation (disable with `--no-non-uniform`) |
| `--graph-route` / `--no-graph-route` | on | Schedule eligible target-layer lookups and reads on the MLX CPU stream |
| Live MTP (`--draft-k`) | `3` | Drafts 3 tokens and verifies 4 in one pass with zero-rerun DeltaNet rollback (disable with `--no-mtp`) |
| `--prefetch` | off | Goal #1 async vertical prefetch (recommended only with `--no-mtp`; `--prefetch-depth 2`, `--prefetch-m 8`) |
| `--io-threads` | `8` | Persistent C++ `preadv()` worker threads (`qnow/_native.dylib`, auto-built on first import) |
| `--allow-os-cache` | off (`F_NOCACHE=1`) | Bypasses macOS page cache on expert `.bin` files to prevent double-buffering |
| `--mlx-cache-limit` | `256` (MiB) | Caps MLX's allocator cache to keep peak memory flat |

---

## Architecture Highlights
- Lazy Resident Backbone (`qnow/loader.py`): Loads only the `2.82 GiB` text backbone (skipping vision and 18.1 GiB routed experts), pages the `10.73 GiB` PLE n-gram table directly from `.safetensors` via `os.pread()`, and fuses all 81 `GatedResidual` hyper-connection blocks via `@mx.compile`.
- C++ Zero-Copy `preadv` Slot Bank + `mx.gather_qmm` (`qnow/csrc/qnow_native.cpp`, `qnow/native.py`, `qnow/cache.py`, `qnow/moe_block.py`): Persistent C++ thread pool issues `preadv()` directly into MLX's 9 unified-memory 4 KB page-aligned `MTLBuffer` slot banks (zero staging buffer RAM, zero `mx.array` copies, zero `scatter_batch` Metal kernels), paired with C++ `qnow_select_victim_learned` (~0.3 us), `--eviction-refresh-interval 8` default, Phase 2 non-uniform per-layer quotas, and Phase 3 Goal #2 `EMA(h_L)` learned eviction (`5.71 MiB` fp16).
- Live MTP Speculative Decoding & Zero-Rerun Rollback (`qnow/mtp.py`, `qnow/server.py`): Loads only the `54.53 MiB` resident MTP backbone (paging `mtp.0` experts through the shared slot bank), drafts `k=3` tokens, verifies `k+1` tokens in one batched forward pass, and replays only the 30 DeltaNet recurrences on draft rejection (`6.7x` faster rollback).
- Offline Simulators & Predictors (`qnow/sim/`, `qnow/predictors/`): Full Phase 2–3 pipeline (105k-token dense `int8` traces, Belady's OPT / S3-FIFO / LRFU / MTP simulator, and `22 MiB` Goal #1 vertical prefetch MLPs achieving `85.1%` R@12 at `d=1` and `81.1%` R@12 at `d=2`).
