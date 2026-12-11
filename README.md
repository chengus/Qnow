# Qnow — Learned Expert Caching, Prefetching & Live MTP for SSD-Backed MoE Inference on Apple Silicon

Run `unsloth/Qwen4-35B-A3B-MLX-4bit` (~35B total / ~3B active parameters, 33 GiB checkpoint) smoothly on a 16 GB Mac M1 Pro at up to `13.60 tok/s` (`10G`), `11.61 tok/s` (`8G`), or `9.37 tok/s` (`6G`, `-8 MiB` swap) inside a configurable 6–10 GiB resident RAM budget, streaming inactive MoE experts and PLE n-gram rows read-only from NVMe SSD.

---

## Measured M1 Pro Benchmarks (16 GB Unified Memory, `F_NOCACHE=1`, Greedy Parity Verified)

Full ablation details in [results/phase4_results.md](results/phase4_results.md) and RAM breakdown in [RAM_BUDGET.md](RAM_BUDGET.md).

### Recommended 16 GB RAM Sweet Spots (`6G` / `8G` / `10G`)

| Mode | RAM Budget | MLX Active / Peak | Short Bench (`128` toks) | Sustained (`~751` toks, `--think`) | Cache Hit | MTP Accept | Swap Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced (Multitasking) | `6G` | `5.48 / 5.73 GiB` | `6.91 tok/s` | `9.37 tok/s` | 73.58% | 80.0% | `-8.0 MiB` |
| Performance (Daily Driver) | `8G` | `7.39 / 7.73 GiB` | `8.70 tok/s` | `9.90–11.61 tok/s` | 81.85–84.89% | 82.7% | `-72.0 MiB` |
| Max Speed (Phase 6, Dedicated) | `10G` | `9.38 / 9.75 GiB` | — | `13.60 tok/s` (55.13s) | 89.07% | 82.7% | `+261.8 MiB` |

> Why `10G` now works on 16 GB Macs (Phase 6): Phase 6's zero-copy 4 KB page-aligned `mmap` staging cut Python RSS by >2 GiB (eliminating per-step `os.pread` / `bytearray` churn), unlocking `10G` at `13.60 tok/s` (`+261.8 MiB` swap) when running with light background apps. Use `6G` for heavy multitasking alongside IDE/browser, `8G` for zero-swap daily driving (`-72 MiB` swap), or `10G` for peak 16 GB speed. (`12G` remains for 24 GB+ Macs.)

### Full Ablation Ladder (`8.0 GiB` Tier, 128 Tokens, `F_NOCACHE=1`)

| Configuration | Decode tok/s | vs. 8G LRU | Cache Hit Rate | Demand SSD (MiB/t) | Swap Delta |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `LRU` (`k=0`, uniform) | `5.65` | baseline | 84.91% | 87.5 | +422 MiB |
| `LRFU` + Phase 2 Non-Uniform Budget (`k=0`) | `6.21` | +9.9% | 85.61% | 83.5 | +460 MiB |
| `S3-FIFO` + Non-Uniform (`k=0`) | `6.29` | +11.3% | 85.27% | 85.4 | +56 MiB |
| `+ Goal #2 Learned Eviction` (`5.7 MiB`, `k=0`) | `6.48` | +14.7% | 87.51% | 72.4 (−17.3%) | -6 MiB |
| `+ Goal #1 Async Prefetch` (`21.5 MiB`, `d=2, k=0`) | `7.05` | +24.8% | 90.81% | 53.3 | +34 MiB (`wait=0.26s`) |
| `+ Live MTP (k=3)` + Learned Eviction + Non-Uniform | `8.70` | +54.0% | 82.39% | 97.8 | `0 MiB` |

---

## Quick Start

### 1. One-Time Setup & Expert Repacking (Run Once — SSD-Safe per [SSD.md](SSD.md))
```bash
uv sync
uv run python scripts/phase1/repack_experts.py
```

### 2. Run a Prompt Inline (Streaming Output + Stats)
```bash
uv run qnow run "Write a concise Python LRU cache." --ram-budget 8G
# Or with <think> reasoning enabled:
uv run qnow ask "Find all positive integers n where n^2 + 20n + 11 is a square." --think --ram-budget 8G
```

Add `--tui` for a live view of expert routing, cache occupancy, SSD reads, throughput, and MLX memory.

```bash
uv run qnow run "Explain how mixture-of-experts routing works." --ram-budget 8G --no-mtp --prefetch --tui
```

Use ↑/↓ or Page Up/Page Down to select a layer, and press `q` to exit. The expert map shows the latest unique IDs routed for that layer. `H` marks a resident hit, `P` marks a claimed prefetch, and `M` marks a demand read. Claimed prefetches count toward the served rate and may still incur wait time. Phase counters reset when prefill ends. The final view remains open for inspection.

Add `--record-tui FILE` to save a JSONL trace with or without the dashboard. Use a new path for each run.

```bash
uv run qnow run "Explain how mixture-of-experts routing works." --ram-budget 8G --tui --record-tui routing.jsonl
```

Each `layer` record includes the expert IDs routed for each input position, the batch's hit/prefetch/miss lists (`layers[0].last_lookup`), slot occupancy, and cumulative phase statistics. Use `forward_id` to join layer and output-token records to the `forward` record with the input IDs and zero-based starting position. MTP verification can emit several tokens from one forward pass, and the trace also includes draft and replay passes. The file contains token IDs and generated text.

### 3. Start the OpenAI-Compatible Local Server (`/v1`)

Balanced multitasking (`6G` → `6.91 tok/s`):
```bash
uv run qnow serve --ram-budget 6G --port 8080
```

Peak 16 GB speed (`8G` → `8.70 tok/s`, `0 MiB` swap):
```bash
uv run qnow serve --ram-budget 8G --port 8080
```
(Or invoke directly via `uv run python -m qnow.cli serve --ram-budget 8G --port 8080`.)

### 3. Connect Clients (Unsloth Desktop, Open WebUI, Coding Agents, `curl`)
- Base URL: `http://127.0.0.1:8080/v1`
- Model ID: `qwen4-35b-a3b-qnow`
- API Key: any non-empty string (e.g. `qnow`)
- Supports streaming SSE, `<think>...</think>` → `reasoning_content` parsing, `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health`.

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

## Architecture Highlights
- Lazy Resident Backbone (`qnow/loader.py`): Loads only the `2.82 GiB` text backbone (skipping vision and 18.1 GiB routed experts), pages the `10.73 GiB` PLE n-gram table directly from `.safetensors` via `os.pread()`, and fuses all 81 `GatedResidual` hyper-connection blocks via `@mx.compile`.
- In-Place Stacked `LayerSlotBank` + Fused `mx.gather_qmm` (`qnow/cache.py`, `qnow/moe_block.py`): Executes all routed experts in 3 fused Metal kernels per layer with Phase 2 non-uniform per-layer slot quotas and Phase 3 Goal #2 `EMA(h_L)` learned eviction (`5.71 MiB` fp16).
- Live MTP Speculative Decoding (`qnow/mtp.py`): Loads only the `54.53 MiB` resident MTP backbone (paging `mtp.0` experts through the shared slot bank), drafts `k=3` tokens, and verifies all `k+1` tokens in one batched forward pass with exact hybrid DeltaNet + KV cache rollback.
- Offline Simulators & Predictors (`qnow/sim/`, `qnow/predictors/`): Full Phase 2–3 pipeline (105k-token dense `int8` traces, Belady's OPT / S3-FIFO / LRFU / MTP simulator, and `22 MiB` Goal #1 vertical prefetch MLPs achieving `85.1%` R@12 at `d=1` and `81.1%` R@12 at `d=2`).
