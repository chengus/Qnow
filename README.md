### Qnow — Learned Expert Prefetching, Caching & MTP for SSD-Backed MoE Inference on Apple Silicon

**Goal**  
Run a large sparse Mixture-of-Experts LLM (**`unsloth/Qwen4-35B-A3B-MLX-4bit`**, ~35B total / ~3B active parameters) smoothly on a **16 GB Mac M1 Pro** within a **dynamic, configurable 3–12 GB resident RAM budget** (3–6 GB for multitasking alongside IDE/browser, up to 10–12 GB in dedicated mode), streaming inactive experts read-only from the NVMe SSD.

**Core Ideas**  
Instead of relying solely on OS `mmap` or basic LRU caching, Qnow combines three levers inside a drop-in **`mlx-lm`** MoE backend (with an OpenAI-compatible `/v1` server for **Unsloth Desktop**, Open WebUI, or coding agents):
1. **Short-Horizon Vertical Prefetch Predictor:** Uses layer $L$'s hidden state to predict layer $L+d$'s top-$k$ experts ahead of time, overlapping async SSD reads with GPU compute (beating zero-shot next-layer router reuse, especially for $d \ge 2$).
2. **Learned Cache Eviction & Per-Layer Budgeting:** Approximates Belady's OPT by predicting near-future expert reuse from recent routing/hidden-state context, and allocates the expert slot bank non-uniformly across layers based on each layer's expert entropy.
3. **MTP Speculative Decoding (`model-mtp.safetensors`):** Keeps MTP's lightweight ~80 MB backbone resident (paging its routed experts through the shared slot bank) to draft $k$ candidate tokens and verify $k+1$ tokens in a single batched pass—amortizing SSD reads across shared experts and providing short-horizon horizontal lookahead.

**Target Hardware & Constraints**
* **Machine:** 16 GB Unified Memory Mac M1 Pro (Metal / MLX).
* **Memory Budget:** Dynamic **3–12 GB** resident RAM (always-on backbone, KV cache, and fixed-size expert slot bank); remaining quantized routed experts (~18.1 GiB total, `1.8125 MiB` per expert at 4/4/5-bit) streamed read-only from NVMe SSD with zero swap growth.
* **Key Bottleneck:** NVMe read bandwidth (~3–5 GB/s) and unified memory fabric contention between SSD DMA and Metal GPU compute.

**Planned Workflow** (see [PLAN.md](PLAN.md) & [SSD.md](SSD.md))
1. **Phase 0 — Model Audit:** Zero-RAM metadata inspection of `config.json` and safetensors shards (including `model-mtp.safetensors` and PLE/Engram) to lock down the 3–12 GB RAM tiers.
2. **Phase 1 — Baseline SSD-Streaming Runtime:** One-time page-aligned expert repacking + batch-ready (`T >= 1`) `mlx-lm` MoE replacement with fixed-size slot bank (`LRU` / `LRFU`) and zero swap.
3. **Phase 2 — Traces & MTP-Aware Offline Simulator:** Log compact routing traces and benchmark `LRU`, `LRFU`, `S3-FIFO`, **Belady's OPT**, per-layer entropy budgeting, zero-shot prefetching, and simulated MTP draft lengths ($k = 0, 2, 3, 4$) across 1.5–10 GB expert cache budgets.
4. **Phase 3 — Predictor Training:** Train tiny per-layer MLX predictors (~15–25 MB total) for vertical prefetching and (where simulator headroom justifies it) horizontal reuse/eviction.
5. **Phase 4 — Live MTP & Async Prefetch Integration:** Wire live MTP drafting + async `pread()` prefetching into `mlx-lm`, A/B test overlapped vs. serialized SSD+Metal execution, and run full ablations.
6. **Phase 5 — OpenAI-Compatible Serving:** Expose `/v1/chat/completions` (`qnow serve --ram-budget 6G`) for Unsloth Desktop and local agents.
