### Learned Expert Prefetching & Caching for SSD-Backed MoE Inference on Apple Silicon

**Goal**  
Run a large sparse Mixture-of-Experts LLM (e.g., Qwen 35B-A3B, ~35B total / ~3B active parameters) smoothly on a 16 GB Mac M1 Pro while keeping the active RAM footprint strictly within 3–6 GB and streaming inactive experts from the NVMe SSD.

**Core Idea**  
Instead of relying solely on OS `mmap` or basic LRU caching, train lightweight predictors to make SSD-backed expert paging both higher hit-rate and lower latency:
1. Short-Horizon Prefetch Predictor: Uses layer $L$'s hidden state to predict layer $L+d$'s top-$k$ experts ahead of time, overlapping async SSD reads with GPU compute (beating zero-shot next-layer router reuse, especially for $d \ge 2$).
2. Learned Cache Eviction & Per-Layer Budgeting: Approximates Belady's OPT by predicting near-future expert reuse from recent routing/hidden-state context, and allocates the 3–6 GB RAM budget non-uniformly across layers based on each layer's expert entropy.

**Target Hardware & Constraints**
* Machine: 16 GB Unified Memory Mac M1 Pro (Metal / MLX).
* Memory Budget: 3–6 GB resident RAM (attention, routers, shared experts, KV cache, and hot routed experts); remaining ~15–20 GB of quantized weights streamed read-only from NVMe SSD.
* Key Bottleneck: NVMe read bandwidth (~3–5 GB/s) and unified memory fabric contention between SSD DMA and Metal GPU compute.

**Planned Workflow**
1. Trace Collection: Log per-token, per-layer routing decisions and hidden states across diverse workloads (code, chat, math, prose).
2. Offline Simulation: Benchmark LRU, LRFU, zero-shot prefetching, and Belady's OPT (theoretical ceiling) under a 3–6 GB cache budget.
3. Predictor Training: Train tiny per-layer MLPs (~10–25 MB total) locally in MLX to maximize prefetch recall and cache hit rate.
4. Runtime Integration: Plug the predictors into an Apple Silicon SSD-streaming runtime (such as a fork of `flash-moe` or `anemll-flash-mlx`) and benchmark real tokens/sec and latency.