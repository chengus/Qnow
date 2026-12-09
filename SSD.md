The key rule of thumb: **SSD *reads* cause virtually zero wear—only *writes* wear out NAND flash.** Streaming experts read-only from your NVMe via `pread()` or read-only `mmap()` won't hurt your SSD at all.

The actual SSD wear risks in this project come from **unintentional writes**. Here are the 4 places they happen and how to avoid them:

### 1. Avoid macOS Swap Thrashing (Biggest Risk on 16 GB)
If your process (or Metal) allocates more writable memory than free RAM, macOS continuously writes RAM pages to swap on the SSD.
* **Never** run default eager `mlx_lm.load()` on the full ~20 GB model on your 16 GB Mac.
* Pre-allocate a **fixed-size** expert cache + staging buffer (your 3–6 GB budget) at startup and reuse those buffers in place, rather than letting Python/MLX allocate and grow buffers freely.
* Keep an eye on **Activity Monitor → Memory → Swap Used** (or run `sysctl vm.swapusage`). If Swap Used climbs during inference, lower your cache size or context length.

### 2. Don't Dump Raw Hidden-State Traces to Disk
Writing routing traces can accidentally write tens of GBs if you're not careful:
* **For the eviction simulator:** You only need `top_8_ids` (`uint8`) per token/layer—for 200k tokens × 40 layers, that's only **~64 MB** (negligible).
* **For the prefetch predictor:** Saving full FP16 hidden states (`200k × 40 × 2048 × 2B`) would write **~32 GB** per run. Instead:
  * **Subsample** (e.g., save hidden states for 1 in 4 or 1 in 8 tokens) and quantize them to `int8`, **or**
  * **Train online / in-memory** in mini-batches as traces are generated, so hidden states never touch the SSD at all.

### 3. Repack Model Weights Once
Repacking the ~20 GB safetensors into your indexed per-expert binary file writes ~20 GB *once*. On a typical 512 GB–1 TB M1 Pro SSD (rated for ~300–600+ TBW), 20 GB is **<0.01%** of its lifespan—completely fine as long as you don't re-run repacking scripts in a loop.

### 4. Sanity-Check Your Actual Writes (Optional)
If you want peace of mind while developing, you can check your SSD's real lifetime writes with `smartctl -a disk0` (from `brew install smartmontools`) and watch **`Data Units Written`** before and after a test session. If it barely moves, your setup is truly read-only and safe.