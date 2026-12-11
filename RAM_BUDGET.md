# Qnow Phase 0 Audit & Dynamic RAM Budget

Generated and verified via [`scripts/phase0/inspect_model.py`](scripts/phase0/inspect_model.py) (zero-RAM metadata audit of `/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit`).

- **Index integrity:** `PASS` — exact 1:1 match between `model.safetensors.index.json` (`3,259` tensors, `35,441,894,008` B) and all 9 `.safetensors` headers (`0` missing, `0` extra, `0` duplicates).
- **Quantization overrides (`config.json`):** default 4-bit affine (`group_size=64`), plus `625` × 8-bit, `210` × 4-bit, and `41` × 5-bit overrides (`40` main + `1` MTP `switch_mlp.down_proj`).

## 1. Exact Model Component Breakdown

| Component | Tensors | Exact Bytes | Size (MiB / GiB) | Residency |
| :--- | ---: | ---: | ---: | :--- |
| **Always-on text backbone** | 2,093 | 3,000,810,752 | 2,861.80 MiB (2.7947 GiB) | **Resident in RAM** |
| — `linear_attn` (DeltaNet, 30 layers) | 570 | 1,075,703,040 | 1,025.87 MiB (1.0018 GiB) | Resident |
| — `embeddings` (`vocab_size=248,320`, 8-bit) | 3 | 540,344,320 | 515.31 MiB | Resident *(pageable for <4 GiB)* |
| — `lm_head` (untied, 8-bit) | 3 | 540,344,320 | 515.31 MiB | Resident |
| — `hyper_connections` (incl. 81 `hc_norm`) | 807 | 365,084,672 | 348.17 MiB | Resident |
| — `self_attn` (Full Attn, 10 layers) | 190 | 303,610,880 | 289.55 MiB | Resident |
| — `shared_experts` (40 layers) | 480 | 133,780,480 | 127.58 MiB | Resident |
| — `moe_routers` (40 layers, BF16) | 40 | 41,943,040 | 40.00 MiB | Resident |
| **PLE resident projections/norms** (`layers.1.ple.*`) | 13 | 22,397,208 | 21.36 MiB | **Resident in RAM** |
| **MTP backbone** (`model-mtp.safetensors`) | 67 | 57,175,680 | 54.53 MiB | **Resident (Phase 4)** |
| **PLE n-gram shards** (`layers.1.ple...shards.*`) | 384 | 11,520,258,048 | 10,986.57 MiB (10.7291 GiB) | **SSD-paged (row `pread`)** |
| **Main routed MoE experts** (40 × 256 = 10,240) | 360 | 19,461,570,560 | 18,560.00 MiB (18.1250 GiB) | **SSD-paged (Slot Bank)** |
| **MTP routed MoE experts** (1 × 256 = 256) | 9 | 486,539,264 | 464.00 MiB | **SSD-paged (Slot Bank)** |
| **Vision tower** (`model-vision.safetensors`) | 333 | 893,142,496 | 851.77 MiB | **Skipped (text-only)** |
| **Total checkpoint** | **3,259** | **35,441,894,008** | **33,800.02 MiB (33.0078 GiB)** | — |

### Key Audit Findings
1. **PLE / Engram must be SSD-paged:** `language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.*` (note: `config.json` has `ple_layer_ids: [2]`, while weight keys are 0-indexed under `layers.1.ple`) is **10.73 GiB** (`384` tensors across `128` shards, `1,250,028` rows/shard). Each row is **`72` bytes** (`64 B` U32 weight + `4 B` BF16 scales + `4 B` BF16 biases); with `ngram_size=3` and `heads_per_ngram=8` (`16` heads total), each token reads only **`1,152` B** of payload via random `pread()`. Its `13` non-shard tensors (`conv1d`, `key_proj`, `value_proj`, norms, offsets) total **`21.36 MiB`** and stay resident.
2. **Routed Expert Uniformity & Page Alignment:** Verified across **all 41 layers** (`40` main + `1` MTP) that every layer has identical tensor shapes/dtypes and exact size **`1,900,544` B (`1.8125 MiB`) per expert** = **`464 × 4 KiB` pages** (naturally 4 KB page-aligned with zero padding):
   - `gate_proj` (4-bit, `g=64`): `weight` (`U32 [512, 256]` = 512 KiB) + `scales` (`BF16 [512, 32]` = 32 KiB) + `biases` (`BF16 [512, 32]` = 32 KiB) = **576 KiB**
   - `up_proj` (4-bit, `g=64`): `weight` (`U32 [512, 256]` = 512 KiB) + `scales` (`BF16 [512, 32]` = 32 KiB) + `biases` (`BF16 [512, 32]` = 32 KiB) = **576 KiB**
   - `down_proj` (5-bit, `g=64`): `weight` (`U32 [2048, 80]` = 640 KiB) + `scales` (`BF16 [2048, 8]` = 32 KiB) + `biases` (`BF16 [2048, 8]` = 32 KiB) = **704 KiB**
   - Total per expert: `576 + 576 + 704 = 1,856 KiB` = **`1.8125 MiB`**.
3. **Resident Baseline & Practical Minimum Cap:** Always-on text backbone (`2,861.80 MiB`) + PLE resident (`21.36 MiB`) = **`2,883.16 MiB` (`2.82 GiB` / `3.02 GB`)**, or **`2,937.68 MiB` (`2.87 GiB` / `3.08 GB`)** with the MTP backbone (`54.53 MiB`). Because the resident backbone alone is already `2.82 GiB` (`3.02 GB`) and each layer needs at least `top_k = 8` active experts (`14.5 MiB` active working set), **`4.0 GiB` is the practical resident floor** (unless `embed_tokens`, `515.31 MiB`, is also SSD-paged for a ~3.5 GiB emergency mode).

---

## 2. Exact KV Cache & Recurrent State Math (from `config.json`)

- **DeltaNet fixed state (30 linear layers):**
  - SSM state: `30 × [32 value_heads × 128 k_dim × 128 v_dim × 4 B (float32)]` = **`60.00 MiB`**
  - Conv1d state (`kernel=4`, `conv_dim=8192`, `bf16`): `30 × [8192 × 3 × 2 B]` = **`1.41 MiB`**
  - Total DeltaNet fixed state: **`61.41 MiB`** (`64,389,120` B)
- **PLE conv1d fixed state:** `[8192 × 3 × 2 B]` = **`48 KiB`**
- **Full-attention KV cache (`bf16`, `num_kv_heads=2`, `head_dim=256`):**
  - Main (10 layers): **`20.00 KiB/token`** (`80 MiB @ 4K`, `160 MiB @ 8K`, `320 MiB @ 16K`)
  - MTP (1 full-attention layer, when enabled): **`+2.00 KiB/token`** (`+8 MiB @ 4K`, `+16 MiB @ 8K`, `+32 MiB @ 16K`)
- **Sparse-attention indexer key cache (10 layers, `indexer_kv_heads=1`, `indexer_head_dim=128`, `bf16`):**
  - **`0.625 KiB/token`** compressed (`4×` ratio: `2.5 MiB @ 4K` to `10 MiB @ 16K`; uncompressed upper bound `2.50 KiB/token` = `10–40 MiB`).

---

## 3. Dynamic 4–12 GiB RAM Budget Tiers (16 GB Mac M1 Pro)

- Runtime + Staging Overhead: `220–300 MiB` covering Python + MLX Metal runtime, PLE row buffers, and trained predictor weights (`<30 MiB` in Phase 3+). With the C++ zero-copy `preadv` slot bank (`qnow/csrc/qnow_native.cpp`, `qnow/native.py`), demand reads write directly into MLX's 9 unified-memory `MTLBuffer` slot banks with zero staging-buffer RAM and zero Metal scatter copies—cutting measured MLX peak overhead from `+240 MiB` down to `+10 MiB` (`9.59 GiB` active / `9.60 GiB` peak at `10G`). Optional `--prefetch` uses pre-allocated staging buffers (`14.5 MiB` for `T=1` up to `58 MiB` for MTP `T=4`).
- Slot Bank Math: Every row below satisfies `Slots = PerLayer × Layers`, `SlotBank = Slots × 1.8125 MiB` exactly, and `PerLayer ≥ 11 > top_k (8)`. Tiers with `(+MTP)` share the slot bank across all 41 routed layers (`10,496` total experts).

| Tier | Target Cap | Backbone | KV + State (Context) | Runtime + Staging | Expert Slot Bank (Exact) | Slots (Per Layer) | % of Routed Experts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tight | 4.0 GiB | 2.82 GiB (no MTP) | 0.14 GiB (4K) | 0.21 GiB (220 MiB) | 0.78 GiB (797.5 MiB) | 440 (11 / 40L) | 4.3% (of 10,240) |
| Balanced (Multitasking) | 6.0 GiB | 2.87 GiB (+MTP) | 0.24 GiB (8K) | 0.25 GiB (260 MiB) | 2.61 GiB (2,675.2 MiB) | 1,476 (36 / 41L) | 14.1% (of 10,496) |
| Performance (Daily Driver) | 8.0 GiB | 2.87 GiB (+MTP) | 0.33 GiB (12K) | 0.27 GiB (280 MiB) | 4.50 GiB (4,607.4 MiB) | 2,542 (62 / 41L) | 24.2% (of 10,496) |
| High-Cache (Peak 16 GB) | 10.0 GiB | 2.87 GiB (+MTP) | 0.41 GiB (16K) | 0.29 GiB (300 MiB) | 6.39 GiB (6,539.5 MiB) | 3,608 (88 / 41L) | 34.4% (of 10,496) |
| Dedicated (24 GB+ Macs) | 12.0 GiB | 2.87 GiB (+MTP) | 0.41 GiB (16K) | 0.29 GiB (300 MiB) | 8.42 GiB (8,620.2 MiB) | 4,756 (116 / 41L) | 45.3% (of 10,496) |

> Verified 16 GB M1 Pro Sweet Spots (`MTP k=3`, `prefetch=off`, `--eviction-refresh-interval 8`): Keep `--ram-budget` at `6G` (`9.37 tok/s` sustained, `-8.0 MiB` swap, ideal alongside heavy IDE/browser use), `8G` (`9.90–11.61 tok/s` sustained, `7.39 / 7.73 GiB` MLX, `-72.0 MiB` swap — zero-swap daily driver), or `10G` (**`14.11 tok/s`** sustained over 2,012 `--think` tokens, `18.6 tok/s` prefill, `89.0%` served, `9.59 / 9.60 GiB` MLX active/peak with zero RAM pressure after the C++ zero-copy `preadv` slot bank eliminated staging copies and Python RSS churn). Reserve `12G` for 24 GB+ Macs.

---

## 4. Baseline Environment & SSD/Swap Metrics (2026-12-09)

- **Python / `uv` venv (`.venv`):** Python `3.13`, `uv 0.10.2`
- **Packages:** `mlx 0.32.5` (`Device(gpu, 0)`), `mlx-lm 0.32.3.dev26+g3c5fda5c2` (git `main` for `qwen4_exp`), `safetensors >= 0.8.0`, `huggingface-hub >= 2.6.0`, `tiktoken 0.14.0`
- **Qwen4 MoE Patch:** [`qnow/mlx_qwen4_moe.py`](qnow/mlx_qwen4_moe.py) (`patch_qwen4_moe()` verified → `{'mlx_lm': True, 'mlx_vlm': False}`)
- **Baseline `sysctl vm.swapusage`:** `total = 4096.00M  used = 3076.06M  free = 1019.94M  (encrypted)`
- **Baseline `smartctl -a disk0` (`APPLE SSD AP0512R`):**
  - `Percentage Used`: `2%`
  - `Data Units Read`: `271,884,623` (`139 TB`)
  - `Data Units Written`: `130,771,373` (`66.9 TB`)
  - `Host Read Commands`: `8,102,883,605`
  - `Host Write Commands`: `3,897,223,376`
  - `Power On Hours`: `2,957`
