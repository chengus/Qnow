## Phase 2 Task 2, 3 Results:

### 1. Cache Eviction & Belady's OPT Gap 
*(Standard decode $k = 0$, tuned LRFU $\lambda = 0.01$)*

| Expert Cache | Slots/L | LRU | LRFU | S3-FIFO | Belady OPT | **OPT − LRFU Gap** | **SSD MiB/tok (LRFU → OPT)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1.5 GiB** | 21 | 61.24% | 63.93% | **64.08%** | 74.58% | **+10.65%** | `209.2 → 147.4` (**−29.5%**) |
| **3.0 GiB** | 42 | 75.91% | 77.78% | **77.85%** | 86.87% | **+9.09%** | `128.9 → 76.2` (**−40.9%**) |
| **6.0 GiB** | 84 | 89.18% | 89.68% | **90.04%** | 94.96% | **+5.28%** | `59.8 → 29.3` (**−51.1%**) |
| **8.0 GiB** | 112 | 93.52% | 93.69% | **94.02%** | 97.14% | **+3.45%** | `36.6 → 16.6` (**−54.6%**) |
| **10.0 GiB** | 141 | 96.26% | 96.30% | **96.53%** | 98.39% | **+2.09%** | `21.4 → 9.4` (**−56.3%**) |

- **Huge headroom:** Even at 6.0 GiB (90% hit rate), Belady's OPT cuts SSD traffic **in half** (`59.8 → 29.3 MiB/tok`). Under MTP ($k = 4$), the OPT − LRFU gap stays large (**+6.19%** at 3.0 GiB, **+4.74%** at 6.0 GiB).
- **Free runtime win:** **S3-FIFO** beats both LRU and tuned LRFU at every single budget with O(1) cost and no hyperparameter tuning.

---

### 2. Non-Uniform Per-Layer Slot Allocation — **Free −8% to −14% SSD Read Reduction**
Learned on `train` (entropy spans `6.57` bits at L19 to `7.63` bits at L0) and evaluated on `test` at identical total RAM:
- **3.0 GiB:** `77.78% → 78.24%` (`+0.46%`, **−2.1% SSD reads**)
- **6.0 GiB:** `89.68% → 90.54%` (`+0.86%`, `59.83 → 54.88 MiB/tok`, **−8.3% SSD reads**; allocates `160` slots to L0 / `136` to L14 vs. `48` to L19)
- **8.0 GiB:** `93.69% → 94.42%` (`+0.73%`, **−11.4% SSD reads**)
- **10.0 GiB:** `96.30% → 96.83%` (`+0.53%`, **−14.1% SSD reads**)

---

### 3. Optimal MTP Draft Length $k^*$
- **1.5 GiB (21 slots/L):** **$k^* = 2$** (`205.1 MiB/tok`). At $k = 3, 4$, the union size (`|U| = 20–23`) exceeds the 21-slot cap and thrashes (`239.5 MiB/tok`).
- **3.0–10.0 GiB (42–141 slots/L):** **$k^* = 3\text{--}4$** (`4` at $\alpha \ge 0.7$, `2–3` at $\alpha = 0.6$). Cuts sequential decode forward passes by **2.5×–2.8×** (`11,251 → 4,041` steps) while **reducing** SSD MiB/accepted token (`128.9 → 125.5 MiB/tok` at 3.0G).

---

### 4. Zero-Shot Prefetch Recall ($W_{L+d} h_L$) — **MASSIVE GO for Goal #1**
*(Self-layer $d=0$ `int8` fidelity check = **99.33%** Recall@8)*

| Lookahead | `R@8` ($T=1$) | `R@10` ($T=1$) | `R@12` ($T=1$) | `R@16` ($T=1$) | MTP $k=3$ (`R@8` / `R@12`) | Worst Layers (`R@8`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **$d = 1$** | **58.66%** (60.4% macro) | 64.61% | 68.86% | 74.56% | 61.17% / 71.64% | L1: `16.4%`, L19: `30.4%`, L14: `31.0%` |
| **$d = 2$** | **49.13%** (50.7% macro) | 54.49% | 58.61% | 64.59% | 52.35% / 62.21% | L2: `10.2%`, L15: `30.6%`, L19: `31.0%` |
| **$d = 3$** | **46.75%** (48.7% macro) | 51.90% | 55.93% | 61.94% | 50.18% / 59.73% | L3: `11.5%`, L13: `30.4%`, L17: `32.6%` |

Zero-shot router reuse collapses sharply at $d = 2, 3$ (`49%` / `47%`) and across PLE / attention boundaries (`10%–31%`), giving Phase 3's per-layer bottleneck MLPs huge room to beat it.

