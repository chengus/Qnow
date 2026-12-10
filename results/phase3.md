**Phase 3:**

Total trained fp16 predictor footprint: **`27.2–27.8 MiB`** (`prefetch_d1`: `22.05 MiB` or `prefetch_d2`: `21.49 MiB` + `eviction_head`: `5.71 MiB`) — cleanly under the 30 MB target.

---

### 1. Goal #1 — Vertical Prefetch Predictors (Held-Out `test`)
Results from [phase3_prefetch_d1.json](file:///Users/lucentlu/Git%20Clone/Qnow/artifacts/predictors/phase3_prefetch_d1.json) and [phase3_prefetch_d2.json](file:///Users/lucentlu/Git%20Clone/Qnow/artifacts/predictors/phase3_prefetch_d2.json):

| Lookahead | `R@8` (ZS → MLP) | `R@10` (ZS → MLP) | `R@12` (ZS → MLP) | `R@16` (ZS → MLP) | MTP $k=4$ `R@12` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **$d = 1$** (`22.05 MiB`) | `58.66%` → **`73.97%`** (**+15.3%**) | `64.61%` → **`80.79%`** (**+16.2%**) | `68.86%` → **`85.12%`** (**+16.3%**) | `74.56%` → **`90.28%`** (**+15.7%**) | `72.14%` → **`84.52%`** (**+12.4%**) |
| **$d = 2$** (`21.49 MiB`) | `49.13%` → **`70.01%`** (**+20.9%**) | `54.49%` → **`76.65%`** (**+22.2%**) | `58.61%` → **`81.12%`** (**+22.5%**) | `64.59%` → **`86.67%`** (**+22.1%**) | `62.83%` → **`81.12%`** (**+18.3%**) |

- **Fixed collapsed PLE/attention layers:** `L1` jumped `16.4% → 68.7%` (**+52.3%**), `L14` `31.0% → 67.9%`, `L19` `30.4% → 68.0%`, and `L2` ($d=2$) jumped `10.2% → 62.5%` (**+52.3%**).
- **Strong cross-domain generalization ($d=1$ `R@12`):** `code 85.5%`, `long_prose 84.7%`, `math_think 84.6%`, `tech_chat 84.2%` (<1.3% spread).
- Even **2 layers ahead ($d=2$)** hits **81.1% Recall@12** — far higher than zero-shot at $d=1$ (`68.9%`), giving Phase 4's async prefetcher 2 full layer times to hide NVMe latency.

---

### 2. Goal #2 — Horizontal Reuse / Eviction Head (`5.71 MiB`, $w_{\text{ctx}} = 0.6$)
Results from [phase3_eviction.json](file:///Users/lucentlu/Git%20Clone/Qnow/artifacts/predictors/phase3_eviction.json) on held-out `test` ($k = 0$):

| Budget | LRFU (uni) | S3-FIFO (uni) | LRFU (non-uni) | **Learned + Non-Uni** | **OPT (uni)** | **SSD MiB/tok (LRFU uni → Learned+NU)** | **% of OPT Gap Closed** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **3.0 GiB** | 77.78% | 77.85% | 78.24% | **79.90%** | 86.87% | `128.9 → 116.6` (**−9.5%**) | 23.3% |
| **6.0 GiB** | 89.68% | 90.04% | 90.54% | **91.93%** | 94.96% | `59.8 → 46.8` (**−21.8%**) | **42.6%** |
| **8.0 GiB** | 93.69% | 94.02% | 94.42% | **95.36%** | 97.14% | `36.6 → 26.9` (**−26.4%**) | **48.4%** |
| **10.0 GiB** | 96.30% | 96.53% | 96.83% | **97.41%** | 98.39% | `21.4 → 15.0` (**−30.0%**) | **53.1%** |

*(Holds identically under MTP $k = 4$: e.g., 6.0 GiB improves `90.18% → 92.22%`, cutting SSD traffic by **−20.7%** and closing **43.0%** of the Belady OPT gap.)*
