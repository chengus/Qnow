#!/usr/bin/env python3
"""Phase 3 Task 2 — Goal #2: Horizontal Reuse / Eviction Predictor (`qnow/predictors/eviction.py`).

Trains a tiny per-layer context reuse head in MLX:
    p_ctx = sigmoid(MLP_L(EMA(h_L)))   in (0, 1)^256
where MLP_L is `2048 -> bottleneck (32) -> LayerNorm -> SiLU -> 256`
(~0.14 MiB/layer in fp16 => ~5.7 MiB total across all 40 layers).

Target (smooth multi-horizon future reuse proxy for Belady's OPT):
    y_e(t) = 0.5 * I[next_use(e, t) <= 16]
           + 0.3 * I[next_use(e, t) <= 32]
           + 0.2 * I[next_use(e, t) <= 64]

At eviction time, combines `p_ctx(e | EMA(h_L))` with normalized LRFU recency/frequency:
    keep_score(e, t) = (1 - w_ctx) * (crf / (1 + crf)) + w_ctx * p_ctx(e, t)
with `w_ctx` tuned on `val` and validated on held-out `test` against:
  - LRFU (uniform)
  - S3-FIFO (uniform)
  - LRFU + Phase 2 Non-Uniform Per-Layer Budget
  - Belady's OPT
across 1.5, 3.0, 6.0, 8.0, 10.0 GiB (both k = 0 and MTP k = 4).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from qnow.predictors.prefetch import build_domain_balanced_indices
from qnow.sim.cache_sim import (
    EXPERT_MIB,
    NUM_EXPERTS,
    NUM_LAYERS,
    budget_gib_to_slots_per_layer,
    build_layer_step_unions,
    run_policy_all_layers,
)
from qnow.trace import dequantize_hidden_int8_np, iter_trace_shards

HIDDEN_DIM = 2048
MIB = 1024**2


def compute_ema_np(x: np.ndarray, *, beta: float = 0.90) -> np.ndarray:
    """Compute causal rolling EMA over `(T, D)` float32 hidden states."""
    T, D = x.shape
    out = np.empty((T, D), dtype=np.float32)
    if T == 0:
        return out
    one_m = 1.0 - beta
    cur = x[0].copy()
    out[0] = cur
    for t in range(1, T):
        cur = beta * cur + one_m * x[t]
        out[t] = cur
    return out


def compute_reuse_targets_np(top8_ids: np.ndarray) -> np.ndarray:
    """Compute smooth multi-horizon future reuse targets `(T, 256)` in `[0, 1]` for one sequence."""
    T = top8_ids.shape[0]
    INF = T + 1000
    next_seen = np.full(NUM_EXPERTS, INF, dtype=np.int32)
    targets = np.zeros((T, NUM_EXPERTS), dtype=np.float32)

    for t in range(T - 1, -1, -1):
        dist = next_seen - t
        y = np.zeros(NUM_EXPERTS, dtype=np.float32)
        y[dist <= 64] = 0.2
        y[dist <= 32] = 0.5
        y[dist <= 16] = 1.0
        targets[t] = y
        for eid in top8_ids[t]:
            next_seen[int(eid)] = t

    return targets


def build_eviction_mlp(hidden_dim: int = HIDDEN_DIM, bottleneck: int = 32, num_experts: int = NUM_EXPERTS):
    """Instantiate a single-layer `EvictionReuseMLP` in MLX."""
    import mlx.nn as nn

    class EvictionReuseMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(hidden_dim, bottleneck, bias=True)
            self.ln = nn.LayerNorm(bottleneck)
            self.fc2 = nn.Linear(bottleneck, num_experts, bias=True)

        def __call__(self, ema_x: Any) -> Any:
            h = nn.silu(self.ln(self.fc1(ema_x)))
            return self.fc2(h)  # logits; apply sigmoid for reuse probability

    return EvictionReuseMLP()


def forward_eviction_layer_np(ema_f32: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    """Pure-NumPy inference returning reuse probabilities `(T, 256)` in `(0, 1)`."""
    fc1_w = params["fc1.weight"].astype(np.float32)
    fc1_b = params["fc1.bias"].astype(np.float32)
    ln_w = params["ln.weight"].astype(np.float32)
    ln_b = params["ln.bias"].astype(np.float32)
    fc2_w = params["fc2.weight"].astype(np.float32)
    fc2_b = params["fc2.bias"].astype(np.float32)

    h = ema_f32 @ fc1_w.T + fc1_b
    mean = h.mean(axis=-1, keepdims=True)
    var = ((h - mean) ** 2).mean(axis=-1, keepdims=True)
    h = ((h - mean) / np.sqrt(var + 1e-5)) * ln_w + ln_b
    h = h / (1.0 + np.exp(-np.clip(h, -40.0, 40.0)))
    logits = h @ fc2_w.T + fc2_b
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def load_ema_and_targets_for_group(
    trace_dir: Path,
    split: str,
    layer_indices: list[int],
    *,
    ema_beta: float = 0.90,
    compute_targets: bool = True,
) -> tuple[
    dict[int, np.ndarray],
    dict[int, np.ndarray] | None,
    list[np.ndarray],
    list[str],
    list[int],
]:
    """Stream `split` shards and compute per-sequence `EMA(h_L)` + reuse targets for `layer_indices`."""
    ema_lists: dict[int, list[np.ndarray]] = {l: [] for l in layer_indices}
    tgt_lists: dict[int, list[np.ndarray]] = {l: [] for l in layer_indices}
    routing_seqs: list[np.ndarray] = []
    domains: list[str] = []
    seq_lens: list[int] = []

    for entry, routing, hidden in iter_trace_shards(trace_dir, split=split, load_hidden=True):
        if hidden is None:
            continue
        h_pos = hidden["hidden_positions"]
        ids = routing["top_k_ids"][h_pos]  # (T, 40, 8)
        hq = hidden["hidden_int8"]
        hs = hidden["hidden_scales"]
        T = int(ids.shape[0])
        if T == 0:
            continue
        routing_seqs.append(ids)
        domains.append(entry["domain"])
        seq_lens.append(T)
        for l in layer_indices:
            h_f32 = dequantize_hidden_int8_np(hq[:, l], hs[:, l])
            ema_l = compute_ema_np(h_f32, beta=ema_beta).astype(np.float16)
            ema_lists[l].append(ema_l)
            if compute_targets:
                tgt_lists[l].append(compute_reuse_targets_np(ids[:, l, :]))

    ema_by_l = {l: np.concatenate(ema_lists[l], axis=0) for l in layer_indices}
    tgt_by_l = (
        {l: np.concatenate(tgt_lists[l], axis=0) for l in layer_indices}
        if compute_targets
        else None
    )
    return ema_by_l, tgt_by_l, routing_seqs, domains, seq_lens


def train_single_eviction_layer(
    *,
    layer_idx: int,
    ema_train_f16: np.ndarray,
    y_train: np.ndarray,
    train_domains: list[str],
    train_lens: list[int],
    ema_val_f16: np.ndarray,
    y_val: np.ndarray,
    bottleneck: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> tuple[dict[str, np.ndarray], float]:
    """Train one `EvictionReuseMLP` and return `(best_fp16_params, best_val_bce)`."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    mx.random.seed(seed + layer_idx)
    rng = np.random.default_rng(seed + layer_idx)

    model = build_eviction_mlp(HIDDEN_DIM, bottleneck, NUM_EXPERTS)
    n_train = len(ema_train_f16)
    steps_per_epoch = max(1, n_train // batch_size)
    lr_sched = optim.cosine_decay(lr, epochs * steps_per_epoch, lr * 0.05)
    optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=weight_decay)

    def bce_loss(m: Any, xb: mx.array, yb: mx.array) -> mx.array:
        z = m(xb)
        raw = mx.maximum(z, 0.0) - z * yb + mx.logaddexp(mx.array(0.0, dtype=mx.float32), -mx.abs(z))
        return mx.mean(raw)

    loss_and_grad = nn.value_and_grad(model, bce_loss)

    def eval_val() -> float:
        losses = []
        for s0 in range(0, len(ema_val_f16), 1024):
            xb = mx.array(ema_val_f16[s0 : s0 + 1024].astype(np.float32))
            yb = mx.array(y_val[s0 : s0 + 1024], dtype=mx.float32)
            lv = bce_loss(model, xb, yb)
            mx.eval(lv)
            losses.append(float(lv.item()))
        return float(np.mean(losses))

    best_loss = eval_val()
    best_params = {
        k: np.asarray(v.astype(mx.float16), dtype=np.float16)
        for k, v in tree_flatten(model.parameters())
    }

    for _ in range(epochs):
        order = build_domain_balanced_indices(
            train_domains, train_lens, num_samples=n_train, rng=rng
        )
        for s0 in range(0, n_train - batch_size + 1, batch_size):
            bidx = order[s0 : s0 + batch_size]
            xb = mx.array(ema_train_f16[bidx].astype(np.float32))
            yb = mx.array(y_train[bidx], dtype=mx.float32)
            loss, grads = loss_and_grad(model, xb, yb)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)

        vl = eval_val()
        if vl < best_loss:
            best_loss = vl
            mx.eval(model.parameters())
            best_params = {
                k: np.asarray(v.astype(mx.float16), dtype=np.float16)
                for k, v in tree_flatten(model.parameters())
            }

    return best_params, best_loss


# ---------------------------------------------------------------------------
# Learned Eviction Simulator (Compatible with cache_sim.py step unions)
# ---------------------------------------------------------------------------


def sim_layer_learned_eviction(
    steps: list[tuple[int, ...]],
    p_ctx_steps: np.ndarray,
    cap: int,
    *,
    w_ctx: float = 0.5,
    decay_lambda: float = 0.01,
) -> tuple[int, int]:
    """Simulate hybrid Learned Reuse + LRFU eviction on one layer.

    Args:
        steps: List of length `S` of tuples of unique expert IDs per step.
        p_ctx_steps: `(S, 256)` float32 predicted future reuse probabilities at each step.
        cap: Slot capacity for this layer.
        w_ctx: Weight on `p_ctx` vs normalized LRFU CRF score (`0.0` = pure LRFU).
        decay_lambda: LRFU decay factor.
    """
    entries: dict[int, tuple[float, int]] = {}
    clock = 0
    hits = 0
    misses = 0
    base = 0.5 ** decay_lambda
    pow_cache: dict[int, float] = {0: 1.0}
    w_crf = 1.0 - w_ctx

    def decay(dt: int) -> float:
        val = pow_cache.get(dt)
        if val is None:
            val = base ** dt
            if dt < 4096:
                pow_cache[dt] = val
        return val

    for s_idx, req in enumerate(steps):
        req_hits: list[int] = []
        req_misses: list[int] = []
        for e in req:
            if e in entries:
                req_hits.append(e)
            else:
                req_misses.append(e)
        hits += len(req_hits)
        misses += len(req_misses)

        for e in req_hits:
            clock += 1
            sc, lt = entries[e]
            entries[e] = (sc * decay(clock - lt) + 1.0, clock)

        if not req_misses:
            continue

        p_row = p_ctx_steps[s_idx]
        chunks = [req_misses] if len(req) <= cap else [
            req_misses[i : i + cap] for i in range(0, len(req_misses), cap)
        ]
        for chunk in chunks:
            pinned = set(req) if len(req) <= cap else set(chunk)
            for e in chunk:
                if e not in entries and len(entries) >= cap:
                    victim = -1
                    min_keep = float("inf")
                    for cand, (sc, lt) in entries.items():
                        if cand in pinned:
                            continue
                        crf = sc * decay(clock - lt)
                        crf_norm = crf / (1.0 + crf)
                        keep = w_crf * crf_norm + w_ctx * float(p_row[cand])
                        if keep < min_keep:
                            min_keep = keep
                            victim = cand
                    if victim != -1:
                        del entries[victim]
                clock += 1
                entries[e] = (1.0, clock)

    return hits, misses


def build_step_p_ctx(
    sequences: list[np.ndarray],
    p_ctx_per_layer: list[np.ndarray],
    *,
    k: int,
    alpha: float = 0.7,
    seed: int = 42,
) -> list[np.ndarray]:
    """Align per-token `p_ctx_per_layer[l]` `(N_toks, 256)` to MTP step start indices."""
    if k == 0:
        return p_ctx_per_layer
    rng = np.random.default_rng(seed)
    step_tok_indices: list[int] = []
    offset = 0
    for seq in sequences:
        T = seq.shape[0]
        pos = 0
        while pos < T:
            step_tok_indices.append(offset + pos)
            end = min(T, pos + k + 1)
            acc_draft = 0
            while acc_draft < k and rng.random() < alpha:
                acc_draft += 1
            pos += min(end - pos, 1 + acc_draft)
        offset += T
    idx_arr = np.asarray(step_tok_indices, dtype=np.int32)
    return [p[idx_arr] for p in p_ctx_per_layer]


def compute_all_p_ctx_for_split(
    trace_dir: Path,
    split: str,
    all_params: dict[int, dict[str, np.ndarray]],
    *,
    ema_beta: float = 0.90,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute `(routing_seqs, p_ctx_per_layer)` for all 40 layers on `split`."""
    p_lists: list[list[np.ndarray]] = [[] for _ in range(NUM_LAYERS)]
    routing_seqs: list[np.ndarray] = []

    for _, routing, hidden in iter_trace_shards(trace_dir, split=split, load_hidden=True):
        if hidden is None:
            continue
        h_pos = hidden["hidden_positions"]
        ids = routing["top_k_ids"][h_pos]
        hq = hidden["hidden_int8"]
        hs = hidden["hidden_scales"]
        if ids.shape[0] == 0:
            continue
        routing_seqs.append(ids)
        for l in range(NUM_LAYERS):
            h_f32 = dequantize_hidden_int8_np(hq[:, l], hs[:, l])
            ema_l = compute_ema_np(h_f32, beta=ema_beta)
            p_l = forward_eviction_layer_np(ema_l, all_params[l]).astype(np.float16)
            p_lists[l].append(p_l)

    p_per_layer = [np.concatenate(p_lists[l], axis=0) for l in range(NUM_LAYERS)]
    return routing_seqs, p_per_layer


def eval_learned_all_layers(
    layer_steps: list[list[tuple[int, ...]]],
    p_ctx_steps: list[np.ndarray],
    capacities: list[int],
    *,
    w_ctx: float,
    lrfu_lambda: float = 0.01,
) -> dict[str, Any]:
    total_hits = 0
    total_misses = 0
    for l in range(NUM_LAYERS):
        h, m = sim_layer_learned_eviction(
            layer_steps[l],
            p_ctx_steps[l],
            capacities[l],
            w_ctx=w_ctx,
            decay_lambda=lrfu_lambda,
        )
        total_hits += h
        total_misses += m
    total = total_hits + total_misses
    return {
        "hits": total_hits,
        "misses": total_misses,
        "hit_rate_pct": round(100.0 * total_hits / max(1, total), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qnow Phase 3 Task 2: Train horizontal reuse/eviction head & validate in cache_sim"
    )
    parser.add_argument("--trace-dir", type=Path, default=Path("artifacts/traces/v1_dense"))
    parser.add_argument(
        "--phase2-cache-json",
        type=Path,
        default=Path("artifacts/phase2_cache_sim.json"),
        help="Phase 2 cache_sim JSON containing non-uniform per-layer slot tables",
    )
    parser.add_argument("--bottleneck", type=int, default=32, help="MLP bottleneck width (default: 32 => ~5.7 MiB)")
    parser.add_argument("--ema-beta", type=float, default=0.90, help="EMA decay factor for h_L (default: 0.90)")
    parser.add_argument("--epochs", type=int, default=6, help="Training epochs per layer (default: 6)")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size (default: 256)")
    parser.add_argument("--lr", type=float, default=3e-3, help="Peak AdamW learning rate (default: 3e-3)")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW weight decay (default: 1e-2)")
    parser.add_argument("--layer-group", type=int, default=8, help="Layers loaded per disk pass (default: 8)")
    parser.add_argument("--budgets", type=str, default="1.5,3.0,6.0,8.0,10.0")
    parser.add_argument("--lrfu-lambda", type=float, default=0.01)
    parser.add_argument("--w-grid", type=str, default="0.2,0.4,0.6,0.8,1.0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/predictors"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    budgets = [float(x) for x in args.budgets.split(",") if x.strip()]
    w_grid = [float(x) for x in args.w_grid.split(",") if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load Phase 2 non-uniform per-layer slot allocations if present
    non_uniform_map: dict[float, list[int]] = {}
    if args.phase2_cache_json.exists():
        p2 = json.loads(args.phase2_cache_json.read_text(encoding="utf-8"))
        for item in p2.get("non_uniform_allocation", []):
            non_uniform_map[float(item["budget_gib"])] = [int(x) for x in item["non_uniform_slots"]]

    import mlx.core as mx

    print("=" * 84)
    print(f"Training Horizontal Reuse / Eviction Heads (40 layers, bottleneck={args.bottleneck}, ema_beta={args.ema_beta})")
    print("=" * 84)

    all_params: dict[int, dict[str, np.ndarray]] = {}
    val_losses: dict[str, float] = {}

    for g_start in range(0, NUM_LAYERS, args.layer_group):
        g_end = min(NUM_LAYERS, g_start + args.layer_group)
        l_list = list(range(g_start, g_end))

        tr_ema, tr_y, _, tr_doms, tr_lens = load_ema_and_targets_for_group(
            args.trace_dir, "train", l_list, ema_beta=args.ema_beta, compute_targets=True
        )
        va_ema, va_y, _, _, _ = load_ema_and_targets_for_group(
            args.trace_dir, "val", l_list, ema_beta=args.ema_beta, compute_targets=True
        )
        assert tr_y is not None and va_y is not None

        for l in l_list:
            lt0 = time.perf_counter()
            params, v_bce = train_single_eviction_layer(
                layer_idx=l,
                ema_train_f16=tr_ema[l],
                y_train=tr_y[l],
                train_domains=tr_doms,
                train_lens=tr_lens,
                ema_val_f16=va_ema[l],
                y_val=va_y[l],
                bottleneck=args.bottleneck,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                seed=args.seed,
            )
            all_params[l] = params
            val_losses[str(l)] = round(v_bce, 4)
            print(f"  L{l:02d} ({time.perf_counter()-lt0:4.1f}s) | best val BCE = {v_bce:.4f}")

        del tr_ema, tr_y, va_ema, va_y
        mx.clear_cache()
        gc.collect()

    # Save compact fp16 weights
    flat_save: dict[str, np.ndarray] = {}
    for l, pdict in all_params.items():
        for k, arr in pdict.items():
            flat_save[f"L{l:02d}.{k}"] = arr
    weights_path = args.out_dir / "eviction_head.npz"
    np.savez(weights_path, **flat_save)
    weights_mib = weights_path.stat().st_size / MIB
    print(f"\nSaved eviction head weights -> {weights_path} ({weights_mib:.2f} MiB)")

    # ------------------------------------------------------------------
    # Tune `w_ctx` on `val` (at 3.0 GiB & 6.0 GiB, k=0)
    # ------------------------------------------------------------------
    print("\nTuning fusion weight w_ctx on `val` split...")
    val_seqs, val_p_ctx = compute_all_p_ctx_for_split(
        args.trace_dir, "val", all_params, ema_beta=args.ema_beta
    )
    val_steps_k0, _, _ = build_layer_step_unions(val_seqs, k=0)

    best_w = 0.5
    best_val_hr = -1.0
    w_grid_results: dict[str, dict[str, float]] = {}
    tune_budgets = [b for b in (3.0, 6.0) if b in budgets] or [budgets[len(budgets) // 2]]
    for w in w_grid:
        hrs = []
        w_grid_results[str(w)] = {}
        for b in tune_budgets:
            cap = budget_gib_to_slots_per_layer(b)
            res = eval_learned_all_layers(
                val_steps_k0, val_p_ctx, [cap] * NUM_LAYERS, w_ctx=w, lrfu_lambda=args.lrfu_lambda
            )
            hrs.append(res["hit_rate_pct"])
            w_grid_results[str(w)][f"{b}G"] = res["hit_rate_pct"]
        avg_hr = sum(hrs) / len(hrs)
        mark = ""
        if avg_hr > best_val_hr:
            best_val_hr = avg_hr
            best_w = w
            mark = " <-- best"
        print(f"  w_ctx={w:.2f} -> " + " | ".join(f"{b}G={h:.2f}%" for b, h in zip(tune_budgets, hrs)) + mark)

    # ------------------------------------------------------------------
    # Validate on Held-Out `test` Split (k=0 & MTP k=4, Uniform & Non-Uniform)
    # ------------------------------------------------------------------
    print(f"\nValidating on held-out `test` split (w_ctx={best_w:.2f}, lrfu_lambda={args.lrfu_lambda:g}):")
    test_seqs, test_p_ctx_k0 = compute_all_p_ctx_for_split(
        args.trace_dir, "test", all_params, ema_beta=args.ema_beta
    )

    test_results: list[dict[str, Any]] = []
    for k in (0, 4):
        l_steps, _, n_acc = build_layer_step_unions(test_seqs, k=k, alpha=0.7, seed=42)
        p_steps = build_step_p_ctx(test_seqs, test_p_ctx_k0, k=k, alpha=0.7, seed=42)

        print(f"\n--- Held-Out `test` (k={k}) ---")
        print(
            f"{'Budget':>7} | {'LRFU(uni)':>9} {'S3(uni)':>8} {'LRFU(non)':>9} | "
            f"{'Learn(uni)':>10} {'Learn(non)':>10} {'Gain vs LRFU(non)':>17} | {'OPT(uni)':>8}"
        )
        print("-" * 92)

        for b in budgets:
            cap = budget_gib_to_slots_per_layer(b)
            uni_caps = [cap] * NUM_LAYERS
            non_caps = non_uniform_map.get(b, uni_caps)

            r_lrfu_u = run_policy_all_layers(l_steps, uni_caps, "lrfu", lrfu_lambda=args.lrfu_lambda)
            r_s3_u = run_policy_all_layers(l_steps, uni_caps, "s3fifo")
            r_lrfu_n = run_policy_all_layers(l_steps, non_caps, "lrfu", lrfu_lambda=args.lrfu_lambda)
            r_opt_u = run_policy_all_layers(l_steps, uni_caps, "opt")

            r_lrn_u = eval_learned_all_layers(
                l_steps, p_steps, uni_caps, w_ctx=best_w, lrfu_lambda=args.lrfu_lambda
            )
            r_lrn_n = eval_learned_all_layers(
                l_steps, p_steps, non_caps, w_ctx=best_w, lrfu_lambda=args.lrfu_lambda
            )

            gain_non = r_lrn_n["hit_rate_pct"] - r_lrfu_n["hit_rate_pct"]
            lrfu_n_mib = (r_lrfu_n["misses"] * EXPERT_MIB) / max(1, n_acc)
            lrn_n_mib = (r_lrn_n["misses"] * EXPERT_MIB) / max(1, n_acc)

            print(
                f"{b:6.1f}G | {r_lrfu_u['hit_rate_pct']:8.2f}% {r_s3_u['hit_rate_pct']:7.2f}% "
                f"{r_lrfu_n['hit_rate_pct']:8.2f}% | "
                f"{r_lrn_u['hit_rate_pct']:9.2f}% {r_lrn_n['hit_rate_pct']:9.2f}% "
                f"{gain_non:+6.2f}% ({lrfu_n_mib:5.1f}->{lrn_n_mib:5.1f}) | "
                f"{r_opt_u['hit_rate_pct']:7.2f}%"
            )
            test_results.append({
                "k": k,
                "budget_gib": b,
                "lrfu_uniform_hit_pct": r_lrfu_u["hit_rate_pct"],
                "s3fifo_uniform_hit_pct": r_s3_u["hit_rate_pct"],
                "lrfu_non_uniform_hit_pct": r_lrfu_n["hit_rate_pct"],
                "learned_uniform_hit_pct": r_lrn_u["hit_rate_pct"],
                "learned_non_uniform_hit_pct": r_lrn_n["hit_rate_pct"],
                "delta_vs_lrfu_non_uniform_pct": round(gain_non, 2),
                "lrfu_non_uniform_mib_per_tok": round(lrfu_n_mib, 2),
                "learned_non_uniform_mib_per_tok": round(lrn_n_mib, 2),
                "opt_uniform_hit_pct": r_opt_u["hit_rate_pct"],
            })

    elapsed = time.perf_counter() - t0
    out_json = args.out_dir / "phase3_eviction.json"
    payload = {
        "bottleneck": args.bottleneck,
        "ema_beta": args.ema_beta,
        "epochs": args.epochs,
        "weights_path": str(weights_path),
        "weights_mib": round(weights_mib, 2),
        "best_w_ctx": best_w,
        "w_grid_val": w_grid_results,
        "val_bce_per_layer": val_losses,
        "test_results": test_results,
        "elapsed_seconds": round(elapsed, 2),
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {elapsed:.1f}s. Saved results -> {out_json}")


if __name__ == "__main__":
    main()
