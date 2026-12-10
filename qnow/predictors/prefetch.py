#!/usr/bin/env python3
"""Phase 3 Task 1 — Goal #1: Vertical Prefetch Predictor (`qnow/predictors/prefetch.py`).

Trains tiny per-layer residual bottleneck MLPs in MLX:
    z_hat_{L+d} = alpha_L * (h_L @ W_{L+d}^T) + MLP_L(h_L)
where MLP_L is `2048 -> bottleneck (128) -> LayerNorm -> SiLU -> 256`
(~0.56 MiB/layer in fp16 => ~22 MiB total across 39 layers).

Training objective (per layer L -> L+d):
    loss = KL(softmax(z_teacher / T) || softmax(z_hat / T))
         + bce_weight * WeightedBCE(z_hat, multi_hot(top_8_{L+d}))
using domain-balanced sampling on `train`, early-stopping / best-checkpoint
selection on `val`, and final evaluation on held-out `test` (T=1 and MTP T=k+1)
directly against Phase 2's zero-shot router baseline.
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

from qnow.sim.prefetch_sim import batch_recall_mtp, batch_recall_t1, top_m_indices
from qnow.trace import dequantize_hidden_int8_np, iter_trace_shards

NUM_LAYERS = 40
NUM_EXPERTS = 256
HIDDEN_DIM = 2048
TOP_K = 8
MIB = 1024**2


def build_prefetch_mlp(hidden_dim: int = HIDDEN_DIM, bottleneck: int = 128, num_experts: int = NUM_EXPERTS):
    """Instantiate a single-layer residual bottleneck PrefetchMLP in MLX."""
    import mlx.core as mx
    import mlx.nn as nn

    class PrefetchMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(hidden_dim, bottleneck, bias=True)
            self.ln = nn.LayerNorm(bottleneck)
            self.fc2 = nn.Linear(bottleneck, num_experts, bias=True)
            # Start near zero so epoch 0 preserves zero-shot router reuse
            self.fc2.weight = self.fc2.weight * 0.05
            self.fc2.bias = mx.zeros((num_experts,), dtype=mx.float32)
            self.alpha = mx.array([1.0], dtype=mx.float32)

        def __call__(self, x: mx.array, w_target: mx.array) -> mx.array:
            zs = (x @ w_target.T) * self.alpha
            h = nn.silu(self.ln(self.fc1(x)))
            return zs + self.fc2(h)

    return PrefetchMLP()


def count_model_params(model: Any) -> int:
    from mlx.utils import tree_flatten

    return sum(int(v.size) for _, v in tree_flatten(model.parameters()))


def load_layer_group_split(
    trace_dir: Path,
    split: str,
    layer_indices: list[int],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], list[str], list[int]]:
    """Stream shards for `split` and extract ONLY `layer_indices` into compact int8 arrays.

    Returns:
        `(h_int8_by_l, h_scale_by_l, top8_by_l, domains_per_seq, seq_lengths)`
    """
    h_q_lists: dict[int, list[np.ndarray]] = {l: [] for l in layer_indices}
    h_s_lists: dict[int, list[np.ndarray]] = {l: [] for l in layer_indices}
    ids_lists: dict[int, list[np.ndarray]] = {l: [] for l in layer_indices}
    domains: list[str] = []
    seq_lens: list[int] = []

    for entry, routing, hidden in iter_trace_shards(trace_dir, split=split, load_hidden=True):
        if hidden is None:
            continue
        h_pos = hidden["hidden_positions"]
        ids = routing["top_k_ids"][h_pos]  # (M, 40, 8)
        hq = hidden["hidden_int8"]  # (M, 40, 2048)
        hs = hidden["hidden_scales"]  # (M, 40)
        M = int(ids.shape[0])
        if M == 0:
            continue
        domains.append(entry["domain"])
        seq_lens.append(M)
        for l in layer_indices:
            h_q_lists[l].append(hq[:, l, :].copy())
            h_s_lists[l].append(hs[:, l].copy())
            ids_lists[l].append(ids[:, l, :].copy())

    h_q = {l: np.concatenate(h_q_lists[l], axis=0) for l in layer_indices}
    h_s = {l: np.concatenate(h_s_lists[l], axis=0) for l in layer_indices}
    top8 = {l: np.concatenate(ids_lists[l], axis=0) for l in layer_indices}
    return h_q, h_s, top8, domains, seq_lens


def build_domain_balanced_indices(
    domains: list[str],
    seq_lens: list[int],
    *,
    num_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample `num_samples` token indices with domain-balanced weights (35/25/20/20)."""
    target_weights = {
        "code": 0.35,
        "tech_chat": 0.25,
        "math_think": 0.20,
        "long_prose": 0.20,
    }
    dom_indices: dict[str, list[np.ndarray]] = defaultdict(list)
    offset = 0
    for dom, length in zip(domains, seq_lens):
        dom_indices[dom].append(np.arange(offset, offset + length, dtype=np.int32))
        offset += length

    pools = {dom: np.concatenate(arrs) for dom, arrs in dom_indices.items() if arrs}
    present = sorted(pools.keys())
    w_sum = sum(target_weights.get(d, 1.0 / len(present)) for d in present)
    chunks = []
    for d in present:
        frac = target_weights.get(d, 1.0 / len(present)) / w_sum
        k = max(1, int(round(num_samples * frac)))
        pool = pools[d]
        replace = k > len(pool)
        chunks.append(rng.choice(pool, size=k, replace=replace))
    out = np.concatenate(chunks)
    rng.shuffle(out)
    return out[:num_samples]


def train_single_layer(
    *,
    src_l: int,
    tgt_l: int,
    x_train_q: np.ndarray,
    x_train_s: np.ndarray,
    y_train_q: np.ndarray,
    y_train_s: np.ndarray,
    y_train_ids: np.ndarray,
    train_domains: list[str],
    train_lens: list[int],
    x_val_q: np.ndarray,
    x_val_s: np.ndarray,
    y_val_ids: np.ndarray,
    w_tgt_np: np.ndarray,
    bottleneck: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    kl_temp: float,
    bce_weight: float,
    pos_weight: float,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Train one `PrefetchMLP` for `src_l -> tgt_l` and return best fp16 weights + val metrics."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    mx.random.seed(seed + src_l)
    rng = np.random.default_rng(seed + src_l)

    model = build_prefetch_mlp(HIDDEN_DIM, bottleneck, NUM_EXPERTS)
    w_tgt_mx = mx.array(w_tgt_np, dtype=mx.float32)  # (256, 2048)

    # Pre-dequantize validation set (small: ~10.5k x 2048 fp32 = 82 MiB)
    x_val_f32 = dequantize_hidden_int8_np(x_val_q, x_val_s)

    def eval_val_recall(m: Any) -> tuple[float, float]:
        preds = []
        for s0 in range(0, len(x_val_f32), 1024):
            xb = mx.array(x_val_f32[s0 : s0 + 1024], dtype=mx.float32)
            zb = m(xb, w_tgt_mx)
            mx.eval(zb)
            preds.append(np.asarray(zb, dtype=np.float32))
        logits_all = np.concatenate(preds, axis=0)
        top12 = top_m_indices(logits_all, 12)
        rec = batch_recall_t1(top12, y_val_ids, [8, 12])
        return rec[8], rec[12]

    # Zero-shot baseline on val
    zs_r8, zs_r12 = eval_val_recall(model)

    steps_per_epoch = max(1, len(x_train_q) // batch_size)
    total_steps = epochs * steps_per_epoch
    lr_sched = optim.cosine_decay(lr, total_steps, lr * 0.05)
    optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=weight_decay)

    inv_t = 1.0 / kl_temp
    t_sq = kl_temp * kl_temp

    def loss_fn(m: Any, xb: mx.array, yb_teacher_logits: mx.array, yb_multihot: mx.array) -> mx.array:
        pred_logits = m(xb, w_tgt_mx)
        # 1. KL divergence against full 256-dim teacher router distribution
        p_teacher = mx.softmax(yb_teacher_logits * inv_t, axis=-1)
        log_p_teacher = mx.log(mx.maximum(p_teacher, 1e-8))
        log_p_pred = nn.log_softmax(pred_logits * inv_t, axis=-1)
        kl = mx.mean(mx.sum(p_teacher * (log_p_teacher - log_p_pred), axis=-1)) * t_sq

        # 2. Weighted binary cross-entropy on ground-truth top-8 multi-hot
        # Stable BCE: max(z, 0) - z * y + log(1 + exp(-|z|))
        bce_raw = mx.maximum(pred_logits, 0.0) - pred_logits * yb_multihot + mx.logaddexp(
            mx.array(0.0, dtype=mx.float32), -mx.abs(pred_logits)
        )
        weights = 1.0 + (pos_weight - 1.0) * yb_multihot
        bce = mx.mean(bce_raw * weights)
        return kl + bce_weight * bce

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    best_r8 = zs_r8
    best_r12 = zs_r12
    best_params: dict[str, np.ndarray] = {
        k: np.asarray(v.astype(mx.float16), dtype=np.float16)
        for k, v in tree_flatten(model.parameters())
    }

    n_train = len(x_train_q)
    for ep in range(epochs):
        order = build_domain_balanced_indices(
            train_domains, train_lens, num_samples=n_train, rng=rng
        )
        for s0 in range(0, n_train - batch_size + 1, batch_size):
            bidx = order[s0 : s0 + batch_size]
            xb_np = dequantize_hidden_int8_np(x_train_q[bidx], x_train_s[bidx])
            yb_h_np = dequantize_hidden_int8_np(y_train_q[bidx], y_train_s[bidx])
            yb_ids = y_train_ids[bidx]

            # Build multi-hot target (B, 256)
            mh = np.zeros((batch_size, NUM_EXPERTS), dtype=np.float32)
            mh[np.arange(batch_size)[:, None], yb_ids] = 1.0

            xb_mx = mx.array(xb_np, dtype=mx.float32)
            yb_h_mx = mx.array(yb_h_np, dtype=mx.float32)
            yb_teacher_logits = yb_h_mx @ w_tgt_mx.T
            yb_mh_mx = mx.array(mh, dtype=mx.float32)

            loss, grads = loss_and_grad(model, xb_mx, yb_teacher_logits, yb_mh_mx)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)

        val_r8, val_r12 = eval_val_recall(model)
        if val_r8 > best_r8:
            best_r8 = val_r8
            best_r12 = val_r12
            mx.eval(model.parameters())
            best_params = {
                k: np.asarray(v.astype(mx.float16), dtype=np.float16)
                for k, v in tree_flatten(model.parameters())
            }

    return best_params, {
        "val_zs_r8": round(100.0 * zs_r8, 2),
        "val_mlp_r8": round(100.0 * best_r8, 2),
        "val_zs_r12": round(100.0 * zs_r12, 2),
        "val_mlp_r12": round(100.0 * best_r12, 2),
    }


def forward_saved_layer_np(
    x_f32: np.ndarray,
    w_tgt_f32: np.ndarray,
    params: dict[str, np.ndarray],
) -> np.ndarray:
    """Fast pure-NumPy inference for a saved fp16 PrefetchMLP layer."""
    fc1_w = params["fc1.weight"].astype(np.float32)
    fc1_b = params["fc1.bias"].astype(np.float32)
    ln_w = params["ln.weight"].astype(np.float32)
    ln_b = params["ln.bias"].astype(np.float32)
    fc2_w = params["fc2.weight"].astype(np.float32)
    fc2_b = params["fc2.bias"].astype(np.float32)
    alpha = float(params["alpha"].astype(np.float32).ravel()[0])

    h = x_f32 @ fc1_w.T + fc1_b
    mean = h.mean(axis=-1, keepdims=True)
    var = ((h - mean) ** 2).mean(axis=-1, keepdims=True)
    h = ((h - mean) / np.sqrt(var + 1e-5)) * ln_w + ln_b
    # SiLU: h * sigmoid(h)
    h = h / (1.0 + np.exp(-np.clip(h, -40.0, 40.0)))
    delta = h @ fc2_w.T + fc2_b
    return (x_f32 @ w_tgt_f32.T) * alpha + delta


def evaluate_on_test(
    trace_dir: Path,
    W: np.ndarray,
    all_params: dict[int, dict[str, np.ndarray]],
    *,
    depth: int,
    ms: list[int],
    mtp_ks: list[int],
) -> dict[str, Any]:
    """Evaluate trained per-layer PrefetchMLPs vs zero-shot on held-out `test`."""
    max_m = max(ms)
    t1_mlp: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    t1_zs: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    t1_dom_mlp: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
    t1_dom_zs: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
    per_layer_mlp: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    per_layer_zs: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    mtp_mlp: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    mtp_zs: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])

    domains_seen: set[str] = set()
    for entry, routing, hidden in iter_trace_shards(trace_dir, split="test", load_hidden=True):
        if hidden is None:
            continue
        dom = entry["domain"]
        domains_seen.add(dom)
        h_pos = hidden["hidden_positions"]
        ids = routing["top_k_ids"][h_pos]
        hq = hidden["hidden_int8"]
        hs = hidden["hidden_scales"]
        M = int(ids.shape[0])
        is_dense = bool(M > 1 and np.all(np.diff(h_pos) == 1))

        for src_l in range(NUM_LAYERS - depth):
            tgt_l = src_l + depth
            x_f32 = dequantize_hidden_int8_np(hq[:, src_l], hs[:, src_l])
            true_d = ids[:, tgt_l]

            logits_zs = x_f32 @ W[tgt_l].T
            logits_mlp = forward_saved_layer_np(x_f32, W[tgt_l], all_params[src_l])

            pred_zs = top_m_indices(logits_zs, max_m)
            pred_mlp = top_m_indices(logits_mlp, max_m)

            r_zs = batch_recall_t1(pred_zs, true_d, ms)
            r_mlp = batch_recall_t1(pred_mlp, true_d, ms)

            for m in ms:
                t1_zs[m][0] += r_zs[m] * M
                t1_zs[m][1] += M
                t1_mlp[m][0] += r_mlp[m] * M
                t1_mlp[m][1] += M
                t1_dom_zs[(dom, m)][0] += r_zs[m] * M
                t1_dom_zs[(dom, m)][1] += M
                t1_dom_mlp[(dom, m)][0] += r_mlp[m] * M
                t1_dom_mlp[(dom, m)][1] += M
            if 8 in ms:
                per_layer_zs[tgt_l][0] += r_zs[8] * M
                per_layer_zs[tgt_l][1] += M
                per_layer_mlp[tgt_l][0] += r_mlp[8] * M
                per_layer_mlp[tgt_l][1] += M

            if is_dense:
                for k in mtp_ks:
                    bt = k + 1
                    n_win = M // bt
                    if n_win == 0:
                        continue
                    mz = batch_recall_mtp(pred_zs, true_d, batch_t=bt, ms=ms)
                    mm = batch_recall_mtp(pred_mlp, true_d, batch_t=bt, ms=ms)
                    for m in ms:
                        for acc, tup in ((mtp_zs[(k, m)], mz[m]), (mtp_mlp[(k, m)], mm[m])):
                            acc[0] += tup[0]
                            acc[1] += tup[1]
                            acc[2] += tup[2]
                            acc[3] += n_win

    domains = sorted(domains_seen)
    t1_out: dict[str, Any] = {}
    for m in ms:
        zs_ov = 100.0 * t1_zs[m][0] / max(1.0, t1_zs[m][1])
        mlp_ov = 100.0 * t1_mlp[m][0] / max(1.0, t1_mlp[m][1])
        zs_mac = sum(
            100.0 * t1_dom_zs[(d, m)][0] / max(1.0, t1_dom_zs[(d, m)][1]) for d in domains
        ) / max(1, len(domains))
        mlp_mac = sum(
            100.0 * t1_dom_mlp[(d, m)][0] / max(1.0, t1_dom_mlp[(d, m)][1]) for d in domains
        ) / max(1, len(domains))
        t1_out[f"m={m}"] = {
            "zs_overall_pct": round(zs_ov, 2),
            "mlp_overall_pct": round(mlp_ov, 2),
            "delta_overall_pct": round(mlp_ov - zs_ov, 2),
            "zs_macro_pct": round(zs_mac, 2),
            "mlp_macro_pct": round(mlp_mac, 2),
            "delta_macro_pct": round(mlp_mac - zs_mac, 2),
            "by_domain_mlp": {
                d: round(100.0 * t1_dom_mlp[(d, m)][0] / max(1.0, t1_dom_mlp[(d, m)][1]), 2)
                for d in domains
            },
            "by_domain_zs": {
                d: round(100.0 * t1_dom_zs[(d, m)][0] / max(1.0, t1_dom_zs[(d, m)][1]), 2)
                for d in domains
            },
        }

    mtp_out: list[dict[str, Any]] = []
    for k in mtp_ks:
        row: dict[str, Any] = {"k": k, "T": k + 1, "metrics": {}}
        for m in [x for x in (8, 10, 12) if x in ms]:
            z_sh, z_st, _, _ = mtp_zs[(k, m)]
            m_sh, m_st, m_sp, m_nw = mtp_mlp[(k, m)]
            z_rec = 100.0 * z_sh / max(1.0, z_st)
            m_rec = 100.0 * m_sh / max(1.0, m_st)
            row["metrics"][f"m={m}"] = {
                "zs_union_recall_pct": round(z_rec, 2),
                "mlp_union_recall_pct": round(m_rec, 2),
                "delta_pct": round(m_rec - z_rec, 2),
                "avg_pred_union": round(m_sp / max(1.0, m_nw), 2),
            }
        mtp_out.append(row)

    per_layer_out = {
        str(tgt_l): {
            "zs_r8": round(100.0 * per_layer_zs[tgt_l][0] / max(1.0, per_layer_zs[tgt_l][1]), 2),
            "mlp_r8": round(100.0 * per_layer_mlp[tgt_l][0] / max(1.0, per_layer_mlp[tgt_l][1]), 2),
        }
        for tgt_l in range(depth, NUM_LAYERS)
    }

    return {
        "t1_test": t1_out,
        "mtp_test": mtp_out,
        "per_layer_r8": per_layer_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qnow Phase 3 Task 1: Train per-layer vertical prefetch MLPs in MLX"
    )
    parser.add_argument("--trace-dir", type=Path, default=Path("artifacts/traces/v1_dense"))
    parser.add_argument("--depths", type=str, default="1,2", help="Lookahead depths to train (default: 1,2)")
    parser.add_argument("--bottleneck", type=int, default=128, help="MLP bottleneck width (default: 128)")
    parser.add_argument("--epochs", type=int, default=6, help="Training epochs per layer (default: 6)")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size (default: 256)")
    parser.add_argument("--lr", type=float, default=3e-3, help="Peak AdamW learning rate (default: 3e-3)")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW weight decay (default: 1e-2)")
    parser.add_argument("--kl-temp", type=float, default=1.5, help="KL distillation temperature (default: 1.5)")
    parser.add_argument("--bce-weight", type=float, default=2.0, help="Weight on top-8 BCE loss (default: 2.0)")
    parser.add_argument("--pos-weight", type=float, default=6.0, help="Positive class weight in BCE (default: 6.0)")
    parser.add_argument("--layer-group", type=int, default=8, help="Layers loaded per disk pass (default: 8)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/predictors"))
    args = parser.parse_args()

    depths = [int(x) for x in args.depths.split(",") if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.trace_dir / "router_weights.npz") as rw_npz:
        W = rw_npz["weights"].astype(np.float32)  # (40, 256, 2048)

    import mlx.core as mx

    for d in depths:
        t0 = time.perf_counter()
        print("=" * 84)
        print(f"Training Vertical Prefetch MLPs — Lookahead d={d} (bottleneck={args.bottleneck}, epochs={args.epochs})")
        print("=" * 84)

        all_params: dict[int, dict[str, np.ndarray]] = {}
        val_summary: dict[str, Any] = {}
        n_src = NUM_LAYERS - d

        # Stream in groups of `--layer-group` source layers to keep RAM < 2.5 GiB
        for g_start in range(0, n_src, args.layer_group):
            g_end = min(n_src, g_start + args.layer_group)
            src_list = list(range(g_start, g_end))
            needed_layers = sorted(set(src_list) | {l + d for l in src_list})

            tr_q, tr_s, tr_ids, tr_doms, tr_lens = load_layer_group_split(
                args.trace_dir, "train", needed_layers
            )
            va_q, va_s, va_ids, _, _ = load_layer_group_split(
                args.trace_dir, "val", needed_layers
            )

            for src_l in src_list:
                tgt_l = src_l + d
                lt0 = time.perf_counter()
                params, v_metrics = train_single_layer(
                    src_l=src_l,
                    tgt_l=tgt_l,
                    x_train_q=tr_q[src_l],
                    x_train_s=tr_s[src_l],
                    y_train_q=tr_q[tgt_l],
                    y_train_s=tr_s[tgt_l],
                    y_train_ids=tr_ids[tgt_l],
                    train_domains=tr_doms,
                    train_lens=tr_lens,
                    x_val_q=va_q[src_l],
                    x_val_s=va_s[src_l],
                    y_val_ids=va_ids[tgt_l],
                    w_tgt_np=W[tgt_l],
                    bottleneck=args.bottleneck,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    kl_temp=args.kl_temp,
                    bce_weight=args.bce_weight,
                    pos_weight=args.pos_weight,
                    seed=args.seed,
                )
                all_params[src_l] = params
                val_summary[str(tgt_l)] = v_metrics
                print(
                    f"  L{src_l:02d}->L{tgt_l:02d} ({time.perf_counter()-lt0:4.1f}s) | "
                    f"val R@8: {v_metrics['val_zs_r8']:5.2f}% -> {v_metrics['val_mlp_r8']:5.2f}% "
                    f"({v_metrics['val_mlp_r8'] - v_metrics['val_zs_r8']:+5.2f}%) | "
                    f"R@12: {v_metrics['val_zs_r12']:5.2f}% -> {v_metrics['val_mlp_r12']:5.2f}%"
                )

            del tr_q, tr_s, tr_ids, va_q, va_s, va_ids
            mx.clear_cache()
            gc.collect()

        # Save all fp16 weights into a single compact .npz
        flat_save: dict[str, np.ndarray] = {}
        for src_l, pdict in all_params.items():
            for k, arr in pdict.items():
                flat_save[f"L{src_l:02d}.{k}"] = arr
        weights_path = args.out_dir / f"prefetch_d{d}.npz"
        np.savez(weights_path, **flat_save)
        weights_mib = weights_path.stat().st_size / MIB

        # Evaluate on held-out test split
        print(f"\nEvaluating d={d} on held-out `test` split (weights={weights_mib:.2f} MiB)...")
        test_res = evaluate_on_test(
            args.trace_dir,
            W,
            all_params,
            depth=d,
            ms=[8, 10, 12, 16],
            mtp_ks=[2, 3, 4],
        )

        print(f"\n--- Held-Out `test` Results (d={d}) ---")
        for m in (8, 10, 12, 16):
            r = test_res["t1_test"][f"m={m}"]
            print(
                f"  T=1 R@{m:<2}: zero-shot={r['zs_overall_pct']:5.2f}% -> "
                f"MLP={r['mlp_overall_pct']:5.2f}% ({r['delta_overall_pct']:+5.2f}%) | "
                f"macro: {r['zs_macro_pct']:5.2f}% -> {r['mlp_macro_pct']:5.2f}% ({r['delta_macro_pct']:+5.2f}%)"
            )
        for row in test_res["mtp_test"]:
            m8 = row["metrics"]["m=8"]
            m12 = row["metrics"]["m=12"]
            print(
                f"  MTP k={row['k']} (T={row['T']}): "
                f"R@8 {m8['zs_union_recall_pct']:5.2f}% -> {m8['mlp_union_recall_pct']:5.2f}% ({m8['delta_pct']:+5.2f}%) | "
                f"R@12 {m12['zs_union_recall_pct']:5.2f}% -> {m12['mlp_union_recall_pct']:5.2f}% ({m12['delta_pct']:+5.2f}%)"
            )

        elapsed = time.perf_counter() - t0
        out_json = args.out_dir / f"phase3_prefetch_d{d}.json"
        payload = {
            "depth": d,
            "bottleneck": args.bottleneck,
            "epochs": args.epochs,
            "weights_path": str(weights_path),
            "weights_mib": round(weights_mib, 2),
            "val_per_layer": val_summary,
            "test_results": test_res,
            "elapsed_seconds": round(elapsed, 2),
        }
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved weights -> {weights_path} ({weights_mib:.2f} MiB) & metrics -> {out_json} ({elapsed:.1f}s)\n")


if __name__ == "__main__":
    main()
