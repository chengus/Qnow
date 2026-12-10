#!/usr/bin/env python3
"""Phase 2 Task 3 — Offline Zero-Shot Prefetch Simulator.

Evaluates zero-shot router reuse (`W_{L+d} @ h_L`) on held-out trace shards
from `artifacts/traces/v1_dense` without loading the 2.82 GiB model backbone:
  - Lookahead depths: d = 1, 2, 3 (plus d = 0 int8 fidelity sanity check)
  - Speculative fetch counts: m = 8, 10, 12 (and optional 16)
  - Single-token decode (T = 1) AND MTP mini-batches (T = k + 1 for k = 2, 3, 4)
  - Overall, macro-averaged across domains, per-domain, and per-layer recall

Sets the exact baseline targets for Phase 3 Goal #1 (`qnow/predictors/prefetch.py`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from qnow.trace import dequantize_hidden_int8_np, iter_trace_shards

NUM_LAYERS = 40
NUM_EXPERTS = 256
TOP_K = 8


def top_m_indices(logits: np.ndarray, max_m: int) -> np.ndarray:
    """Return top `max_m` indices sorted descending per row for `(T, E)` logits."""
    part = np.argpartition(-logits, max_m - 1, axis=-1)[:, :max_m]
    vals = np.take_along_axis(logits, part, axis=-1)
    order = np.argsort(-vals, axis=-1)
    return np.take_along_axis(part, order, axis=-1).astype(np.uint8)


def batch_recall_t1(pred_top_max: np.ndarray, true_top8: np.ndarray, ms: list[int]) -> dict[int, float]:
    """Compute mean single-token Recall@m over `(T, max_m)` vs `(T, 8)`."""
    T = true_top8.shape[0]
    true_mask = np.zeros((T, NUM_EXPERTS), dtype=np.bool_)
    row_idx = np.arange(T)[:, None]
    true_mask[row_idx, true_top8] = True

    out: dict[int, float] = {}
    for m in ms:
        hits = true_mask[row_idx, pred_top_max[:, :m]].sum(axis=-1)
        out[m] = float(hits.mean() / TOP_K)
    return out


def batch_recall_mtp(
    pred_top_max: np.ndarray,
    true_top8: np.ndarray,
    *,
    batch_t: int,
    ms: list[int],
) -> dict[int, tuple[float, float, float]]:
    """Compute MTP mini-batch union Recall@m, avg |U_true|, and avg |U_pred|.

    Groups consecutive tokens into non-overlapping windows of length `batch_t = k + 1`.
    Returns `{m: (sum_hits, sum_true_union, sum_pred_union)}` over all windows.
    """
    T = true_top8.shape[0]
    n_win = T // batch_t
    if n_win == 0:
        return {m: (0.0, 0.0, 0.0) for m in ms}

    usable = n_win * batch_t
    true_w = true_top8[:usable].reshape(n_win, batch_t * TOP_K)
    win_idx = np.arange(n_win)[:, None]

    true_mask = np.zeros((n_win, NUM_EXPERTS), dtype=np.bool_)
    true_mask[win_idx, true_w] = True
    true_sizes = true_mask.sum(axis=-1).astype(np.float64)
    sum_true = float(true_sizes.sum())

    res: dict[int, tuple[float, float, float]] = {}
    for m in ms:
        pred_w = pred_top_max[:usable, :m].reshape(n_win, batch_t * m)
        pred_mask = np.zeros((n_win, NUM_EXPERTS), dtype=np.bool_)
        pred_mask[win_idx, pred_w] = True
        inter = (true_mask & pred_mask).sum(axis=-1).astype(np.float64)
        pred_sizes = pred_mask.sum(axis=-1).astype(np.float64)
        res[m] = (float(inter.sum()), sum_true, float(pred_sizes.sum()))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qnow Phase 2 Task 3: Offline zero-shot prefetch simulator (W_{L+d} @ h_L)"
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=Path("artifacts/traces/v1_dense"),
        help="Path to Phase 2 Task 1 trace directory",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test", "all"],
        help="Trace split to evaluate (default: test)",
    )
    parser.add_argument(
        "--depths",
        type=str,
        default="1,2,3",
        help="Comma-separated lookahead depths d (default: 1,2,3)",
    )
    parser.add_argument(
        "--ms",
        type=str,
        default="8,10,12,16",
        help="Comma-separated speculative fetch counts m (default: 8,10,12,16)",
    )
    parser.add_argument(
        "--mtp-k",
        type=str,
        default="2,3,4",
        help="Comma-separated MTP draft lengths k for T = k + 1 eval (default: 2,3,4)",
    )
    parser.add_argument(
        "--decode-only",
        action="store_true",
        help="Evaluate only on autoregressive decode tokens (`is_decode == 1`)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("artifacts/phase2_prefetch_sim.json"),
        help="Path to save structured JSON results",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    depths = [int(x) for x in args.depths.split(",") if x.strip()]
    ms = sorted(int(x) for x in args.ms.split(",") if x.strip())
    mtp_ks = [int(x) for x in args.mtp_k.split(",") if x.strip()]
    max_m = max(ms)
    split_arg = None if args.split == "all" else args.split

    router_path = args.trace_dir / "router_weights.npz"
    if not router_path.exists():
        raise FileNotFoundError(f"Missing {router_path}")
    with np.load(router_path) as rw_npz:
        W = rw_npz["weights"].astype(np.float32)  # (40, 256, 2048)

    # Accumulators
    # d=0 fidelity sanity check
    d0_sum = 0.0
    d0_count = 0

    # T=1: (d, m) -> [weighted_recall_sum, token_layer_count]
    t1_overall: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
    t1_by_domain: dict[tuple[str, int, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
    t1_by_layer: dict[tuple[int, int, int], list[float]] = defaultdict(lambda: [0.0, 0.0])  # (d, target_L, m)

    # MTP: (k, d, m) -> [sum_hits, sum_true_u, sum_pred_u, num_win_layers]
    mtp_acc: dict[tuple[int, int, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])

    total_tokens = 0
    total_shards = 0
    domain_tokens: dict[str, int] = defaultdict(int)

    for entry, routing, hidden in iter_trace_shards(
        args.trace_dir,
        split=split_arg,
        decode_only=args.decode_only,
        load_hidden=True,
    ):
        if hidden is None:
            continue
        ids = routing["top_k_ids"]  # (T, 40, 8)
        h_pos = hidden["hidden_positions"]  # (M,)
        h_q = hidden["hidden_int8"]  # (M, 40, 2048)
        h_s = hidden["hidden_scales"]  # (M, 40)

        # Align routing to sampled hidden positions
        ids_h = ids[h_pos]  # (M, 40, 8)
        if args.decode_only:
            dec_mask = routing["is_decode"][h_pos] == 1
            if not np.any(dec_mask):
                continue
            ids_h = ids_h[dec_mask]
            h_q = h_q[dec_mask]
            h_s = h_s[dec_mask]
            h_pos_eff = h_pos[dec_mask]
        else:
            h_pos_eff = h_pos

        M = ids_h.shape[0]
        if M == 0:
            continue
        is_dense = bool(M > 1 and np.all(np.diff(h_pos_eff) == 1))

        dom = entry["domain"]
        total_shards += 1
        total_tokens += M
        domain_tokens[dom] += M

        for src_l in range(NUM_LAYERS):
            # Dequantize h_L once for this layer -> (M, 2048) float32
            h_l = dequantize_hidden_int8_np(h_q[:, src_l], h_s[:, src_l])

            # Self-layer d=0 sanity check
            logits_0 = h_l @ W[src_l].T
            pred_0 = top_m_indices(logits_0, TOP_K)
            r0 = batch_recall_t1(pred_0, ids_h[:, src_l], [TOP_K])[TOP_K]
            d0_sum += r0 * M
            d0_count += M

            for d in depths:
                tgt_l = src_l + d
                if tgt_l >= NUM_LAYERS:
                    continue
                logits_d = h_l @ W[tgt_l].T  # (M, 256)
                pred_d = top_m_indices(logits_d, max_m)
                true_d = ids_h[:, tgt_l]  # (M, 8)

                # T = 1 recall
                rec_map = batch_recall_t1(pred_d, true_d, ms)
                for m, r_val in rec_map.items():
                    t1_overall[(d, m)][0] += r_val * M
                    t1_overall[(d, m)][1] += M
                    t1_by_domain[(dom, d, m)][0] += r_val * M
                    t1_by_domain[(dom, d, m)][1] += M
                    t1_by_layer[(d, tgt_l, m)][0] += r_val * M
                    t1_by_layer[(d, tgt_l, m)][1] += M

                # MTP mini-batches (requires contiguous token positions)
                if is_dense:
                    for k in mtp_ks:
                        bt = k + 1
                        n_win = M // bt
                        if n_win == 0:
                            continue
                        mtp_res = batch_recall_mtp(pred_d, true_d, batch_t=bt, ms=ms)
                        for m, (sh, st, sp) in mtp_res.items():
                            acc = mtp_acc[(k, d, m)]
                            acc[0] += sh
                            acc[1] += st
                            acc[2] += sp
                            acc[3] += n_win

    elapsed = time.perf_counter() - t0
    d0_pct = 100.0 * d0_sum / max(1.0, d0_count)

    print("=" * 84)
    print("Qnow Phase 2 Task 3 — Offline Zero-Shot Prefetch Simulator (W_{L+d} @ h_L)")
    print("=" * 84)
    print(
        f"Trace dir: {args.trace_dir} | split={args.split} | decode_only={args.decode_only} | "
        f"shards={total_shards} | tokens={total_tokens:,}"
    )
    print(f"Self-layer int8 fidelity check (d=0, W_L @ h_L Recall@8): {d0_pct:.2f}%")

    # --- Table 1: T = 1 Overall & Macro-Domain Recall ---
    domains = sorted(domain_tokens.keys())
    print("\n[1] Single-Token (T = 1) Zero-Shot Router Reuse Recall@m:")
    header = f"{'Depth':>6} | " + " | ".join(f"R@{m:<2} (macro)" for m in ms)
    print(header)
    print("-" * len(header))

    t1_summary: dict[str, Any] = {}
    for d in depths:
        row_cells = []
        t1_summary[f"d={d}"] = {}
        for m in ms:
            ov = 100.0 * t1_overall[(d, m)][0] / max(1.0, t1_overall[(d, m)][1])
            dom_vals = [
                100.0 * t1_by_domain[(dom, d, m)][0] / max(1.0, t1_by_domain[(dom, d, m)][1])
                for dom in domains
                if t1_by_domain[(dom, d, m)][1] > 0
            ]
            mac = sum(dom_vals) / max(1, len(dom_vals))
            row_cells.append(f"{ov:5.2f}% ({mac:5.2f}%)")
            t1_summary[f"d={d}"][f"m={m}"] = {
                "overall_recall_pct": round(ov, 2),
                "macro_domain_recall_pct": round(mac, 2),
                "precision_pct": round(ov * TOP_K / m, 2),
                "by_domain": {
                    dom: round(
                        100.0 * t1_by_domain[(dom, d, m)][0] / max(1.0, t1_by_domain[(dom, d, m)][1]), 2
                    )
                    for dom in domains
                },
            }
        print(f"  d={d:<2} | " + " | ".join(row_cells))

    # --- Table 2: Per-Domain Recall@8 & Recall@12 at d = 1, 2, 3 ---
    print("\n[2] Per-Domain Recall@8 / Recall@12 (T = 1):")
    for dom in domains:
        parts = []
        for d in depths:
            r8 = t1_summary[f"d={d}"]["m=8"]["by_domain"][dom] if 8 in ms else 0.0
            r12 = t1_summary[f"d={d}"]["m=12"]["by_domain"][dom] if 12 in ms else 0.0
            parts.append(f"d={d}: {r8:5.2f}%/{r12:5.2f}%")
        print(f"    {dom:<12} ({domain_tokens[dom]:5,d} toks) -> " + " | ".join(parts))

    # --- Table 3: MTP Mini-Batch Recall (T = k + 1) ---
    print("\n[3] MTP Mini-Batch (T = k + 1) Zero-Shot Union Recall@m:")
    mtp_ms = [m for m in (8, 10, 12) if m in ms] or ms[:3]
    print(f"{'k (T)':>7} {'d':>3} {'Avg|U*|':>8} | " + " | ".join(f"R@{m} (Avg|Up|)" for m in mtp_ms))
    print("-" * 76)
    mtp_summary: list[dict[str, Any]] = []
    for k in mtp_ks:
        bt = k + 1
        for d in depths:
            cells = []
            avg_ut = 0.0
            entry_m: dict[str, Any] = {}
            for m in mtp_ms:
                sh, st, sp, nw = mtp_acc[(k, d, m)]
                rec = 100.0 * sh / max(1.0, st)
                avg_ut = st / max(1.0, nw)
                avg_up = sp / max(1.0, nw)
                extra_ratio = (sp - sh) / max(1.0, st)
                cells.append(f"{rec:5.2f}% ({avg_up:5.1f})")
                entry_m[f"m={m}"] = {
                    "union_recall_pct": round(rec, 2),
                    "avg_true_union": round(avg_ut, 2),
                    "avg_pred_union": round(avg_up, 2),
                    "extra_fetch_ratio": round(extra_ratio, 3),
                }
            print(f"  k={k} ({bt}) {d:2d} {avg_ut:8.2f} | " + " | ".join(cells))
            mtp_summary.append({"k": k, "T": bt, "d": d, "metrics": entry_m})

    # --- Per-layer Recall@8 summary for d=1,2,3 ---
    per_layer_r8: dict[str, list[float]] = {}
    if 8 in ms:
        for d in depths:
            vals = []
            for tgt_l in range(d, NUM_LAYERS):
                s_val, cnt = t1_by_layer[(d, tgt_l, 8)]
                vals.append(round(100.0 * s_val / max(1.0, cnt), 2))
            per_layer_r8[f"d={d}"] = vals
            print(
                f"\n[4] Per-Layer Recall@8 (d={d}): "
                f"min={min(vals):.2f}% (L{d + int(np.argmin(vals))}) | "
                f"median={float(np.median(vals)):.2f}% | "
                f"max={max(vals):.2f}% (L{d + int(np.argmax(vals))})"
            )

    payload = {
        "trace_dir": str(args.trace_dir),
        "split": args.split,
        "decode_only": args.decode_only,
        "shards": total_shards,
        "tokens": total_tokens,
        "domain_tokens": dict(domain_tokens),
        "d0_int8_fidelity_recall8_pct": round(d0_pct, 2),
        "t1_zero_shot": t1_summary,
        "mtp_zero_shot": mtp_summary,
        "per_layer_recall8_t1": per_layer_r8,
        "elapsed_seconds": round(elapsed, 2),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {elapsed:.1f}s. Saved results -> {args.json_out}")


if __name__ == "__main__":
    main()
