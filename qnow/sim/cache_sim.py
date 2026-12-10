#!/usr/bin/env python3
"""Phase 2 Task 2 — MTP-Aware Offline Expert Cache Simulator.

Replays recorded routing traces (`artifacts/traces/v1_dense`) across the full
dynamic expert-cache budget range (1.5, 3.0, 6.0, 8.0, 10.0 GiB) for both:
  - Standard decode (k = 0, T = 1 token/step)
  - Simulated MTP verification (k = 2, 3, 4 at acceptance rates 60%, 70%, 80%)

Benchmarks:
  - LRU (floor)
  - LRFU (with grid-search over decay_lambda on val)
  - S3-FIFO (Yang et al., SOSP '23)
  - Belady's OPT (clairvoyant oracle — theoretical ceiling)

Also performs:
  - Per-layer Shannon entropy & reuse analysis across all 40 layers
  - Non-uniform per-layer slot allocation (greedy marginal miss-rate reduction
    learned on `train`, evaluated on held-out `test`) vs. uniform slots.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict, deque
import heapq
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from qnow.trace import iter_trace_shards, load_trace_manifest

MIB = 1024**2
GIB = 1024**3
EXPERT_BYTES = 1_900_544  # 1.8125 MiB per routed expert (verified Phase 0)
EXPERT_MIB = EXPERT_BYTES / MIB
NUM_EXPERTS = 256
NUM_LAYERS = 40


def budget_gib_to_slots_per_layer(
    budget_gib: float,
    *,
    num_layers: int = NUM_LAYERS,
    expert_bytes: int = EXPERT_BYTES,
    min_slots: int = 8,
) -> int:
    slots = int(budget_gib * GIB) // (num_layers * expert_bytes)
    return max(min_slots, min(NUM_EXPERTS, slots))


def expected_accepted_tokens(k: int, alpha: float) -> float:
    """Analytical E[accepted] = 1 + sum_{j=1..k} alpha^j for draft length k."""
    if k <= 0:
        return 1.0
    if abs(1.0 - alpha) < 1e-9:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


# ---------------------------------------------------------------------------
# Trace Preparation (Step Unions for k=0 and MTP k=2,3,4)
# ---------------------------------------------------------------------------


def build_layer_step_unions(
    sequences: list[np.ndarray],
    *,
    k: int,
    alpha: float = 0.7,
    seed: int = 42,
) -> tuple[list[list[tuple[int, ...]]], int, int]:
    """Convert per-sequence `(T, L, 8)` arrays into per-layer step union lists.

    For k = 0: every token is 1 step (8 unique experts).
    For k > 0: each MTP step verifies `k + 1` consecutive tokens `[pos .. pos+k]`,
    accepting `1 + min(k, Geom(1 - alpha))` tokens before advancing `pos`.

    Returns:
        `(layer_steps, total_steps, total_accepted_tokens)` where
        `layer_steps[l]` is a list of tuples of unique expert IDs requested at
        each step across all sequences.
    """
    rng = np.random.default_rng(seed)
    layer_steps: list[list[tuple[int, ...]]] = [[] for _ in range(NUM_LAYERS)]
    total_steps = 0
    total_accepted = 0

    for seq in sequences:
        T = seq.shape[0]
        if k == 0:
            # Fast path: single token per step
            for l in range(NUM_LAYERS):
                arr_l = seq[:, l, :].tolist()
                layer_steps[l].extend(tuple(row) for row in arr_l)
            total_steps += T
            total_accepted += T
            continue

        # MTP path: group k + 1 tokens per verification step
        pos = 0
        step_spans: list[tuple[int, int]] = []
        while pos < T:
            end = min(T, pos + k + 1)
            step_spans.append((pos, end))
            # Draw number of accepted drafted tokens (0..k)
            acc_draft = 0
            while acc_draft < k and rng.random() < alpha:
                acc_draft += 1
            accepted = min(end - pos, 1 + acc_draft)
            total_accepted += accepted
            total_steps += 1
            pos += accepted

        for l in range(NUM_LAYERS):
            arr_l = seq[:, l, :].tolist()
            ls = layer_steps[l]
            for s0, s1 in step_spans:
                if s1 - s0 == 1:
                    ls.append(tuple(arr_l[s0]))
                else:
                    seen: dict[int, None] = {}
                    for t in range(s0, s1):
                        for eid in arr_l[t]:
                            seen[eid] = None
                    ls.append(tuple(seen.keys()))

    return layer_steps, total_steps, total_accepted


# ---------------------------------------------------------------------------
# Single-Layer Cache Simulators (LRU, LRFU, S3-FIFO, Belady's OPT)
# ---------------------------------------------------------------------------


def sim_layer_lru(steps: list[tuple[int, ...]], cap: int) -> tuple[int, int]:
    """Simulate batch-aware LRU on one layer. Returns `(hits, misses)`."""
    cache: OrderedDict[int, None] = OrderedDict()
    hits = 0
    misses = 0

    for req in steps:
        n_req = len(req)
        req_hits: list[int] = []
        req_misses: list[int] = []
        for e in req:
            if e in cache:
                req_hits.append(e)
            else:
                req_misses.append(e)
        hits += len(req_hits)
        misses += len(req_misses)

        for e in req_hits:
            cache.move_to_end(e)

        if not req_misses:
            continue

        if n_req <= cap:
            pinned = set(req)
            for e in req_misses:
                if len(cache) >= cap:
                    for victim in cache:
                        if victim not in pinned:
                            del cache[victim]
                            break
                cache[e] = None
        else:
            # Rare chunked path if |U_s| > cap
            for start in range(0, len(req_misses), cap):
                chunk = req_misses[start : start + cap]
                pinned = set(chunk)
                for e in chunk:
                    if len(cache) >= cap:
                        for victim in cache:
                            if victim not in pinned:
                                del cache[victim]
                                break
                    cache[e] = None

    return hits, misses


def sim_layer_lrfu(
    steps: list[tuple[int, ...]], cap: int, *, decay_lambda: float = 0.01
) -> tuple[int, int]:
    """Simulate batch-aware LRFU (CRF) on one layer. Returns `(hits, misses)`."""
    # Store (score, last_clock) per cached expert
    entries: dict[int, tuple[float, int]] = {}
    clock = 0
    hits = 0
    misses = 0
    base = 0.5 ** decay_lambda

    # Precompute small power table for speed
    pow_cache: dict[int, float] = {0: 1.0}

    def decay(dt: int) -> float:
        val = pow_cache.get(dt)
        if val is None:
            val = base ** dt
            if dt < 4096:
                pow_cache[dt] = val
        return val

    for req in steps:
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

        chunks = [req_misses] if len(req) <= cap else [
            req_misses[i : i + cap] for i in range(0, len(req_misses), cap)
        ]
        for chunk in chunks:
            pinned = set(req) if len(req) <= cap else set(chunk)
            for e in chunk:
                if e not in entries and len(entries) >= cap:
                    victim = -1
                    min_sc = float("inf")
                    for cand, (sc, lt) in entries.items():
                        if cand in pinned:
                            continue
                        cur = sc * decay(clock - lt)
                        if cur < min_sc:
                            min_sc = cur
                            victim = cand
                    if victim != -1:
                        del entries[victim]
                clock += 1
                entries[e] = (1.0, clock)

    return hits, misses


def sim_layer_s3fifo(
    steps: list[tuple[int, ...]], cap: int, *, small_ratio: float = 0.1
) -> tuple[int, int]:
    """Simulate batch-aware S3-FIFO (Yang et al., SOSP '23) on one layer."""
    s_cap = max(1, int(round(cap * small_ratio)))
    m_cap = max(1, cap - s_cap)
    g_cap = cap

    small_q: deque[int] = deque()
    main_q: deque[int] = deque()
    ghost_set: OrderedDict[int, None] = OrderedDict()
    resident: dict[int, int] = {}  # expert_id -> freq (0..3)

    hits = 0
    misses = 0

    def evict_one(pinned: set[int]) -> None:
        # Try evicting from Small queue first when it exceeds its target size
        while len(small_q) > s_cap:
            rotations = 0
            evicted = False
            while small_q and rotations < len(small_q):
                v = small_q.popleft()
                if v not in resident:
                    continue
                if v in pinned:
                    small_q.append(v)
                    rotations += 1
                    continue
                if resident[v] > 0:
                    resident[v] = 0
                    main_q.append(v)
                else:
                    del resident[v]
                    ghost_set[v] = None
                    if len(ghost_set) > g_cap:
                        ghost_set.popitem(last=False)
                    evicted = True
                    break
            if evicted:
                return
            break

        # Evict from Main queue (clock/second-chance)
        max_iters = max(4 * len(main_q) + 4, 8)
        iters = 0
        while main_q and iters < max_iters:
            iters += 1
            v = main_q.popleft()
            if v not in resident:
                continue
            if v in pinned:
                main_q.append(v)
                continue
            if resident[v] > 0:
                resident[v] -= 1
                main_q.append(v)
            else:
                del resident[v]
                return

        # Fallback: evict any non-pinned from small_q (even if <= s_cap)
        for _ in range(len(small_q)):
            v = small_q.popleft()
            if v not in resident:
                continue
            if v in pinned:
                small_q.append(v)
                continue
            del resident[v]
            ghost_set[v] = None
            if len(ghost_set) > g_cap:
                ghost_set.popitem(last=False)
            return

    for req in steps:
        req_hits: list[int] = []
        req_misses: list[int] = []
        for e in req:
            if e in resident:
                req_hits.append(e)
            else:
                req_misses.append(e)
        hits += len(req_hits)
        misses += len(req_misses)

        for e in req_hits:
            f = resident[e]
            if f < 3:
                resident[e] = f + 1

        if not req_misses:
            continue

        chunks = [req_misses] if len(req) <= cap else [
            req_misses[i : i + cap] for i in range(0, len(req_misses), cap)
        ]
        for chunk in chunks:
            pinned = set(req) if len(req) <= cap else set(chunk)
            for e in chunk:
                if e in resident:
                    continue
                while len(resident) >= cap:
                    evict_one(pinned)
                resident[e] = 0
                if e in ghost_set:
                    del ghost_set[e]
                    main_q.append(e)
                else:
                    small_q.append(e)

    return hits, misses


def sim_layer_belady(steps: list[tuple[int, ...]], cap: int) -> tuple[int, int]:
    """Simulate clairvoyant Belady's OPT using O(S) next-use + lazy max-heap."""
    n_steps = len(steps)
    INF = n_steps + 1

    # Backwards pass: for each step s, compute next use step of every e in steps[s]
    last_seen = [INF] * NUM_EXPERTS
    next_uses: list[tuple[int, ...]] = [() for _ in range(n_steps)]
    for s in range(n_steps - 1, -1, -1):
        req = steps[s]
        nu = tuple(last_seen[e] for e in req)
        next_uses[s] = nu
        for e in req:
            last_seen[e] = s

    # Forward pass with lazy max-heap of (-next_use, expert_id)
    in_cache: dict[int, int] = {}  # expert_id -> current next_use
    heap: list[tuple[int, int]] = []
    hits = 0
    misses = 0

    for s in range(n_steps):
        req = steps[s]
        nu = next_uses[s]

        req_hits: list[tuple[int, int]] = []
        req_misses: list[tuple[int, int]] = []
        for e, nxt in zip(req, nu):
            if e in in_cache:
                req_hits.append((e, nxt))
            else:
                req_misses.append((e, nxt))

        hits += len(req_hits)
        misses += len(req_misses)

        for e, nxt in req_hits:
            in_cache[e] = nxt
            heapq.heappush(heap, (-nxt, e))

        if not req_misses:
            continue

        chunks = [req_misses] if len(req) <= cap else [
            req_misses[i : i + cap] for i in range(0, len(req_misses), cap)
        ]
        for chunk in chunks:
            pinned = set(req) if len(req) <= cap else {e for e, _ in chunk}
            for e, nxt in chunk:
                if e in in_cache:
                    in_cache[e] = nxt
                    heapq.heappush(heap, (-nxt, e))
                    continue
                if len(in_cache) >= cap:
                    deferred: list[tuple[int, int]] = []
                    while heap:
                        neg_v_nxt, v = heapq.heappop(heap)
                        cur_nxt = in_cache.get(v)
                        if cur_nxt is None or cur_nxt != -neg_v_nxt:
                            continue  # stale entry
                        if v in pinned:
                            deferred.append((neg_v_nxt, v))
                            continue
                        del in_cache[v]
                        break
                    for item in deferred:
                        heapq.heappush(heap, item)
                in_cache[e] = nxt
                heapq.heappush(heap, (-nxt, e))

    return hits, misses


def run_policy_all_layers(
    layer_steps: list[list[tuple[int, ...]]],
    capacities: list[int],
    policy: str,
    *,
    lrfu_lambda: float = 0.01,
) -> dict[str, Any]:
    """Run one eviction policy across all 40 layers with given per-layer capacities."""
    total_hits = 0
    total_misses = 0
    per_layer_hit_rate: list[float] = []

    for l in range(NUM_LAYERS):
        cap = capacities[l]
        if policy == "lru":
            h, m = sim_layer_lru(layer_steps[l], cap)
        elif policy == "lrfu":
            h, m = sim_layer_lrfu(layer_steps[l], cap, decay_lambda=lrfu_lambda)
        elif policy == "s3fifo":
            h, m = sim_layer_s3fifo(layer_steps[l], cap)
        elif policy == "opt":
            h, m = sim_layer_belady(layer_steps[l], cap)
        else:
            raise ValueError(f"Unknown policy: {policy}")
        total_hits += h
        total_misses += m
        tot = h + m
        per_layer_hit_rate.append(round(100.0 * h / tot, 2) if tot > 0 else 0.0)

    total = total_hits + total_misses
    return {
        "hits": total_hits,
        "misses": total_misses,
        "hit_rate_pct": round(100.0 * total_hits / total, 2) if total > 0 else 0.0,
        "per_layer_hit_rate_pct": per_layer_hit_rate,
    }


# ---------------------------------------------------------------------------
# Per-Layer Entropy & Non-Uniform Slot Allocation
# ---------------------------------------------------------------------------


def analyze_per_layer_entropy(sequences: list[np.ndarray]) -> list[dict[str, Any]]:
    """Compute per-layer expert entropy (bits), top-32/64 coverage, and active count."""
    counts = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int64)
    for seq in sequences:
        for l in range(NUM_LAYERS):
            counts[l] += np.bincount(seq[:, l, :].ravel(), minlength=NUM_EXPERTS)

    stats: list[dict[str, Any]] = []
    for l in range(NUM_LAYERS):
        c = counts[l]
        total = int(c.sum())
        p = c / max(1, total)
        nz = p[p > 0]
        entropy = float(-np.sum(nz * np.log2(nz)))
        sorted_p = np.sort(p)[::-1]
        stats.append({
            "layer": l,
            "entropy_bits": round(entropy, 4),
            "max_entropy_bits": 8.0,
            "top32_mass_pct": round(100.0 * float(sorted_p[:32].sum()), 2),
            "top64_mass_pct": round(100.0 * float(sorted_p[:64].sum()), 2),
            "top128_mass_pct": round(100.0 * float(sorted_p[:128].sum()), 2),
            "active_experts": int((c > 0).sum()),
        })
    return stats


def compute_layer_miss_curves(
    train_layer_steps: list[list[tuple[int, ...]]],
    *,
    policy: str = "lrfu",
    lrfu_lambda: float = 0.01,
    step_size: int = 8,
    min_slots: int = 8,
    max_slots: int = NUM_EXPERTS,
) -> tuple[list[dict[int, int]], list[int]]:
    """Precompute per-layer miss curves M_l(c) once across all 40 layers."""
    grid = list(range(min_slots, max_slots + 1, step_size))
    if grid[-1] != max_slots:
        grid.append(max_slots)

    curves: list[dict[int, int]] = []
    for l in range(NUM_LAYERS):
        curve: dict[int, int] = {}
        steps_l = train_layer_steps[l]
        for c in grid:
            if policy == "lru":
                _, m = sim_layer_lru(steps_l, c)
            elif policy == "lrfu":
                _, m = sim_layer_lrfu(steps_l, c, decay_lambda=lrfu_lambda)
            elif policy == "s3fifo":
                _, m = sim_layer_s3fifo(steps_l, c)
            else:
                _, m = sim_layer_belady(steps_l, c)
            curve[c] = m
        curves.append(curve)
    return curves, grid


def optimize_per_layer_slots(
    curves: list[dict[int, int]],
    total_slots: int,
    *,
    step_size: int = 8,
    min_slots: int = 8,
    max_slots: int = NUM_EXPERTS,
) -> list[int]:
    """Greedy marginal miss-reduction slot allocation from precomputed miss curves."""
    alloc = [min_slots] * NUM_LAYERS
    remaining = total_slots - NUM_LAYERS * min_slots

    while remaining >= step_size:
        best_l = -1
        best_gain = -1.0
        for l in range(NUM_LAYERS):
            c = alloc[l]
            nxt = min(max_slots, c + step_size)
            if nxt == c or nxt not in curves[l]:
                continue
            gain = (curves[l][c] - curves[l][nxt]) / (nxt - c)
            if gain > best_gain:
                best_gain = gain
                best_l = l
        if best_l == -1 or best_gain <= 0:
            break
        nxt = min(max_slots, alloc[best_l] + step_size)
        remaining -= nxt - alloc[best_l]
        alloc[best_l] = nxt

    idx = 0
    while remaining > 0:
        l = idx % NUM_LAYERS
        if alloc[l] < max_slots:
            alloc[l] += 1
            remaining -= 1
        idx += 1
        if idx > NUM_LAYERS * 2:
            break

    return alloc


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def load_routing_sequences(
    trace_dir: Path,
    *,
    split: str | None = None,
    decode_only: bool = False,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    seqs: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    for entry, routing, _ in iter_trace_shards(
        trace_dir, split=split, decode_only=decode_only, load_hidden=False
    ):
        ids = routing["top_k_ids"]  # (T, 40, 8)
        if decode_only:
            mask = routing["is_decode"] == 1
            ids = ids[mask]
            if ids.shape[0] == 0:
                continue
        seqs.append(ids)
        meta.append(entry)
    return seqs, meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qnow Phase 2 Task 2: MTP-aware offline expert cache simulator"
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=Path("artifacts/traces/v1_dense"),
        help="Path to Phase 2 Task 1 trace directory",
    )
    parser.add_argument(
        "--budgets",
        type=str,
        default="1.5,3.0,6.0,8.0,10.0",
        help="Comma-separated expert cache budgets in GiB (default: 1.5,3.0,6.0,8.0,10.0)",
    )
    parser.add_argument(
        "--mtp-k",
        type=str,
        default="0,2,3,4",
        help="Comma-separated MTP draft lengths k (default: 0,2,3,4)",
    )
    parser.add_argument(
        "--mtp-alphas",
        type=str,
        default="0.6,0.7,0.8",
        help="Comma-separated MTP acceptance rates for sweet-spot sweep (default: 0.6,0.7,0.8)",
    )
    parser.add_argument(
        "--lrfu-grid",
        type=str,
        default="0.0005,0.002,0.005,0.01,0.02,0.05",
        help="LRFU decay_lambda grid searched on val split",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default="test",
        choices=["val", "test", "all"],
        help="Split to evaluate main benchmark tables on (default: test)",
    )
    parser.add_argument(
        "--decode-only",
        action="store_true",
        help="Evaluate only on autoregressive decode tokens (`is_decode == 1`)",
    )
    parser.add_argument(
        "--non-uniform-step",
        type=int,
        default=8,
        help="Slot increment granularity for per-layer budget optimization (default: 8)",
    )
    parser.add_argument(
        "--curve-max-tokens",
        type=int,
        default=24_000,
        help="Max train tokens used to fit per-layer miss curves (default: 24000)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("artifacts/phase2_cache_sim.json"),
        help="Path to save full structured results JSON",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    budgets = [float(x) for x in args.budgets.split(",") if x.strip()]
    mtp_ks = [int(x) for x in args.mtp_k.split(",") if x.strip()]
    mtp_alphas = [float(x) for x in args.mtp_alphas.split(",") if x.strip()]
    lrfu_grid = [float(x) for x in args.lrfu_grid.split(",") if x.strip()]

    eval_split_arg = None if args.eval_split == "all" else args.eval_split

    train_seqs, _ = load_routing_sequences(args.trace_dir, split="train", decode_only=args.decode_only)
    val_seqs, _ = load_routing_sequences(args.trace_dir, split="val", decode_only=args.decode_only)
    eval_seqs, eval_meta = load_routing_sequences(
        args.trace_dir, split=eval_split_arg, decode_only=args.decode_only
    )

    n_train_toks = sum(s.shape[0] for s in train_seqs)
    n_val_toks = sum(s.shape[0] for s in val_seqs)
    n_eval_toks = sum(s.shape[0] for s in eval_seqs)

    print("=" * 84)
    print("Qnow Phase 2 Task 2 — MTP-Aware Offline Expert Cache Simulator")
    print("=" * 84)
    print(
        f"Trace dir: {args.trace_dir} | decode_only={args.decode_only} | "
        f"train={n_train_toks:,} | val={n_val_toks:,} | eval({args.eval_split})={n_eval_toks:,} toks"
    )

    # ------------------------------------------------------------------
    # 1. Per-Layer Entropy Analysis (on train)
    # ------------------------------------------------------------------
    entropy_stats = analyze_per_layer_entropy(train_seqs)
    ent_vals = [s["entropy_bits"] for s in entropy_stats]
    print(
        f"\n[1] Per-Layer Expert Entropy (train): "
        f"min={min(ent_vals):.2f}b (L{int(np.argmin(ent_vals))}) | "
        f"median={float(np.median(ent_vals)):.2f}b | "
        f"max={max(ent_vals):.2f}b (L{int(np.argmax(ent_vals))}) [uniform max = 8.00b]"
    )

    # ------------------------------------------------------------------
    # 2. LRFU Decay Lambda Grid Search (on val, k=0, 3.0 & 6.0 GiB)
    # ------------------------------------------------------------------
    val_steps_k0, _, _ = build_layer_step_unions(val_seqs, k=0)
    lrfu_grid_results: dict[str, dict[str, float]] = {}
    best_lambda = 0.01
    best_avg_hr = -1.0
    tune_budgets = [b for b in (3.0, 6.0) if b in budgets] or [budgets[len(budgets) // 2]]
    print(f"\n[2] LRFU decay_lambda Grid Search on `val` (budgets={tune_budgets} GiB, k=0):")
    for lam in lrfu_grid:
        hrs = []
        lrfu_grid_results[str(lam)] = {}
        for b in tune_budgets:
            cap = budget_gib_to_slots_per_layer(b)
            res = run_policy_all_layers(val_steps_k0, [cap] * NUM_LAYERS, "lrfu", lrfu_lambda=lam)
            hrs.append(res["hit_rate_pct"])
            lrfu_grid_results[str(lam)][f"{b}G"] = res["hit_rate_pct"]
        avg_hr = sum(hrs) / len(hrs)
        marker = ""
        if avg_hr > best_avg_hr:
            best_avg_hr = avg_hr
            best_lambda = lam
            marker = " <-- best"
        hr_str = " | ".join(f"{b}G={h:.2f}%" for b, h in zip(tune_budgets, hrs))
        print(f"    lambda={lam:<7g} -> {hr_str} (avg={avg_hr:.2f}%){marker}")

    # ------------------------------------------------------------------
    # 3. Main Policy Sweep: LRU vs LRFU vs S3-FIFO vs Belady's OPT
    #    Across Budgets (1.5..10 GiB) and MTP k = 0, 2, 3, 4 (alpha=0.7)
    # ------------------------------------------------------------------
    primary_alpha = 0.7 if 0.7 in mtp_alphas else mtp_alphas[len(mtp_alphas) // 2]
    print(
        f"\n[3] Policy Comparison on `{args.eval_split}` (LRFU lambda={best_lambda:g}, "
        f"MTP alpha={primary_alpha:.2f}):"
    )
    print(
        f"{'Budget':>7} {'Slots':>5} {'k':>2} {'Avg|U|':>6} | "
        f"{'LRU %':>7} {'LRFU %':>7} {'S3FIFO%':>7} {'OPT %':>7} {'Gap':>6} | "
        f"{'LRFU MiB/t':>10} {'OPT MiB/t':>9}"
    )
    print("-" * 92)

    policy_sweep: list[dict[str, Any]] = []
    eval_step_cache: dict[tuple[int, float], tuple[list[list[tuple[int, ...]]], int, int]] = {}

    for k in mtp_ks:
        eval_step_cache[(k, primary_alpha)] = build_layer_step_unions(
            eval_seqs, k=k, alpha=primary_alpha, seed=42
        )

    for b in budgets:
        cap = budget_gib_to_slots_per_layer(b)
        caps = [cap] * NUM_LAYERS
        for k in mtp_ks:
            l_steps, n_steps, n_acc = eval_step_cache[(k, primary_alpha)]
            avg_u = sum(len(u) for l in range(NUM_LAYERS) for u in l_steps[l]) / (NUM_LAYERS * max(1, n_steps))

            res_lru = run_policy_all_layers(l_steps, caps, "lru")
            res_lrfu = run_policy_all_layers(l_steps, caps, "lrfu", lrfu_lambda=best_lambda)
            res_s3 = run_policy_all_layers(l_steps, caps, "s3fifo")
            res_opt = run_policy_all_layers(l_steps, caps, "opt")

            lrfu_mib_tok = (res_lrfu["misses"] * EXPERT_MIB) / max(1, n_acc)
            opt_mib_tok = (res_opt["misses"] * EXPERT_MIB) / max(1, n_acc)
            lru_mib_tok = (res_lru["misses"] * EXPERT_MIB) / max(1, n_acc)
            s3_mib_tok = (res_s3["misses"] * EXPERT_MIB) / max(1, n_acc)
            gap = res_opt["hit_rate_pct"] - res_lrfu["hit_rate_pct"]

            print(
                f"{b:6.1f}G {cap:5d} {k:2d} {avg_u:6.2f} | "
                f"{res_lru['hit_rate_pct']:6.2f}% {res_lrfu['hit_rate_pct']:6.2f}% "
                f"{res_s3['hit_rate_pct']:6.2f}% {res_opt['hit_rate_pct']:6.2f}% {gap:+5.2f}% | "
                f"{lrfu_mib_tok:10.2f} {opt_mib_tok:9.2f}"
            )
            policy_sweep.append({
                "budget_gib": b,
                "slots_per_layer": cap,
                "k": k,
                "alpha": primary_alpha,
                "steps": n_steps,
                "accepted_tokens": n_acc,
                "avg_unique_experts_per_layer_step": round(avg_u, 2),
                "lru_hit_pct": res_lru["hit_rate_pct"],
                "lrfu_hit_pct": res_lrfu["hit_rate_pct"],
                "s3fifo_hit_pct": res_s3["hit_rate_pct"],
                "opt_hit_pct": res_opt["hit_rate_pct"],
                "opt_minus_lrfu_pct": round(gap, 2),
                "lru_mib_per_tok": round(lru_mib_tok, 2),
                "lrfu_mib_per_tok": round(lrfu_mib_tok, 2),
                "s3fifo_mib_per_tok": round(s3_mib_tok, 2),
                "opt_mib_per_tok": round(opt_mib_tok, 2),
            })

    # ------------------------------------------------------------------
    # 4. MTP Sweet-Spot Sweep across Acceptance Rates (alpha = 0.6, 0.7, 0.8)
    # ------------------------------------------------------------------
    print(f"\n[4] MTP Sweet-Spot Sweep (LRFU SSD MiB / accepted token across alpha={mtp_alphas}):")
    mtp_sweet_spot: list[dict[str, Any]] = []
    for alpha in mtp_alphas:
        for k in mtp_ks:
            if (k, alpha) not in eval_step_cache:
                eval_step_cache[(k, alpha)] = build_layer_step_unions(
                    eval_seqs, k=k, alpha=alpha, seed=42
                )
    for b in budgets:
        cap = budget_gib_to_slots_per_layer(b)
        caps = [cap] * NUM_LAYERS
        row_parts = []
        for alpha in mtp_alphas:
            best_k = 0
            best_mib = float("inf")
            k_mibs: dict[str, float] = {}
            for k in mtp_ks:
                l_steps, _, n_acc = eval_step_cache[(k, alpha)]
                res = run_policy_all_layers(l_steps, caps, "lrfu", lrfu_lambda=best_lambda)
                mib_t = (res["misses"] * EXPERT_MIB) / max(1, n_acc)
                k_mibs[str(k)] = round(mib_t, 2)
                if mib_t < best_mib:
                    best_mib = mib_t
                    best_k = k
            mtp_sweet_spot.append({
                "budget_gib": b,
                "alpha": alpha,
                "best_k": best_k,
                "best_mib_per_tok": round(best_mib, 2),
                "mib_per_tok_by_k": k_mibs,
            })
            row_parts.append(f"a={alpha:.1f}: k*={best_k} ({best_mib:.1f} MiB/t)")
        print(f"    {b:4.1f}G ({cap:3d}/L) -> " + " | ".join(row_parts))

    # ------------------------------------------------------------------
    # 5. Non-Uniform Per-Layer Slot Allocation (learned on train, eval on test)
    # ------------------------------------------------------------------
    print(f"\n[5] Uniform vs. Non-Uniform Per-Layer Slot Allocation (LRFU, k=0, learned on train -> `{args.eval_split}`):")
    # Domain-balanced subsample of train sequences up to --curve-max-tokens
    train_curve_seqs: list[np.ndarray] = []
    curve_toks = 0
    for seq in train_seqs:
        if curve_toks >= args.curve_max_tokens:
            break
        take = min(seq.shape[0], args.curve_max_tokens - curve_toks)
        train_curve_seqs.append(seq[:take])
        curve_toks += take
    train_steps_k0, _, _ = build_layer_step_unions(train_curve_seqs, k=0)
    curves, _ = compute_layer_miss_curves(
        train_steps_k0,
        policy="lrfu",
        lrfu_lambda=best_lambda,
        step_size=args.non_uniform_step,
    )
    eval_steps_k0, _, n_acc_k0 = eval_step_cache[(0, primary_alpha)]
    non_uniform_results: list[dict[str, Any]] = []

    for b in budgets:
        cap = budget_gib_to_slots_per_layer(b)
        total_slots = cap * NUM_LAYERS
        alloc = optimize_per_layer_slots(
            curves,
            total_slots,
            step_size=args.non_uniform_step,
        )
        res_uni = run_policy_all_layers(eval_steps_k0, [cap] * NUM_LAYERS, "lrfu", lrfu_lambda=best_lambda)
        res_non = run_policy_all_layers(eval_steps_k0, alloc, "lrfu", lrfu_lambda=best_lambda)
        res_opt_uni = run_policy_all_layers(eval_steps_k0, [cap] * NUM_LAYERS, "opt")

        delta_hr = res_non["hit_rate_pct"] - res_uni["hit_rate_pct"]
        uni_mib = (res_uni["misses"] * EXPERT_MIB) / max(1, n_acc_k0)
        non_mib = (res_non["misses"] * EXPERT_MIB) / max(1, n_acc_k0)
        print(
            f"    {b:4.1f}G ({total_slots:4d} slots) | "
            f"Uniform={res_uni['hit_rate_pct']:5.2f}% ({uni_mib:6.2f} MiB/t) -> "
            f"Non-Uniform={res_non['hit_rate_pct']:5.2f}% ({non_mib:6.2f} MiB/t) "
            f"[{delta_hr:+5.2f}%] | slots min={min(alloc)} max={max(alloc)} | OPT={res_opt_uni['hit_rate_pct']:5.2f}%"
        )
        non_uniform_results.append({
            "budget_gib": b,
            "total_slots": total_slots,
            "uniform_slots_per_layer": cap,
            "non_uniform_slots": alloc,
            "uniform_hit_pct": res_uni["hit_rate_pct"],
            "non_uniform_hit_pct": res_non["hit_rate_pct"],
            "delta_hit_pct": round(delta_hr, 2),
            "uniform_mib_per_tok": round(uni_mib, 2),
            "non_uniform_mib_per_tok": round(non_mib, 2),
            "opt_uniform_hit_pct": res_opt_uni["hit_rate_pct"],
        })

    # ------------------------------------------------------------------
    # 6. Per-Domain Breakdown at 3.0 GiB and 6.0 GiB (k=0)
    # ------------------------------------------------------------------
    domain_breakdown: dict[str, dict[str, Any]] = {}
    by_dom: dict[str, list[np.ndarray]] = defaultdict(list)
    for seq, m in zip(eval_seqs, eval_meta):
        by_dom[m["domain"]].append(seq)
    if len(by_dom) > 1:
        print(f"\n[6] Per-Domain Hit Rate on `{args.eval_split}` (k=0, 6.0 GiB / 84 slots):")
        cap6 = budget_gib_to_slots_per_layer(6.0)
        caps6 = [cap6] * NUM_LAYERS
        for dom in sorted(by_dom):
            d_steps, _, d_acc = build_layer_step_unions(by_dom[dom], k=0)
            r_lru = run_policy_all_layers(d_steps, caps6, "lru")
            r_lrfu = run_policy_all_layers(d_steps, caps6, "lrfu", lrfu_lambda=best_lambda)
            r_opt = run_policy_all_layers(d_steps, caps6, "opt")
            domain_breakdown[dom] = {
                "tokens": d_acc,
                "lru_hit_pct": r_lru["hit_rate_pct"],
                "lrfu_hit_pct": r_lrfu["hit_rate_pct"],
                "opt_hit_pct": r_opt["hit_rate_pct"],
            }
            print(
                f"    {dom:<12} ({d_acc:5,d} toks): "
                f"LRU={r_lru['hit_rate_pct']:5.2f}% | LRFU={r_lrfu['hit_rate_pct']:5.2f}% | "
                f"OPT={r_opt['hit_rate_pct']:5.2f}% (gap={r_opt['hit_rate_pct'] - r_lrfu['hit_rate_pct']:+.2f}%)"
            )

    elapsed = time.perf_counter() - t0
    payload = {
        "trace_dir": str(args.trace_dir),
        "eval_split": args.eval_split,
        "decode_only": args.decode_only,
        "train_tokens": n_train_toks,
        "val_tokens": n_val_toks,
        "eval_tokens": n_eval_toks,
        "best_lrfu_lambda": best_lambda,
        "lrfu_grid_val": lrfu_grid_results,
        "per_layer_entropy_train": entropy_stats,
        "policy_sweep": policy_sweep,
        "mtp_sweet_spot": mtp_sweet_spot,
        "non_uniform_allocation": non_uniform_results,
        "domain_breakdown_6g_k0": domain_breakdown,
        "elapsed_seconds": round(elapsed, 2),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {elapsed:.1f}s. Saved results -> {args.json_out}")


if __name__ == "__main__":
    main()
