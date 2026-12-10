#!/usr/bin/env python3
"""Phase 4 Tasks 3 & 4 — Apple Silicon DMA/GPU A/B Test & Full Ablation Benchmark.

Runs:
  1. Apple Silicon Memory-Controller A/B Test (Task 3):
     Overlapped `async` ctypes `pread()` + Metal GPU compute vs. strictly
     `serialized` parallel `pread()` -> GPU compute vs. no prefetch.
  2. Full Phase 4 Ablation Ladder (Task 4):
       - LRU (k=0, uniform)
       - LRFU + Phase 2 Non-Uniform Per-Layer Budget (k=0)
       - S3-FIFO + Phase 2 Non-Uniform Per-Layer Budget (k=0)
       - + Goal #2 Learned Eviction (k=0)
       - + Goal #1 Learned Prefetch (winning A/B pipeline mode, k=0)
       - + Live MTP Speculative Decoding (k* = 3 or 4)
     Also verifies lossless greedy parity between Live MTP and k=0 baseline.

Measures wall-clock tok/s, cache hit rate %, SSD MiB read per accepted token,
MTP acceptance rate, prefetch precision, MLX active memory, peak RSS, and
macOS swap delta.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
import time
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

MIB = 1024**2
GIB = 1024**3


def get_swap_used_mib() -> float:
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    except Exception:
        return -1.0
    m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
    if not m:
        return -1.0
    val = float(m.group(1))
    return val * 1024.0 if m.group(2) == "G" else val


def get_peak_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (rss / MIB) if sys.platform == "darwin" else (rss / 1024.0)


def build_prompt_tokens(tokenizer: Any, prompt: str) -> list[int]:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            formatted = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=False
            )
            return tokenizer.encode(formatted) if isinstance(formatted, str) else list(formatted)
        except TypeError:
            formatted = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
            return tokenizer.encode(formatted) if isinstance(formatted, str) else list(formatted)
    return tokenizer.encode(prompt)


def run_standard_decode(
    model: Any,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    eos_ids: set[int],
    slot_bank: Any,
    prefetcher: Any | None = None,
    eviction_runtime: Any | None = None,
) -> tuple[list[int], float, float]:
    """Run greedy k=0 decode and return `(generated_ids, prefill_s, decode_s)`."""
    import mlx.core as mx

    cache = model.make_cache()
    if eviction_runtime is not None:
        eviction_runtime.reset()

    slot_bank.stats.reset()
    if prefetcher is not None:
        prefetcher.stats.reset()

    t_pre0 = time.perf_counter()
    inp = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(inp, cache=cache)
    next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    mx.eval(logits)
    t_prefill = time.perf_counter() - t_pre0

    slot_bank.stats.reset()
    if prefetcher is not None:
        prefetcher.flush()
        prefetcher.stats.reset()

    generated: list[int] = [next_tok]
    t_dec0 = time.perf_counter()
    for _ in range(max_tokens - 1):
        if next_tok in eos_ids:
            break
        step_inp = mx.array([[next_tok]], dtype=mx.int32)
        logits = model(step_inp, cache=cache)
        next_tok_arr = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(next_tok_arr)
        next_tok = int(next_tok_arr.item())
        generated.append(next_tok)

    if prefetcher is not None:
        prefetcher.flush()
    t_decode = time.perf_counter() - t_dec0

    del cache
    mx.clear_cache()
    gc.collect()
    return generated, t_prefill, t_decode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qnow Phase 4: Apple Silicon DMA/GPU A/B test & full ablation benchmark"
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit"),
    )
    parser.add_argument(
        "--experts-dir",
        type=Path,
        default=Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit-experts"),
    )
    parser.add_argument(
        "--predictors-dir",
        type=Path,
        default=Path("artifacts/predictors"),
    )
    parser.add_argument(
        "--phase2-cache-json",
        type=Path,
        default=Path("artifacts/phase2_cache_sim.json"),
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["ab", "ablation", "all"],
        help="Which benchmark suite to run (default: all)",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated ablation config numbers to run, e.g. '6,7' (default: all 1..7)",
    )
    parser.add_argument("--ram-budget", type=float, default=6.0, help="Target RAM cap in GiB (default: 6.0)")
    parser.add_argument("--max-tokens", type=int, default=128, help="Tokens to generate per config (default: 128)")
    parser.add_argument("--draft-k", type=int, default=3, help="MTP draft length k* (default: 3)")
    parser.add_argument("--prefetch-depth", type=int, default=2, choices=[1, 2], help="Prefetch lookahead d (default: 2)")
    parser.add_argument("--prefetch-m", type=int, default=8, help="Speculative prefetch count m (default: 8)")
    parser.add_argument("--w-ctx", type=float, default=0.6, help="Learned eviction context weight (default: 0.6)")
    parser.add_argument("--io-threads", type=int, default=8, help="Concurrent pread() threads (default: 8)")
    parser.add_argument(
        "--allow-os-cache",
        action="store_true",
        help="Disable F_NOCACHE so macOS can cache evicted experts in free RAM",
    )
    parser.add_argument("--mlx-cache-limit", type=int, default=256)
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "Write a detailed, well-structured Python implementation of an LRU cache "
            "using a doubly linked list and hash map, supporting O(1) get, put, and "
            "eviction callbacks, followed by a brief complexity analysis."
        ),
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("artifacts/phase4_ablation.json"),
    )
    args = parser.parse_args()

    import mlx.core as mx

    from qnow.cache import ExpertSlotBank, ExpertStore, load_non_uniform_slots
    from qnow.loader import load_backbone
    from qnow.moe_block import attach_slot_bank
    from qnow.mtp import load_mtp_drafter, mtp_generate
    from qnow.prefetcher import (
        AsyncExpertPrefetcher,
        EvictionPredictorRuntime,
        PrefetchPredictorRuntime,
    )

    mx.set_cache_limit(args.mlx_cache_limit * MIB)
    mx.reset_peak_memory()

    print(f"Loading resident backbone from {args.model_dir} ...")
    loaded = load_backbone(args.model_dir, load_tokenizer=True)
    model = loaded.model
    tokenizer = loaded.tokenizer

    eos_raw = loaded.config.get("eos_token_id", [])
    eos_ids = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(tokenizer.eos_token_id)

    prompt_ids = build_prompt_tokens(tokenizer, args.prompt)
    print(f"Prompt tokenized: {len(prompt_ids)} tokens | max_tokens={args.max_tokens} | budget={args.ram_budget:.1f} GiB")

    store = ExpertStore(
        args.experts_dir,
        io_threads=args.io_threads,
        no_os_cache=not args.allow_os_cache,
    )

    # Load Phase 3 predictor runtimes once
    prefetch_weights = args.predictors_dir / f"prefetch_d{args.prefetch_depth}.npz"
    eviction_weights = args.predictors_dir / "eviction_head.npz"
    prefetch_rt = (
        PrefetchPredictorRuntime(prefetch_weights, model, depth=args.prefetch_depth)
        if prefetch_weights.exists()
        else None
    )
    eviction_rt = (
        EvictionPredictorRuntime(eviction_weights, num_layers=len(model.layers))
        if eviction_weights.exists()
        else None
    )
    print(
        f"Predictors loaded: prefetch_d{args.prefetch_depth}={'YES' if prefetch_rt else 'NO'} | "
        f"eviction_head={'YES' if eviction_rt else 'NO'}"
    )

    non_uni_no_mtp = load_non_uniform_slots(
        args.phase2_cache_json, args.ram_budget, include_mtp=False
    )
    non_uni_with_mtp = load_non_uniform_slots(
        args.phase2_cache_json, args.ram_budget, include_mtp=True, mtp_slots=32
    )

    baseline_tokens: list[int] | None = None

    def run_config(
        name: str,
        *,
        policy: str,
        use_non_uniform: bool,
        use_eviction_rt: bool,
        prefetch_mode: str | None,
        use_mtp: bool,
    ) -> dict[str, Any]:
        nonlocal baseline_tokens
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        swap_before = get_swap_used_mib()

        per_layer = (
            (non_uni_with_mtp if use_mtp else non_uni_no_mtp)
            if use_non_uniform
            else None
        )
        layer_keys = (
            [str(i) for i in range(len(model.layers))] + (["mtp.0"] if use_mtp else [])
        )
        slot_bank = ExpertSlotBank(
            store,
            per_layer_slots=per_layer,
            ram_budget_gib=args.ram_budget,
            policy=policy,
            lrfu_lambda=0.01,
            w_ctx=args.w_ctx,
            layer_keys=layer_keys,
        )

        ev_rt = eviction_rt if (use_eviction_rt and eviction_rt is not None) else None
        pref = (
            AsyncExpertPrefetcher(
                slot_bank,
                prefetch_rt,
                prefetch_m=args.prefetch_m,
                pipeline_mode=prefetch_mode,
                io_threads=args.io_threads,
            )
            if (prefetch_mode is not None and prefetch_rt is not None)
            else None
        )

        attach_slot_bank(model, slot_bank, eviction_runtime=ev_rt, prefetcher=pref)

        mtp_summary: dict[str, Any] | None = None
        if use_mtp:
            drafter, mtp_load_stats = load_mtp_drafter(
                args.model_dir, model, loaded.config, slot_bank
            )
            gen_ids, mtp_stats, t_pre, t_dec = mtp_generate(
                model,
                drafter,
                prompt_ids,
                max_tokens=args.max_tokens,
                draft_k=args.draft_k,
                eos_ids=eos_ids,
                slot_bank=slot_bank,
            )
            mtp_summary = {**mtp_load_stats, **mtp_stats.summary()}
            del drafter
        else:
            gen_ids, t_pre, t_dec = run_standard_decode(
                model,
                prompt_ids,
                max_tokens=args.max_tokens,
                eos_ids=eos_ids,
                slot_bank=slot_bank,
                prefetcher=pref,
                eviction_runtime=ev_rt,
            )

        c_stats = slot_bank.stats.summary()
        p_stats = pref.stats.summary() if pref is not None else None
        if pref is not None:
            pref.close()

        n_gen = len(gen_ids)
        dec_steps = max(1, n_gen - 1)
        tok_s = dec_steps / t_dec if t_dec > 0 else 0.0
        demand_mib = c_stats["ssd_read_mib"]
        pref_mib = p_stats["prefetched_mib"] if p_stats is not None else 0.0
        total_ssd_mib_tok = (demand_mib + pref_mib) / dec_steps
        demand_ssd_mib_tok = demand_mib / dec_steps

        if baseline_tokens is None:
            baseline_tokens = gen_ids
        greedy_exact_match = gen_ids == baseline_tokens

        active_mib = mx.get_active_memory() / MIB
        peak_mlx_mib = mx.get_peak_memory() / MIB
        peak_rss_mib = get_peak_rss_mib()
        swap_after = get_swap_used_mib()
        swap_delta = (swap_after - swap_before) if (swap_before >= 0 and swap_after >= 0) else None

        slot_bank.clear()
        del slot_bank
        mx.clear_cache()
        gc.collect()

        res = {
            "name": name,
            "policy": policy,
            "non_uniform": use_non_uniform,
            "learned_eviction": use_eviction_rt,
            "prefetch_mode": prefetch_mode,
            "mtp_k": args.draft_k if use_mtp else 0,
            "decode_tokens": n_gen,
            "prefill_seconds": round(t_pre, 2),
            "decode_seconds": round(t_dec, 2),
            "decode_tok_s": round(tok_s, 2),
            "hit_rate_pct": c_stats["hit_rate_pct"],
            "demand_ssd_mib_per_tok": round(demand_ssd_mib_tok, 2),
            "total_ssd_mib_per_tok": round(total_ssd_mib_tok, 2),
            "avg_pread_ms": c_stats["avg_pread_ms"],
            "prefetch_stats": p_stats,
            "mtp_stats": mtp_summary,
            "greedy_exact_match": greedy_exact_match,
            "mlx_active_mib": round(active_mib, 1),
            "mlx_peak_mib": round(peak_mlx_mib, 1),
            "peak_rss_mib": round(peak_rss_mib, 1),
            "swap_delta_mib": round(swap_delta, 1) if swap_delta is not None else None,
        }
        extra = ""
        if p_stats is not None:
            extra += f" | pref_prec={p_stats['precision_pct']:.1f}% wait={p_stats['wait_seconds']:.2f}s"
        if mtp_summary is not None:
            extra += (
                f" | mtp_acc={mtp_summary['draft_acceptance_rate_pct']:.1f}% "
                f"({mtp_summary['avg_accepted_per_step']:.2f} tok/step)"
            )
        print(
            f"  {name:<30} | {tok_s:5.2f} tok/s | hit={c_stats['hit_rate_pct']:5.2f}% | "
            f"SSD={total_ssd_mib_tok:6.1f} MiB/t | peak={peak_mlx_mib/1024:.2f}G | "
            f"match={'OK' if greedy_exact_match else 'DIFF'} | swap={swap_delta:+.0f} MiB{extra}"
        )
        return res

    results: dict[str, Any] = {
        "ram_budget_gib": args.ram_budget,
        "max_tokens": args.max_tokens,
        "prompt_tokens": len(prompt_ids),
        "prefetch_depth": args.prefetch_depth,
        "prefetch_m": args.prefetch_m,
        "draft_k": args.draft_k,
        "ab_test": [],
        "ablation": [],
    }

    # ------------------------------------------------------------------
    # Task 3: Apple Silicon DMA/GPU Overlap A/B Test
    # ------------------------------------------------------------------
    best_prefetch_mode = "async"
    if args.suite in ("ab", "all"):
        print("\n" + "=" * 96)
        print(f"Phase 4 Task 3 — Apple Silicon Memory-Controller A/B Test (d={args.prefetch_depth}, m={args.prefetch_m})")
        print("=" * 96)
        ab_none = run_config(
            "ab_no_prefetch",
            policy="learned" if eviction_rt else "lrfu",
            use_non_uniform=True,
            use_eviction_rt=eviction_rt is not None,
            prefetch_mode=None,
            use_mtp=False,
        )
        ab_async = run_config(
            "ab_prefetch_async",
            policy="learned" if eviction_rt else "lrfu",
            use_non_uniform=True,
            use_eviction_rt=eviction_rt is not None,
            prefetch_mode="async",
            use_mtp=False,
        )
        ab_serial = run_config(
            "ab_prefetch_serialized",
            policy="learned" if eviction_rt else "lrfu",
            use_non_uniform=True,
            use_eviction_rt=eviction_rt is not None,
            prefetch_mode="serialized",
            use_mtp=False,
        )
        results["ab_test"] = [ab_none, ab_async, ab_serial]
        best_prefetch_mode = (
            "async" if ab_async["decode_tok_s"] >= ab_serial["decode_tok_s"] else "serialized"
        )
        results["ab_winner"] = best_prefetch_mode
        print(f"  -> A/B Winner: {best_prefetch_mode} (async={ab_async['decode_tok_s']:.2f} vs serialized={ab_serial['decode_tok_s']:.2f} tok/s)")

    # ------------------------------------------------------------------
    # Task 4: Full Phase 4 Ablation Ladder
    # ------------------------------------------------------------------
    if args.suite in ("ablation", "all"):
        print("\n" + "=" * 96)
        print(f"Phase 4 Task 4 — Full Ablation Benchmark (budget={args.ram_budget:.1f} GiB, k*={args.draft_k})")
        print("=" * 96)
        only_set = (
            {int(x.strip()) for x in args.only.split(",") if x.strip()}
            if args.only is not None
            else None
        )
        all_specs = [
            (1, "1_lru_k0_uniform", dict(policy="lru", use_non_uniform=False, use_eviction_rt=False, prefetch_mode=None, use_mtp=False)),
            (2, "2_lrfu_k0_nonuniform", dict(policy="lrfu", use_non_uniform=True, use_eviction_rt=False, prefetch_mode=None, use_mtp=False)),
            (3, "3_s3fifo_k0_nonuniform", dict(policy="s3fifo", use_non_uniform=True, use_eviction_rt=False, prefetch_mode=None, use_mtp=False)),
            (4, "4_learned_evict_k0", dict(policy="learned", use_non_uniform=True, use_eviction_rt=True, prefetch_mode=None, use_mtp=False)),
            (5, f"5_plus_prefetch_{best_prefetch_mode}_k0", dict(policy="learned", use_non_uniform=True, use_eviction_rt=True, prefetch_mode=best_prefetch_mode, use_mtp=False)),
            (6, f"6_live_mtp_k{args.draft_k}_learned", dict(policy="learned", use_non_uniform=True, use_eviction_rt=True, prefetch_mode=None, use_mtp=True)),
            (7, f"7_full_mtp_k{args.draft_k}_prefetch", dict(policy="learned", use_non_uniform=True, use_eviction_rt=True, prefetch_mode=best_prefetch_mode, use_mtp=True)),
        ]
        ablation_runs = [
            run_config(name, **cfg)
            for idx, name, cfg in all_specs
            if only_set is None or idx in only_set
        ]
        results["ablation"] = ablation_runs

    store.close()
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Phase 4 results -> {args.json_out}")


if __name__ == "__main__":
    main()
