#!/usr/bin/env python3
"""Phase 1 Baseline Benchmark for Qnow (LRU / LRFU SSD-streaming MoE runtime).

Measures:
- Wall-clock prefill & decode tok/s
- Expert cache hit rate (%)
- Average pread() latency per expert (ms) & SSD MiB read per token
- Process peak RSS & MLX active / peak unified memory
- macOS swap delta (`sysctl vm.swapusage`)
- Coherent generated output
"""

from __future__ import annotations

import argparse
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

import mlx.core as mx
from mlx_lm.sample_utils import make_sampler

from qnow.cache import ExpertSlotBank, ExpertStore
from qnow.loader import load_backbone
from qnow.moe_block import attach_slot_bank


MIB = 1024**2
GIB = 1024**3


def get_swap_used_mib() -> float:
    """Parse `used = XXX.XXM` from `sysctl vm.swapusage` on macOS."""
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
    """Return process peak RSS in MiB (macOS ru_maxrss is in bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / MIB
    return rss / 1024.0


def build_prompt_tokens(tokenizer: Any, prompt: str, *, enable_thinking: bool) -> list[int]:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            formatted = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            if isinstance(formatted, str):
                return tokenizer.encode(formatted)
            return list(formatted)
        except TypeError:
            formatted = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
            if isinstance(formatted, str):
                return tokenizer.encode(formatted)
            return list(formatted)
    return tokenizer.encode(prompt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Qnow Phase 1 baseline benchmark (LRU / LRFU)")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit"),
        help="Path to HuggingFace Qwen4-35B-A3B-MLX-4bit directory",
    )
    parser.add_argument(
        "--experts-dir",
        type=Path,
        default=Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit-experts"),
        help="Path to repacked per-layer experts directory",
    )
    parser.add_argument(
        "--ram-budget",
        type=float,
        default=6.0,
        help="Target total resident RAM cap in GiB (e.g. 4.0, 6.0, 10.0)",
    )
    parser.add_argument(
        "--slots-per-layer",
        type=int,
        default=None,
        help="Optional explicit slots/layer override (ignores --ram-budget)",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default="lru",
        choices=["lru", "lrfu"],
        help="Cache eviction policy",
    )
    parser.add_argument(
        "--lrfu-lambda",
        type=float,
        default=0.01,
        help="Decay lambda for LRFU policy",
    )
    parser.add_argument(
        "--io-threads",
        type=int,
        default=4,
        help="Concurrent pread() worker threads",
    )
    parser.add_argument(
        "--allow-os-cache",
        action="store_true",
        help="Disable macOS F_NOCACHE on expert .bin files (allows OS page-cache double-buffering)",
    )
    parser.add_argument(
        "--mlx-cache-limit",
        type=int,
        default=256,
        help="Cap MLX freed-buffer cache in MiB (default: 256)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Write a concise Python function to compute the nth Fibonacci number iteratively, and explain its time and space complexity in two sentences.",
        help="User prompt to benchmark",
    )
    parser.add_argument("--max-tokens", type=int, default=64, help="Max new tokens to generate")
    parser.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 = greedy)")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling parameter")
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable Qwen4 <think> reasoning mode",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON metrics output path")
    args = parser.parse_args()

    swap_before = get_swap_used_mib()
    mx.set_cache_limit(args.mlx_cache_limit * MIB)
    mx.reset_peak_memory()

    print(f"Loading resident backbone from {args.model_dir} ...")
    loaded = load_backbone(args.model_dir, load_tokenizer=True)
    model = loaded.model
    tokenizer = loaded.tokenizer

    store = ExpertStore(
        args.experts_dir,
        io_threads=args.io_threads,
        no_os_cache=not args.allow_os_cache,
    )
    slot_bank = ExpertSlotBank(
        store,
        slots_per_layer=args.slots_per_layer,
        ram_budget_gib=args.ram_budget,
        policy=args.policy,
        lrfu_lambda=args.lrfu_lambda,
    )
    attach_slot_bank(model, slot_bank)

    cap_per_layer = next(iter(slot_bank.capacities.values()))
    print(
        f"Slot bank ready: policy={args.policy} | {cap_per_layer} slots/layer "
        f"({slot_bank.total_capacity_slots} total = {slot_bank.total_capacity_bytes / GIB:.2f} GiB)"
    )

    eos_ids = set(
        loaded.config.get("eos_token_id", [])
        if isinstance(loaded.config.get("eos_token_id"), list)
        else [loaded.config.get("eos_token_id")]
    )
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(tokenizer.eos_token_id)

    prompt_ids = build_prompt_tokens(tokenizer, args.prompt, enable_thinking=args.enable_thinking)
    sampler = make_sampler(temp=args.temp, top_p=args.top_p)
    cache = model.make_cache()

    # --- Prefill ---
    slot_bank.stats.reset()
    t_pre0 = time.perf_counter()
    inp = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(inp, cache=cache)
    next_tok = int(sampler(logits[:, -1, :]).item())
    mx.eval(logits)
    t_prefill = time.perf_counter() - t_pre0
    prefill_stats = slot_bank.stats.summary()

    # --- Decode ---
    slot_bank.stats.reset()
    generated: list[int] = [next_tok]
    t_dec0 = time.perf_counter()

    for _ in range(args.max_tokens - 1):
        if next_tok in eos_ids:
            break
        step_inp = mx.array([[next_tok]], dtype=mx.int32)
        logits = model(step_inp, cache=cache)
        next_tok_arr = sampler(logits[:, -1, :])
        mx.eval(next_tok_arr)
        next_tok = int(next_tok_arr.item())
        generated.append(next_tok)

    t_decode = time.perf_counter() - t_dec0
    decode_stats = slot_bank.stats.summary()

    swap_after = get_swap_used_mib()
    swap_delta = (swap_after - swap_before) if (swap_before >= 0 and swap_after >= 0) else None
    active_mib = mx.get_active_memory() / MIB
    peak_mlx_mib = mx.get_peak_memory() / MIB
    peak_rss_mib = get_peak_rss_mib()

    n_gen = len(generated)
    decode_steps = max(1, n_gen - 1)
    decode_tps = decode_steps / t_decode if t_decode > 0 else 0.0
    prefill_tps = len(prompt_ids) / t_prefill if t_prefill > 0 else 0.0
    ssd_mib_per_tok = decode_stats["ssd_read_mib"] / decode_steps

    output_text = tokenizer.decode(generated)

    print("\n" + "=" * 74)
    print("Generated Output")
    print("=" * 74)
    print(output_text)

    print("\n" + "=" * 74)
    print("Qnow Phase 1 Baseline Benchmark Results")
    print("=" * 74)
    print(f"  RAM budget target      : {args.ram_budget:.1f} GiB ({args.policy.upper()}, {cap_per_layer} slots/layer)")
    print(f"  Prompt tokens          : {len(prompt_ids)} ({t_prefill:.2f}s | {prefill_tps:.2f} tok/s)")
    print(f"  Decode tokens          : {n_gen} ({t_decode:.2f}s | {decode_tps:.2f} tok/s)")
    print(f"  Decode cache hit rate  : {decode_stats['hit_rate_pct']:.2f}% "
          f"(hits={decode_stats['hits']}, misses={decode_stats['misses']})")
    print(f"  Avg pread() latency    : {decode_stats['avg_pread_ms']:.3f} ms/expert "
          f"({decode_stats['pread_calls']} calls, {decode_stats['pread_seconds']:.2f}s total)")
    print(f"  SSD read per token     : {ssd_mib_per_tok:.2f} MiB/tok ({decode_stats['ssd_read_mib']:.1f} MiB decode total)")
    print(f"  Slot bank resident     : {slot_bank.resident_slots}/{slot_bank.total_capacity_slots} slots "
          f"({slot_bank.resident_bytes / GIB:.2f} GiB)")
    print(f"  MLX active / peak mem  : {active_mib:,.1f} MiB ({active_mib / 1024:.2f} GiB) / "
          f"{peak_mlx_mib:,.1f} MiB ({peak_mlx_mib / 1024:.2f} GiB)")
    print(f"  Process peak RSS       : {peak_rss_mib:,.1f} MiB ({peak_rss_mib / 1024:.2f} GiB)")
    if swap_delta is not None:
        print(f"  macOS swap delta       : {swap_delta:+.2f} MiB (before={swap_before:.1f} MiB, after={swap_after:.1f} MiB)")

    if args.json_out is not None:
        payload = {
            "ram_budget_gib": args.ram_budget,
            "policy": args.policy,
            "lrfu_lambda": args.lrfu_lambda,
            "slots_per_layer": cap_per_layer,
            "io_threads": args.io_threads,
            "no_os_cache": not args.allow_os_cache,
            "mlx_cache_limit_mib": args.mlx_cache_limit,
            "backbone_stats": loaded.stats,
            "prompt_tokens": len(prompt_ids),
            "prefill_seconds": round(t_prefill, 3),
            "prefill_tok_s": round(prefill_tps, 2),
            "prefill_cache": prefill_stats,
            "decode_tokens": n_gen,
            "decode_seconds": round(t_decode, 3),
            "decode_tok_s": round(decode_tps, 2),
            "decode_cache": decode_stats,
            "ssd_mib_per_tok": round(ssd_mib_per_tok, 2),
            "mlx_active_mib": round(active_mib, 1),
            "mlx_peak_mib": round(peak_mlx_mib, 1),
            "peak_rss_mib": round(peak_rss_mib, 1),
            "swap_before_mib": round(swap_before, 2),
            "swap_after_mib": round(swap_after, 2),
            "swap_delta_mib": round(swap_delta, 2) if swap_delta is not None else None,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved metrics JSON to {args.json_out}")

    store.close()


if __name__ == "__main__":
    main()
