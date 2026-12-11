"""Command-line interface for Qnow (`qnow run "..."` and `qnow serve --ram-budget 8G`)."""

from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
from pathlib import Path
import re
import subprocess
import sys
from typing import TextIO

from qnow.server import QnowEngine, ServerConfig, ThinkStreamParser, parse_ram_budget, serve

MIB = 1024**2


def _get_swap_used_mib() -> float:
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    except Exception:
        return -1.0
    m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
    if not m:
        return -1.0
    val = float(m.group(1))
    return val * 1024.0 if m.group(2) == "G" else val


def _add_engine_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument(
        "--ram-budget",
        type=str,
        default="6G",
        help="Resident RAM budget: '6G' (multitasking, ~6.9 tok/s) or '8G' (peak ~8.7 tok/s on 16 GB Mac)",
    )
    sp.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit"),
        help="Path to Qwen4-35B-A3B-MLX-4bit directory",
    )
    sp.add_argument(
        "--experts-dir",
        type=Path,
        default=Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit-experts"),
        help="Path to repacked per-layer experts directory",
    )
    sp.add_argument(
        "--predictors-dir",
        type=Path,
        default=Path("artifacts/predictors"),
        help="Directory containing Phase 3 predictor weights (.npz)",
    )
    sp.add_argument(
        "--phase2-cache-json",
        type=Path,
        default=Path("artifacts/phase2_cache_sim.json"),
        help="Phase 2 cache_sim JSON with per-layer non-uniform slot allocations",
    )
    sp.add_argument(
        "--policy",
        type=str,
        default="auto",
        choices=["auto", "learned", "lrfu", "s3fifo", "lru"],
        help="Expert cache eviction policy (default: auto -> learned if weights exist)",
    )
    sp.add_argument("--no-non-uniform", action="store_true", help="Disable Phase 2 non-uniform per-layer quotas")
    sp.add_argument(
        "--graph-route", action=argparse.BooleanOptionalAction,
        help="Use MLX CPU-stream routing for eligible layers (default on, overrides QNOW_GRAPH_ROUTE)",
    )
    sp.add_argument("--no-mtp", action="store_true", help="Disable Live MTP speculative decoding")
    sp.add_argument("--draft-k", type=int, default=3, help="MTP draft length k* (default: 3)")
    sp.add_argument(
        "--prefetch",
        action="store_true",
        help="Enable Goal #1 async prefetch (recommended only with --no-mtp)",
    )
    sp.add_argument("--prefetch-depth", type=int, default=2, choices=[1, 2])
    sp.add_argument("--prefetch-m", type=int, default=8)
    sp.add_argument("--w-ctx", type=float, default=0.6)
    sp.add_argument(
        "--eviction-refresh-interval",
        type=int,
        default=8,
        help="Re-evaluate learned eviction EMA head every N evictions per layer (default: 8)",
    )
    sp.add_argument("--io-threads", type=int, default=8)
    sp.add_argument("--allow-os-cache", action="store_true", help="Allow macOS page cache on expert files")
    sp.add_argument("--mlx-cache-limit", type=int, default=256)


def _config_from_args(args: argparse.Namespace) -> ServerConfig:
    return ServerConfig(
        model_dir=args.model_dir,
        experts_dir=args.experts_dir,
        predictors_dir=args.predictors_dir,
        phase2_cache_json=args.phase2_cache_json,
        model_id=getattr(args, "model_id", "qwen4-35b-a3b-qnow"),
        ram_budget_gib=parse_ram_budget(args.ram_budget),
        policy=args.policy,
        use_non_uniform=not args.no_non_uniform,
        use_mtp=not args.no_mtp,
        graph_route=args.graph_route,
        draft_k=args.draft_k,
        use_prefetch=args.prefetch,
        prefetch_depth=args.prefetch_depth,
        prefetch_m=args.prefetch_m,
        w_ctx=args.w_ctx,
        eviction_refresh_interval=args.eviction_refresh_interval,
        io_threads=args.io_threads,
        allow_os_cache=args.allow_os_cache,
        mlx_cache_limit_mib=args.mlx_cache_limit,
        host=getattr(args, "host", "127.0.0.1"),
        port=getattr(args, "port", 8080),
    )


def run_inline(args: argparse.Namespace) -> None:
    """Run a single prompt inline, streaming tokens to stdout and printing stats at the end."""
    try:
        trace_file = args.record_tui.open("x", encoding="utf-8") if args.record_tui else nullcontext()
    except OSError as exc:
        raise SystemExit(f"qnow: could not open TUI recording: {exc}") from exc
    with trace_file as trace:
        _run_inline(args, trace)


def _run_inline(args: argparse.Namespace, trace: TextIO | None) -> None:
    import mlx.core as mx

    swap_before = _get_swap_used_mib()
    cfg = _config_from_args(args)
    engine = QnowEngine(cfg)

    try:
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": args.prompt})

        prompt_ids, starts_in_think = engine.format_chat_prompt(
            messages, enable_thinking=args.think
        )
        live = None
        if args.tui or trace is not None:
            from qnow.tui import LiveStats

            live = LiveStats(
                engine.slot_bank, engine.prefetcher, len(prompt_ids),
                args.max_tokens, cfg.ram_budget_gib, dashboard=args.tui, trace=trace,
            )
        stream = engine.stream_tokens(
            prompt_ids, max_tokens=args.max_tokens, temperature=args.temp, top_p=args.top_p, live=live,
        )
        if args.tui:
            from qnow.tui import run_dashboard

            try:
                with closing(stream):
                    run_dashboard(live, stream, starts_in_think=starts_in_think)
            except KeyboardInterrupt:
                print("[Interrupted]")
            return

        parser = ThinkStreamParser(initially_in_think=starts_in_think)
        printed_think_header = False
        printed_answer_header = False
        done_ev: dict = {}

        print("\n" + "-" * 72, flush=True)
        try:
            with closing(stream):
                for ev in stream:
                    if ev["type"] == "done":
                        done_ev = ev
                        break
                    c_out, r_out = parser.feed(ev["text"])
                    if r_out:
                        if not printed_think_header:
                            sys.stdout.write("\033[2m<think>\n")
                            printed_think_header = True
                        sys.stdout.write(r_out)
                        sys.stdout.flush()
                    if c_out:
                        if printed_think_header and not printed_answer_header:
                            sys.stdout.write("\n</think>\033[0m\n\n")
                            printed_answer_header = True
                        sys.stdout.write(c_out)
                        sys.stdout.flush()

            c_rem, r_rem = parser.flush()
            if r_rem:
                sys.stdout.write(r_rem)
            if printed_think_header and not printed_answer_header:
                sys.stdout.write("\n</think>\033[0m\n")
            if c_rem:
                sys.stdout.write(c_rem)
            sys.stdout.write("\n")
            sys.stdout.flush()
        except KeyboardInterrupt:
            if printed_think_header and not printed_answer_header:
                sys.stdout.write("\033[0m")
            sys.stdout.write("\n[Interrupted]\n")
            sys.stdout.flush()

        # Print stats footer
        timings = done_ev.get("timings") or {}
        swap_after = _get_swap_used_mib()
        swap_delta = (
            (swap_after - swap_before) if (swap_before >= 0 and swap_after >= 0) else None
        )
        active_gib = mx.get_active_memory() / (1024**3)
        peak_gib = mx.get_peak_memory() / (1024**3)

        print("-" * 72)
        print(
            f"  Prompt : {done_ev.get('prompt_tokens', len(prompt_ids))} toks "
            f"({timings.get('prefill_seconds', 0):.2f}s | {timings.get('prefill_tok_s', 0):.2f} tok/s)"
        )
        print(
            f"  Decode : {done_ev.get('completion_tokens', 0)} toks "
            f"({timings.get('decode_seconds', 0):.2f}s | {timings.get('decode_tok_s', 0):.2f} tok/s)"
        )
        mtp_acc = timings.get("mtp_acceptance_rate_pct")
        mtp_str = f" | MTP accept: {mtp_acc:.1f}%" if mtp_acc is not None else ""
        print(
            f"  Cache  : hit={timings.get('cache_hit_rate_pct', 0):.2f}%{mtp_str} | "
            f"policy={engine.slot_bank.policy_name}"
        )
        swap_str = f" | swap delta: {swap_delta:+.1f} MiB" if swap_delta is not None else ""
        print(f"  Memory : MLX active={active_gib:.2f} GiB / peak={peak_gib:.2f} GiB{swap_str}")
        print("-" * 72)
    finally:
        engine.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qnow",
        description="Qnow — SSD-backed MoE inference engine for Qwen4-35B-A3B on Apple Silicon",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- `qnow run "prompt"` (aliases: ask, gen) ---
    rp = sub.add_parser(
        "run",
        aliases=["ask", "gen"],
        help="Run a prompt inline, stream output to stdout, and print stats at the end",
    )
    rp.add_argument("prompt", type=str, help="Input prompt string")
    rp.add_argument("--system", type=str, default=None, help="Optional system prompt")
    rp.add_argument("--max-tokens", type=int, default=512, help="Max new tokens (default: 512)")
    rp.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 = greedy + Live MTP)")
    rp.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling (default: 0.95)")
    rp.add_argument("--think", action="store_true", help="Enable Qwen4 <think> reasoning mode")
    rp.add_argument("--tui", action="store_true", help="Show a live terminal dashboard for inference and expert routing")
    rp.add_argument(
        "--record-tui", type=Path, metavar="FILE",
        help="Record all layer lookups and generated tokens to a new JSONL file, with or without --tui",
    )
    _add_engine_args(rp)

    # --- `qnow serve` ---
    sp = sub.add_parser(
        "serve",
        help="Start the OpenAI-compatible /v1 local inference server",
    )
    sp.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    sp.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    sp.add_argument(
        "--model-id",
        type=str,
        default="qwen4-35b-a3b-qnow",
        help="Model ID exposed at /v1/models (default: qwen4-35b-a3b-qnow)",
    )
    _add_engine_args(sp)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        serve(_config_from_args(args))
    elif args.command in ("run", "ask", "gen"):
        if args.tui and not (sys.stdin.isatty() and sys.stdout.isatty()):
            parser.error("--tui requires an interactive terminal")
        run_inline(args)


if __name__ == "__main__":
    main()
