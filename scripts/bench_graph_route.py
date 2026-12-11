"""Cold-cache greedy parity and throughput comparison. Run as a module from repo root."""
import argparse
import json
import os
import subprocess
import sys


def run(args):
    from qnow.server import QnowEngine, ServerConfig
    engine = QnowEngine(ServerConfig(ram_budget_gib=args.budget, use_mtp=not args.no_mtp))
    try:
        prompt, _ = engine.format_chat_prompt(
            [{"role": "user", "content": "Find all integers n where n^2 + 20n + 11 is a square."}],
            enable_thinking=True,
        )
        tokens = []
        for event in engine.stream_tokens(prompt, max_tokens=args.tokens, temperature=0):
            if event["type"] == "token":
                tokens.append(event["token_id"])
            elif event["type"] == "done":
                print("RESULT " + json.dumps([tokens, event["timings"]]))
    finally:
        engine.close()


def compare():
    baseline = None
    for mode in ("0", "1"):
        result = subprocess.run(
            [sys.executable, "-m", "scripts.bench_graph_route", "--worker", *sys.argv[1:]],
            env={**os.environ, "QNOW_GRAPH_ROUTE": mode}, text=True, stdout=subprocess.PIPE,
            check=True,
        )
        if mode == "1" and "Graph routing enabled" not in result.stdout:
            raise RuntimeError("Graph path was not exercised")
        line = next(s for s in result.stdout.splitlines() if s.startswith("RESULT "))
        tokens, timing = json.loads(line[7:])
        if len(tokens) < 2:
            raise RuntimeError("No decode steps to compare")
        print(f"QNOW_GRAPH_ROUTE={mode} {len(tokens)} tokens", timing, flush=True)
        if baseline is None:
            baseline = tokens
        elif tokens != baseline:
            i = next((i for i, (x, y) in enumerate(zip(tokens, baseline)) if x != y),
                     min(len(tokens), len(baseline)))
            raise RuntimeError(f"Token mismatch at position {i}")
    print("Exact token parity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--no-mtp", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run(args)
    else:
        compare()
