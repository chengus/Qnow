#!/usr/bin/env python3
"""Phase 2 Task 1 — Routing & Dense `int8` Hidden-State Trace Collector.

Runs Qnow's Phase 1 SSD-streaming Qwen4-35B-A3B runtime across a diverse
multi-domain workload (`code`, `tech_chat`, `math_think`, `long_prose`) and
writes resumable, split shards:
  - `router_weights.npz`: `[40, 256, 2048]` float16 router matrices (40 MiB, once)
  - `routing/seq_XXXX.npz`: `top_k_ids` (uint8), `top_k_weights` (fp16),
    `token_ids` (int32), `is_decode` (uint8), `in_think` (uint8)
  - `hidden/seq_XXXX.npz`: dense (or strided) per-token `int8` hidden states
    `h_L` + `fp16` scales for all 40 layers
  - `manifest.jsonl`: per-sequence metadata, domain, train/val/test split, swap

Supports `--mode {hybrid, decode, prefill}` and clean `--resume` after Ctrl+C.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import sysconfig
import time
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from qnow.trace import (
    TraceCollector,
    attach_trace_hooks,
    export_router_weights,
    load_trace_manifest,
)

MIB = 1024**2
GIB = 1024**3

DOMAINS = ("code", "tech_chat", "math_think", "long_prose")


@dataclass(frozen=True)
class DecodePrompt:
    key: str
    domain: str
    enable_thinking: bool
    prompt: str


# 32 curated prompts (8 per domain) covering Python/C++/Rust/SQL code,
# technical systems Q&A, <think> math/logic reasoning, and long-form prose.
DECODE_PROMPTS: list[DecodePrompt] = [
    # --- code (8) ---
    DecodePrompt(
        "code_01",
        "code",
        False,
        "Implement a thread-safe, lock-free single-producer single-consumer (SPSC) ring buffer in modern C++20 with acquire/release atomics, cache-line padding to prevent false sharing, and a brief usage example.",
    ),
    DecodePrompt(
        "code_02",
        "code",
        False,
        "Write a production-quality Python `asyncio` rate-limited HTTP worker pool using a token bucket, bounded queues, exponential backoff with jitter, and graceful cancellation.",
    ),
    DecodePrompt(
        "code_03",
        "code",
        False,
        "Implement an in-memory B+ tree in Python supporting insert, search, range scan, and node splitting, with type annotations and a small self-test.",
    ),
    DecodePrompt(
        "code_04",
        "code",
        False,
        "Write a Rust implementation of an LRU cache backed by an arena-allocated doubly linked list and a `HashMap`, avoiding `unsafe` code, with unit tests.",
    ),
    DecodePrompt(
        "code_05",
        "code",
        False,
        "Implement a minimal SQLite-style write-ahead log (WAL) and crash-recovery reader in Python with CRC32 checksums, frame headers, and checkpoint compaction.",
    ),
    DecodePrompt(
        "code_06",
        "code",
        False,
        "Write a C++20 SIMD-friendly matrix-vector multiplication routine for 4-bit group-quantized affine weights (`group_size=64`), explaining the memory layout and unrolling strategy.",
    ),
    DecodePrompt(
        "code_07",
        "code",
        False,
        "Write a Python recursive-descent parser and bytecode VM for a small expression language with variables, conditionals, closures, and short-circuit boolean operators.",
    ),
    DecodePrompt(
        "code_08",
        "code",
        False,
        "Design and write a PostgreSQL schema and optimized SQL queries (using CTEs, window functions, and partial indexes) for a multi-tenant time-series metrics ingestion and rollup service.",
    ),
    # --- tech_chat (8) ---
    DecodePrompt(
        "tech_01",
        "tech_chat",
        False,
        "Explain how Apple Silicon's unified memory architecture differs from discrete GPU PCIe systems for SSD-backed LLM inference, including Metal wired memory limits, DMA contention, and macOS page cache double-buffering.",
    ),
    DecodePrompt(
        "tech_02",
        "tech_chat",
        False,
        "Compare LRU, LRFU, ARC, and S3-FIFO cache replacement algorithms for workloads with mixed scan traffic and Zipfian hot sets. When does each policy fail?",
    ),
    DecodePrompt(
        "tech_03",
        "tech_chat",
        False,
        "Walk through the Raft consensus algorithm's leader election, log replication, safety proof sketch, and how joint consensus handles cluster membership changes.",
    ),
    DecodePrompt(
        "tech_04",
        "tech_chat",
        False,
        "Explain how modern NVMe SSDs work internally: NAND pages vs erase blocks, FTL mapping tables, write amplification, read disturb, and why read-only streaming causes negligible wear.",
    ),
    DecodePrompt(
        "tech_05",
        "tech_chat",
        False,
        "Compare Gated DeltaNet (linear recurrent attention) and Grouped-Query Full Attention in hybrid transformer architectures: memory scaling, state capacity, retrieval trade-offs, and prefill vs decode bottlenecks.",
    ),
    DecodePrompt(
        "tech_06",
        "tech_chat",
        False,
        "Explain how speculative decoding and Multi-Token Prediction (MTP) work mathematically, why rejection sampling preserves the exact target distribution, and how acceptance rate interacts with batch verification cost.",
    ),
    DecodePrompt(
        "tech_07",
        "tech_chat",
        False,
        "Explain MVCC (Multi-Version Concurrency Control) in PostgreSQL vs MySQL InnoDB: tuple visibility rules, vacuuming vs undo logs, snapshot isolation, and write skew anomalies.",
    ),
    DecodePrompt(
        "tech_08",
        "tech_chat",
        False,
        "Give a detailed guide to debugging high tail latency (p99) in a Linux microservice: cover CPU throttling, lock contention, epoll/io_uring, page faults, and eBPF profiling tools.",
    ),
    # --- math_think (8, enable_thinking=True) ---
    DecodePrompt(
        "math_01",
        "math_think",
        True,
        "Find all positive integers n such that n^2 + 20n + 11 is a perfect square. Show your complete reasoning and verify every solution.",
    ),
    DecodePrompt(
        "math_02",
        "math_think",
        True,
        "A fair die is rolled repeatedly until the sum of the last two rolls is 7, or until two consecutive 6s appear. What is the expected number of rolls? Derive the exact fraction.",
    ),
    DecodePrompt(
        "math_03",
        "math_think",
        True,
        "Prove that for any positive real numbers a, b, c with abc = 1, we have a/(a^2 + 2) + b/(b^2 + 2) + c/(c^2 + 2) <= 1. Identify all equality cases.",
    ),
    DecodePrompt(
        "math_04",
        "math_think",
        True,
        "How many ways are there to tile a 3 x 10 rectangle with 1 x 2 dominoes? Derive the recurrence relation and compute the exact integer answer.",
    ),
    DecodePrompt(
        "math_05",
        "math_think",
        True,
        "Let A be an n x n real symmetric matrix with eigenvalues in [-1, 1]. Prove that ||A^k - A^(k+2)||_2 <= 2 / (k + 1) or find the sharpest bound as a function of k.",
    ),
    DecodePrompt(
        "math_06",
        "math_think",
        True,
        "Suppose 256 experts are selected top-8 uniformly at random per token, and a cache holds C slots with LRU replacement. Derive an approximate closed-form expression for the steady-state hit rate and compare it against a Zipf(s=1.0) expert distribution.",
    ),
    DecodePrompt(
        "math_07",
        "math_think",
        True,
        "In a tournament of 16 players, every pair plays once with no draws. Prove that there exists a Hamiltonian directed path, and determine the minimum possible number of 3-cycles if every player wins at least 5 games.",
    ),
    DecodePrompt(
        "math_08",
        "math_think",
        True,
        "Evaluate the definite integral from 0 to pi/2 of ln(sin(x)) dx using two different methods (symmetry/substitution and Riemann sums or Fourier series), and check the numerical sign.",
    ),
    # --- long_prose (8) ---
    DecodePrompt(
        "prose_01",
        "long_prose",
        False,
        "Write a detailed, well-structured essay on the history of photolithography in semiconductor manufacturing, from early contact printers to extreme ultraviolet (EUV) systems, explaining both the physics breakthroughs and supply-chain economics.",
    ),
    DecodePrompt(
        "prose_02",
        "long_prose",
        False,
        "Write an engaging long-form narrative explaining how marine chronometers solved the longitude problem in the 18th century, focusing on John Harrison's engineering iterations and the political resistance from the Board of Longitude.",
    ),
    DecodePrompt(
        "prose_03",
        "long_prose",
        False,
        "Write a thorough overview of how human languages evolve over centuries: phonological shifts, grammaticalization, borrowing, creolization, and how comparative linguists reconstruct proto-languages.",
    ),
    DecodePrompt(
        "prose_04",
        "long_prose",
        False,
        "Write a detailed essay on the architecture and engineering of ancient Roman concrete harbors, explaining the pozzolanic chemistry that makes them grow stronger in seawater over millennia.",
    ),
    DecodePrompt(
        "prose_05",
        "long_prose",
        False,
        "Write a comprehensive analysis of how deep-sea hydrothermal vent ecosystems function without sunlight, tracing chemosynthesis from mineral-rich plumes to giant tube worms and evolutionary theories on the origin of life.",
    ),
    DecodePrompt(
        "prose_06",
        "long_prose",
        False,
        "Write a thoughtful essay on the interplay between musical temperament systems (Pythagorean tuning, meantone, well temperament, and 12-tone equal temperament) and the evolution of Western harmonic composition.",
    ),
    DecodePrompt(
        "prose_07",
        "long_prose",
        False,
        "Write a long-form explanation of how global atmospheric circulation cells (Hadley, Ferrel, Polar) and ocean thermohaline currents interact to shape regional climates and monsoon systems.",
    ),
    DecodePrompt(
        "prose_08",
        "long_prose",
        False,
        "Write an analytical essay on the design of resilient urban transit networks, comparing radial hub-and-spoke systems, grid meshes, and polycentric rail rings with historical examples.",
    ),
]


# Built-in long-form math & prose seed texts for prefill fallback when no
# external --corpus-jsonl / --corpus-dir is provided.
_BUILTIN_PREFILL_SEEDS: dict[str, list[str]] = {
    "math_think": [
        (
            "Theorem (Belady's Optimal Page Replacement and Stack Distance). "
            "Consider a sequence of requests r_1, r_2, ..., r_T drawn from a universe U of N = 256 experts, "
            "served by a cache of capacity C < N. At step t, if r_t is absent from the cache, a miss occurs "
            "and an eviction victim v in the current cache must be chosen. Belady's MIN (OPT) algorithm evicts "
            "the cached item whose next request index tau(v, t) = min{s > t : r_s = v} (with min empty set = +infty) "
            "is maximized. Proof of optimality proceeds by an exchange argument: suppose an optimal offline schedule "
            "S* agrees with OPT on steps 1..t-1 and differs at step t by evicting u != v where tau(u, t) < tau(v, t). "
            "Construct S' by evicting v instead of u at step t. Between t and tau(u, t), S* and S' incur identical "
            "misses on all items except possibly u (which S' keeps, saving 1 miss at tau(u, t)) and v (which cannot "
            "be requested before tau(v, t) > tau(u, t)). At tau(u, t), S* must load u and evict some w; S' already "
            "holds u, so S' can mirror S*'s state at tau(v, t) with at most as many misses. By induction on t, OPT "
            "minimizes total misses across every prefix.\n\n"
            "Corollary (Batched MoE Expert Union under Multi-Token Prediction). "
            "In a Mixture-of-Experts layer with top-k routing (k = 8, N = 256), verifying m = k_draft + 1 tokens "
            "simultaneously requires the union U_t = union_{j=0}^{m-1} TopK(h_{t+j}). If expert activations follow "
            "a Zipf distribution p_i proportional to i^{-s}, the expected union size E[|U_t|] = sum_{i=1}^N (1 - (1 - q_i)^m), "
            "where q_i is the marginal inclusion probability of expert i in a single token's top-k set. "
            "As m increases from 1 to 5, the number of unique misses per accepted token drops sharply when experts "
            "exhibit temporal locality across adjacent tokens, until E[|U_t|] approaches cache capacity C and "
            "eviction thrashing begins. Measuring SSD bytes read per accepted token B(m) = (E[misses(U_t)] * 1.8125 MiB) / E[accepted(m)] "
            "directly reveals the optimal draft horizon m* for each memory tier C.\n\n"
            "Information-Theoretic Per-Layer Allocation. "
            "Let H_l = -sum_{i=1}^N p_{l,i} log_2 p_{l,i} be the empirical Shannon entropy of layer l's marginal "
            "expert distribution, and let M_l(C_l) denote layer l's miss rate as a function of its allocated slots C_l. "
            "Given a global slot budget sum_{l=1}^L C_l = C_total with C_l >= 8, the discrete convex optimization "
            "problem min sum_l M_l(C_l) is solved greedily by marginal miss-rate reduction (Lagrange multipliers): "
            "iteratively assign the next slot to argmax_l [M_l(C_l) - M_l(C_l + 1)]. Layers with concentrated heavy-tailed "
            "routing (lower entropy, steep miss-rate knee) gain disproportionately from extra slots compared to "
            "near-uniform high-entropy layers whose miss curve is nearly linear in C_l.\n"
        ),
        (
            "Analysis of Linear Attention (Gated DeltaNet) vs Softmax Full Attention. "
            "In a 3:1 hybrid transformer with 30 linear layers and 10 full-attention layers, each Gated DeltaNet "
            "layer maintains a fixed-size associative memory matrix S_t in R^{d_k x d_v} updated via the delta rule: "
            "S_t = alpha_t S_{t-1} + beta_t (v_t - S_{t-1}^T k_t) k_t^T, where alpha_t in (0, 1) is a data-dependent "
            "forget gate and beta_t in (0, 1) is a learning-rate gate. Rewriting the update in matrix form yields "
            "S_t = S_{t-1} (alpha_t I - beta_t k_t k_t^T) + beta_t v_t k_t^T, a rank-1 Householder-like contraction "
            "that selectively erases the previous value associated with key k_t before writing v_t. "
            "Unlike standard linear attention (which suffers from unbounded interference as sequence length grows), "
            "the delta rule performs online gradient descent on the squared-error retrieval objective "
            "L(S) = 1/2 ||S^T k_t - v_t||_2^2. Because S_t has constant memory footprint O(h * d_k * d_v) independent "
            "of context length (60 MiB across all 30 layers in float32), long-context KV growth is confined entirely "
            "to the 10 sparse full-attention layers (20 KiB/token in bf16).\n\n"
            "Symmetric Per-Token Quantization Error Bound. "
            "Let x in R^D be an RMS-normalized hidden vector with ||x||_2 = sqrt(D) and infinity norm M = ||x||_inf. "
            "Uniform symmetric int8 quantization with step size Delta = M / 127 rounds each coordinate x_j to "
            "x_hat_j = Delta * clip(round(x_j / Delta), -127, 127), introducing coordinate error |e_j| <= Delta / 2. "
            "Under the standard uniform quantization noise model e_j ~ Uniform(-Delta/2, Delta/2), the expected "
            "squared L2 distortion is E[||e||_2^2] = D * Delta^2 / 12 = D * M^2 / (12 * 127^2). "
            "For typical post-RMSNorm activations with crest factor M / rms(x) <= 6, the signal-to-quantization-noise "
            "ratio exceeds 35 dB (cosine similarity > 0.9998), preserving linear router rankings W x with >99.5% top-8 overlap.\n"
        ),
    ],
    "long_prose": [
        (
            "Across the history of computing, memory hierarchies have never been merely an implementation detail; "
            "they have repeatedly dictated which algorithms were practical and which remained theoretical curiosities. "
            "In the era of magnetic core memory and rotating drums, programmers carefully overlaid code segments so "
            "that the working set of an inner loop fit within a few kilobytes of fast storage. Decades later, virtual "
            "memory and operating-system page caches abstracted away the boundary between RAM and disk, allowing "
            "applications to address flat spaces far larger than physical memory. Yet whenever an application's access "
            "pattern diverges from the assumptions built into general-purpose OS heuristics—such as random, high-fanout "
            "reads over multi-gigabyte neural weight tables—generic paging degrades rapidly into thrashing.\n\n"
            "Sparse Mixture-of-Experts models present a remarkably clean instance of this classic systems tension. "
            "While a dense 35-billion-parameter model forces every token to traverse every weight matrix, a sparse "
            "model activates only a tiny fraction of its capacity per token—roughly three billion parameters out of "
            "thirty-five. The remaining parameters sit idle on any given step, waiting for the topic, syntax, or "
            "reasoning mode to shift. On a workstation with 16 gigabytes of unified memory, the entire dense backbone "
            "plus recurrent and attention state fits comfortably in under three gigabytes, leaving several gigabytes "
            "for a resident expert cache while the cold tail resides read-only on NVMe flash.\n\n"
            "What makes this workload uniquely amenable to learned systems optimization is that the model itself "
            "broadcasts rich internal signals before every cache lookup. The hidden state at layer L already encodes "
            "lexical identity, syntactic role, and discourse topic; the router at layer L+1 or L+2 is simply a linear "
            "projection of a closely related vector. Meanwhile, consecutive tokens in code, mathematics, or prose share "
            "strong thematic continuity, so the active set of experts drifts smoothly rather than jumping uniformly at "
            "random. By recording exact routing trajectories alongside compact hidden representations across diverse "
            "domains, we can measure the true theoretical limits of caching and prefetching before committing to any "
            "live runtime complexity.\n"
        ),
        (
            "In the autumn of 1735, John Harrison brought his first marine timekeeper—later known as H1—to London "
            "after years of solitary craftsmanship in Barrow-upon-Humber. Weighing over seventy pounds and built "
            "largely from lignum vitae, a self-lubricating tropical hardwood, the clock replaced the traditional "
            "pendulum with two linked bar balances designed to cancel out the pitching and rolling of a ship at sea. "
            "When tested aboard HMS Centurion on a voyage to Lisbon, H1 performed well enough to correct the ship's "
            "navigator by nearly sixty miles on the return approach to England. Yet Harrison himself was unsatisfied; "
            "he recognized that his design could be made smaller, less sensitive to centrifugal forces, and far more "
            "resistant to the wide temperature swings of tropical and northern waters.\n\n"
            "Over the next quarter century, Harrison built H2, spent nineteen years perfecting H3 with its bimetallic "
            "temperature-compensating strip and caged roller bearings, and finally achieved an unexpected conceptual "
            "leap with H4—a large silver pocket watch driven by a high-frequency balance wheel. The insight was "
            "profound: rather than fighting a ship's motion with massive counterbalanced frames, a tiny, rapidly "
            "oscillating balance wheel had high angular momentum relative to its mass and shrugged off external "
            "accelerations. On its 1761 transatlantic trial to Jamaica, H4 lost only five seconds over eighty-one "
            "days at sea, corresponding to a navigational error of roughly one nautical mile—far surpassing the "
            "Longitude Act's prize threshold of thirty miles.\n\n"
            "The story of the marine chronometer illustrates a recurring pattern in engineering: an initial "
            "breakthrough often comes from carefully measuring where errors actually accumulate, rather than "
            "optimizing the most visible component. Once temperature drift, friction, and shock sensitivity were "
            "quantified separately, each could be addressed with a targeted mechanism, turning a seemingly "
            "impossible scientific problem into a reliable everyday instrument.\n"
        ),
    ],
}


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


def resolve_think_token_ids(tokenizer: Any) -> tuple[int | None, int | None]:
    """Best-effort lookup of `<think>` and `</think>` special token IDs."""
    start_id: int | None = None
    end_id: int | None = None
    for tag, is_start in (("<think>", True), ("</think>", False)):
        try:
            ids = tokenizer.encode(tag, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(tag)
        if len(ids) == 1:
            if is_start:
                start_id = int(ids[0])
            else:
                end_id = int(ids[0])
    return start_id, end_id


def compute_in_think_mask(
    token_ids: list[int],
    think_start_id: int | None,
    think_end_id: int | None,
) -> list[int]:
    """Return 0/1 mask marking tokens inside `<think>...</think>` spans."""
    if think_start_id is None or think_end_id is None:
        return [0] * len(token_ids)
    mask: list[int] = []
    active = 0
    for tid in token_ids:
        if tid == think_start_id:
            active = 1
            mask.append(1)
        elif tid == think_end_id:
            mask.append(1)
            active = 0
        else:
            mask.append(active)
    return mask


def assign_split(domain_seq_index: int) -> str:
    """Deterministic stratified 80/10/10 train/val/test split per domain."""
    r = domain_seq_index % 10
    if r == 8:
        return "val"
    if r == 9:
        return "test"
    return "train"


def _classify_extension(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".py", ".c", ".cc", ".cpp", ".h", ".hpp", ".rs", ".js", ".ts", ".go", ".sql"}:
        return "code"
    if ext in {".md", ".rst"}:
        return "tech_chat"
    return "long_prose"


def load_prefill_documents(
    *,
    corpus_jsonl: Path | None,
    corpus_dir: Path | None,
    repo_root: Path,
) -> list[tuple[str, str, str]]:
    """Return list of `(source_key, domain, text)` documents for chunked prefill replay."""
    docs: list[tuple[str, str, str]] = []

    if corpus_jsonl is not None:
        with corpus_jsonl.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = str(obj.get("text", "")).strip()
                if len(text) < 200:
                    continue
                domain = str(obj.get("domain", "long_prose"))
                if domain not in DOMAINS:
                    domain = "long_prose"
                docs.append((f"jsonl:{idx:05d}", domain, text))
        return docs

    if corpus_dir is not None:
        exts = {".py", ".c", ".cc", ".cpp", ".h", ".hpp", ".rs", ".js", ".ts", ".go", ".sql", ".md", ".rst", ".txt"}
        for p in sorted(corpus_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in p.parts):
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                continue
            if len(text) >= 400:
                docs.append((f"dir:{p.relative_to(corpus_dir)}", _classify_extension(p), text))
        return docs

    # Automatic zero-download fallback: balanced mix of local code, docs, math, and prose
    by_domain: dict[str, list[tuple[str, str, str]]] = {d: [] for d in DOMAINS}

    # 1. Local repo code & markdown docs
    for p in sorted(repo_root.rglob("*")):
        if not p.is_file():
            continue
        if any(part in {".git", ".venv", "__pycache__", "artifacts"} for part in p.parts):
            continue
        if p.suffix.lower() not in {".py", ".md"}:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if len(text) >= 400:
            dom = "code" if p.suffix.lower() == ".py" else "tech_chat"
            by_domain[dom].append((f"repo:{p.relative_to(repo_root)}", dom, text))

    # 2. Python stdlib .py modules (diverse real-world systems/networking/data code)
    stdlib_dir = Path(sysconfig.get_paths()["stdlib"])
    preferred_stdlib = [
        "asyncio/tasks.py",
        "asyncio/streams.py",
        "collections/__init__.py",
        "concurrent/futures/thread.py",
        "dataclasses.py",
        "difflib.py",
        "fractions.py",
        "heapq.py",
        "http/client.py",
        "inspect.py",
        "ipaddress.py",
        "json/decoder.py",
        "pathlib/__init__.py",
        "pathlib/_local.py",
        "statistics.py",
        "tarfile.py",
        "threading.py",
        "typing.py",
        "urllib/parse.py",
        "zipfile/__init__.py",
    ]
    for rel in preferred_stdlib:
        p = stdlib_dir / rel
        if p.is_file():
            try:
                text = p.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                continue
            if len(text) >= 1000:
                by_domain["code"].append((f"stdlib:{rel}", "code", text))

    # 3. Markdown / technical docs from installed site-packages (README / docs)
    purelib = Path(sysconfig.get_paths()["purelib"])
    if purelib.is_dir():
        md_count = 0
        for p in sorted(purelib.glob("*/*.md")):
            try:
                text = p.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                continue
            if len(text) >= 1200:
                by_domain["tech_chat"].append((f"pkgdoc:{p.parent.name}/{p.name}", "tech_chat", text))
                md_count += 1
                if md_count >= 16:
                    break

    # 4. Built-in math & long_prose seeds (paired with decode prompts for variety)
    for dom, texts in _BUILTIN_PREFILL_SEEDS.items():
        for i, txt in enumerate(texts):
            by_domain[dom].append((f"builtin:{dom}_{i:02d}", dom, txt))

    # Round-robin interleave across domains so every prefix is balanced
    max_len = max((len(v) for v in by_domain.values()), default=0)
    for idx in range(max_len):
        for dom in DOMAINS:
            if idx < len(by_domain[dom]):
                docs.append(by_domain[dom][idx])
    return docs


def slice_prefill_sequences(
    tokenizer: Any,
    docs: list[tuple[str, str, str]],
    *,
    seq_len: int,
    min_seq_len: int = 256,
) -> list[tuple[str, str, list[int]]]:
    """Tokenize documents and pack/slice into causal sequences of up to `seq_len` tokens."""
    sequences: list[tuple[str, str, list[int]]] = []
    for source_key, domain, text in docs:
        toks = tokenizer.encode(text)
        if len(toks) < min_seq_len:
            continue
        if len(toks) <= seq_len:
            sequences.append((f"{source_key}#0", domain, list(toks)))
        else:
            part = 0
            for start in range(0, len(toks), seq_len):
                chunk = toks[start : start + seq_len]
                if len(chunk) >= min_seq_len:
                    sequences.append((f"{source_key}#{part}", domain, list(chunk)))
                    part += 1
    return sequences


def append_manifest(manifest_path: Path, entry: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()
        os.fsync(f.fileno())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qnow Phase 2 Task 1: Collect MoE routing & dense int8 hidden-state traces"
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit"),
        help="Path to local Qwen4-35B-A3B-MLX-4bit checkpoint",
    )
    parser.add_argument(
        "--experts-dir",
        type=Path,
        default=Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit-experts"),
        help="Path to repacked per-layer experts directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/traces/v1_dense"),
        help="Output directory for trace shards and manifest",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=["hybrid", "decode", "prefill"],
        help="Collection mode: hybrid (decode + prefill), decode only, or prefill only",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=50_000,
        help="Total tokens to collect across all sequences (default: 50000)",
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        default=12_000,
        help="Target autoregressive decode tokens in hybrid mode (default: 12000)",
    )
    parser.add_argument(
        "--max-gen-tokens",
        type=int,
        default=512,
        help="Max generated tokens per decode prompt (default: 512)",
    )
    parser.add_argument(
        "--prefill-seq-len",
        type=int,
        default=2048,
        help="Max tokens per prefill replay sequence (default: 2048)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="Causal chunk size for prefill replay forward passes (default: 256)",
    )
    parser.add_argument(
        "--hidden-stride",
        type=int,
        default=1,
        help="Hidden-state sampling stride (1 = dense 100%%, 0 = disable hidden states)",
    )
    parser.add_argument(
        "--hidden-window",
        type=int,
        default=1,
        help="Consecutive window length when --hidden-stride > 1 (e.g. window=5, stride=40)",
    )
    parser.add_argument(
        "--corpus-jsonl",
        type=Path,
        default=None,
        help="Optional JSONL corpus ({'text': ..., 'domain': ...}) for prefill replay",
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=None,
        help="Optional directory of source/doc files for prefill replay",
    )
    parser.add_argument(
        "--ram-budget",
        type=float,
        default=6.0,
        help="Target resident RAM cap in GiB (default: 6.0)",
    )
    parser.add_argument(
        "--slots-per-layer",
        type=int,
        default=None,
        help="Optional explicit slots/layer override",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default="lrfu",
        choices=["lru", "lrfu"],
        help="Expert slot-bank eviction policy during collection (default: lrfu)",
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
        help="Disable macOS F_NOCACHE on expert .bin files",
    )
    parser.add_argument(
        "--mlx-cache-limit",
        type=int,
        default=256,
        help="Cap MLX freed-buffer cache in MiB (default: 256)",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.6,
        help="Sampling temperature for autoregressive decode (default: 0.6)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p sampling parameter for decode (default: 0.95)",
    )
    parser.add_argument(
        "--max-swap-delta-mib",
        type=float,
        default=1024.0,
        help="Abort cleanly if macOS swap grows by more than this many MiB (0 = disable)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing trace directory, skipping completed sequences",
    )
    args = parser.parse_args()

    # Lazy MLX imports so `--help` works even without Metal
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler

    from qnow.cache import ExpertSlotBank, ExpertStore
    from qnow.loader import load_backbone
    from qnow.moe_block import attach_slot_bank

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    existing = load_trace_manifest(out_dir) if args.resume else []
    if not args.resume and manifest_path.exists():
        raise FileExistsError(
            f"{manifest_path} already exists. Pass --resume to continue or choose a new --out-dir."
        )

    completed_sources = {(e["mode"], e.get("source", "")) for e in existing}
    next_seq_id = (max(e["seq_id"] for e in existing) + 1) if existing else 0
    domain_counts: dict[str, int] = {d: 0 for d in DOMAINS}
    for e in existing:
        dom = e.get("domain", "long_prose")
        domain_counts[dom] = domain_counts.get(dom, 0) + 1

    total_tokens_done = sum(int(e["num_tokens"]) for e in existing)
    decode_tokens_done = sum(int(e.get("decode_tokens", 0)) for e in existing)
    total_routing_bytes = sum(int(e.get("routing_bytes", 0)) for e in existing)
    total_hidden_bytes = sum(int(e.get("hidden_bytes", 0)) for e in existing)

    if total_tokens_done >= args.target_tokens:
        print(
            f"Target already met ({total_tokens_done:,} >= {args.target_tokens:,} tokens) in {out_dir}."
        )
        return

    # Graceful Ctrl+C handling
    stop_requested = False

    def _on_sigint(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        if stop_requested:
            print("\nSecond Ctrl+C received — exiting immediately.")
            sys.exit(130)
        stop_requested = True
        print("\nCtrl+C received — will stop cleanly after current sequence completes...")

    signal.signal(signal.SIGINT, _on_sigint)

    swap_start = get_swap_used_mib()
    swap_steady_base: float | None = None
    mx.set_cache_limit(args.mlx_cache_limit * MIB)
    mx.reset_peak_memory()

    print(f"Loading resident backbone from {args.model_dir} ...")
    loaded = load_backbone(args.model_dir, load_tokenizer=True)
    model = loaded.model
    tokenizer = loaded.tokenizer

    num_layers = len(model.layers)
    hidden_dim = int(loaded.config.get("text_config", loaded.config).get("hidden_size", 2048))
    top_k = int(loaded.config.get("text_config", loaded.config).get("num_experts_per_tok", 8))

    # Export router weights once (40 MiB)
    router_path = out_dir / "router_weights.npz"
    if not router_path.exists():
        print(f"Exporting router weights ({num_layers} layers) -> {router_path} ...")
        export_router_weights(model, router_path)

    # Write run config metadata
    cfg_path = out_dir / "config.json"
    if not cfg_path.exists():
        cfg_payload = {
            "model_dir": str(args.model_dir),
            "experts_dir": str(args.experts_dir),
            "num_layers": num_layers,
            "hidden_dim": hidden_dim,
            "top_k": top_k,
            "mode": args.mode,
            "target_tokens": args.target_tokens,
            "decode_tokens_target": args.decode_tokens,
            "hidden_stride": args.hidden_stride,
            "hidden_window": args.hidden_window,
            "ram_budget_gib": args.ram_budget,
            "policy": args.policy,
            "domains": list(DOMAINS),
        }
        cfg_path.write_text(json.dumps(cfg_payload, indent=2) + "\n", encoding="utf-8")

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

    collector = TraceCollector(
        num_layers=num_layers,
        top_k=top_k,
        hidden_dim=hidden_dim,
        hidden_stride=args.hidden_stride,
        hidden_window=args.hidden_window,
    )
    attach_trace_hooks(model, collector)

    eos_raw = loaded.config.get("eos_token_id", [])
    eos_ids = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(tokenizer.eos_token_id)

    think_start_id, think_end_id = resolve_think_token_ids(tokenizer)
    sampler = make_sampler(temp=args.temp, top_p=args.top_p)

    cap_per_layer = next(iter(slot_bank.capacities.values()))
    print(
        f"Ready: mode={args.mode} | target={args.target_tokens:,} toks | "
        f"hidden_stride={args.hidden_stride} | slots={cap_per_layer}/layer "
        f"({slot_bank.total_capacity_bytes / GIB:.2f} GiB) | "
        f"resumed={len(existing)} seqs ({total_tokens_done:,} toks)"
    )

    def _check_swap_guard() -> bool:
        nonlocal swap_steady_base
        if args.max_swap_delta_mib <= 0:
            return False
        cur = get_swap_used_mib()
        if cur < 0:
            return False
        # First sequence warms up the fixed-size slot bank (~2.6 GiB) + backbone (~2.8 GiB),
        # which causes macOS to page out idle background apps once. Anchor the guard
        # after warmup so it catches true steady-state swap growth / leaks.
        if swap_steady_base is None:
            swap_steady_base = cur
            return False
        steady_delta = cur - swap_steady_base
        if steady_delta > args.max_swap_delta_mib:
            print(
                f"\n[SWAP GUARD] Steady-state macOS swap grew by +{steady_delta:.1f} MiB "
                f"since warmup (limit {args.max_swap_delta_mib:.1f} MiB). Stopping cleanly."
            )
            return True
        return False

    # ------------------------------------------------------------------
    # Stage 1: Autoregressive Decode Suite
    # ------------------------------------------------------------------
    decode_budget = (
        args.target_tokens
        if args.mode == "decode"
        else (args.decode_tokens if args.mode == "hybrid" else 0)
    )

    if decode_budget > 0 and decode_tokens_done < decode_budget and total_tokens_done < args.target_tokens:
        print(f"\n--- Stage 1: Autoregressive Decode (target={decode_budget:,} decode toks) ---")
        prompt_round = 0
        while (
            not stop_requested
            and decode_tokens_done < decode_budget
            and total_tokens_done < args.target_tokens
        ):
            for dp in DECODE_PROMPTS:
                if (
                    stop_requested
                    or decode_tokens_done >= decode_budget
                    or total_tokens_done >= args.target_tokens
                ):
                    break
                source_key = f"{dp.key}_r{prompt_round}"
                if ("decode", source_key) in completed_sources:
                    continue

                prompt_ids = build_prompt_tokens(
                    tokenizer, dp.prompt, enable_thinking=dp.enable_thinking
                )
                remaining_total = args.target_tokens - total_tokens_done
                remaining_dec = decode_budget - decode_tokens_done
                max_steps = min(args.max_gen_tokens, max(1, remaining_dec), max(1, remaining_total - len(prompt_ids)))

                cache = model.make_cache()
                collector.begin_sequence()
                t0 = time.perf_counter()

                # Prefill prompt
                inp = mx.array([prompt_ids], dtype=mx.int32)
                logits = model(inp, cache=cache)
                next_tok_arr = sampler(logits[:, -1, :])
                mx.eval(next_tok_arr)
                next_tok = int(next_tok_arr.item())

                seq_tokens: list[int] = list(prompt_ids)
                is_decode_mask: list[int] = [0] * len(prompt_ids)

                # Autoregressive decode steps
                for _ in range(max_steps):
                    if next_tok in eos_ids:
                        break
                    step_inp = mx.array([[next_tok]], dtype=mx.int32)
                    logits = model(step_inp, cache=cache)
                    next_tok_arr = sampler(logits[:, -1, :])
                    mx.eval(next_tok_arr)

                    seq_tokens.append(next_tok)
                    is_decode_mask.append(1)
                    next_tok = int(next_tok_arr.item())

                elapsed = time.perf_counter() - t0
                swap_now = get_swap_used_mib()
                in_think_mask = compute_in_think_mask(seq_tokens, think_start_id, think_end_id)

                split = assign_split(domain_counts[dp.domain])
                domain_counts[dp.domain] += 1

                entry = collector.finish_sequence(
                    out_dir,
                    seq_id=next_seq_id,
                    token_ids=seq_tokens,
                    is_decode_mask=is_decode_mask,
                    in_think_mask=in_think_mask,
                    domain=dp.domain,
                    split=split,
                    mode="decode",
                    prompt_tokens=len(prompt_ids),
                    decode_tokens=sum(is_decode_mask),
                    elapsed_seconds=elapsed,
                    swap_mib=swap_now,
                    source=source_key,
                )
                append_manifest(manifest_path, entry)

                next_seq_id += 1
                total_tokens_done += entry["num_tokens"]
                decode_tokens_done += entry["decode_tokens"]
                total_routing_bytes += entry["routing_bytes"]
                total_hidden_bytes += entry["hidden_bytes"]

                del cache
                mx.clear_cache()
                gc.collect()

                print(
                    f"[seq {entry['seq_id']:04d} | decode | {dp.domain:<10} | {split:<5}] "
                    f"+{entry['num_tokens']:4d} toks (dec={entry['decode_tokens']:3d}) | "
                    f"{entry['tok_s']:5.2f} tok/s | total={total_tokens_done:,}/{args.target_tokens:,} | "
                    f"disk={(total_routing_bytes + total_hidden_bytes) / GIB:.2f} GiB"
                )

                if _check_swap_guard():
                    stop_requested = True
                    break

            prompt_round += 1
            if args.mode == "hybrid" and prompt_round >= 2 and decode_tokens_done >= decode_budget // 2:
                break

    # ------------------------------------------------------------------
    # Stage 2: Teacher-Forced Chunked Prefill Replay
    # ------------------------------------------------------------------
    if (
        not stop_requested
        and args.mode in ("hybrid", "prefill")
        and total_tokens_done < args.target_tokens
    ):
        print(
            f"\n--- Stage 2: Chunked Prefill Replay "
            f"(remaining={args.target_tokens - total_tokens_done:,} toks, chunk={args.chunk_size}) ---"
        )
        raw_docs = load_prefill_documents(
            corpus_jsonl=args.corpus_jsonl,
            corpus_dir=args.corpus_dir,
            repo_root=Path(_REPO_ROOT),
        )
        prefill_seqs = slice_prefill_sequences(
            tokenizer,
            raw_docs,
            seq_len=args.prefill_seq_len,
            min_seq_len=min(256, args.prefill_seq_len),
        )
        if not prefill_seqs:
            print("Warning: no prefill sequences available; pass --corpus-dir or --corpus-jsonl.")

        for source_key, domain, seq_tokens in prefill_seqs:
            if stop_requested or total_tokens_done >= args.target_tokens:
                break
            if ("prefill", source_key) in completed_sources:
                continue

            remaining = args.target_tokens - total_tokens_done
            if len(seq_tokens) > remaining:
                seq_tokens = seq_tokens[:remaining]
            if len(seq_tokens) < 64:
                break

            cache = model.make_cache()
            collector.begin_sequence()
            t0 = time.perf_counter()

            for start in range(0, len(seq_tokens), args.chunk_size):
                chunk = seq_tokens[start : start + args.chunk_size]
                inp = mx.array([chunk], dtype=mx.int32)
                logits = model(inp, cache=cache)
                mx.eval(logits)

            elapsed = time.perf_counter() - t0
            swap_now = get_swap_used_mib()
            is_decode_mask = [0] * len(seq_tokens)
            in_think_mask = compute_in_think_mask(seq_tokens, think_start_id, think_end_id)

            split = assign_split(domain_counts[domain])
            domain_counts[domain] += 1

            entry = collector.finish_sequence(
                out_dir,
                seq_id=next_seq_id,
                token_ids=seq_tokens,
                is_decode_mask=is_decode_mask,
                in_think_mask=in_think_mask,
                domain=domain,
                split=split,
                mode="prefill",
                prompt_tokens=len(seq_tokens),
                decode_tokens=0,
                elapsed_seconds=elapsed,
                swap_mib=swap_now,
                source=source_key,
            )
            append_manifest(manifest_path, entry)

            next_seq_id += 1
            total_tokens_done += entry["num_tokens"]
            total_routing_bytes += entry["routing_bytes"]
            total_hidden_bytes += entry["hidden_bytes"]

            del cache
            mx.clear_cache()
            gc.collect()

            print(
                f"[seq {entry['seq_id']:04d} | prefill | {domain:<10} | {split:<5}] "
                f"+{entry['num_tokens']:4d} toks | "
                f"{entry['tok_s']:5.2f} tok/s | total={total_tokens_done:,}/{args.target_tokens:,} | "
                f"disk={(total_routing_bytes + total_hidden_bytes) / GIB:.2f} GiB"
            )

            if _check_swap_guard():
                stop_requested = True
                break

    store.close()

    swap_end = get_swap_used_mib()
    swap_delta = (swap_end - swap_start) if (swap_start >= 0 and swap_end >= 0) else 0.0
    steady_delta = (
        (swap_end - swap_steady_base)
        if (swap_steady_base is not None and swap_end >= 0)
        else 0.0
    )
    print("\n" + "=" * 72)
    print("Qnow Phase 2 Trace Collection Summary")
    print("=" * 72)
    print(f"  Output directory       : {out_dir}")
    print(f"  Sequences collected    : {next_seq_id}")
    print(f"  Total tokens           : {total_tokens_done:,} (decode={decode_tokens_done:,})")
    print(f"  Routing shards size    : {total_routing_bytes / MIB:,.1f} MiB")
    print(f"  Hidden shards size     : {total_hidden_bytes / GIB:,.2f} GiB")
    print(f"  macOS swap delta       : {swap_delta:+.1f} MiB (steady-state: {steady_delta:+.1f} MiB)")
    if stop_requested or total_tokens_done < args.target_tokens:
        print(f"  Resume command         : uv run python scripts/phase2/collect_traces.py --out-dir {out_dir} --resume")


if __name__ == "__main__":
    main()
