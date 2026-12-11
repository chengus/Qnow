"""Phase 5 Task 1 — OpenAI-Compatible `/v1` Local Server for Qnow (`qnow/server.py`).

Exposes Qwen4-35B-A3B-MLX-4bit running inside a configurable 6–8 GiB RAM budget
(with Live MTP `k=3`, Goal #2 Learned Eviction, Phase 2 Non-Uniform Per-Layer
Quotas, and compiled hyper-connection backbone) over:
  - `GET  /health`
  - `GET  /v1/models`
  - `POST /v1/chat/completions` (streaming SSE + non-streaming + `<think>` parsing)
  - `POST /v1/completions`      (streaming SSE + non-streaming)

Plugs directly into Unsloth Desktop, Open WebUI, Cursor, Continue, and CLI agents.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Iterator
import uuid

if TYPE_CHECKING:
    from qnow.tui import LiveStats

MIB = 1024**2
GIB = 1024**3


def parse_ram_budget(spec: str | float) -> float:
    """Parse RAM budget strings like `'6G'`, `'8GB'`, `'6.0'`, `'6144M'` into GiB."""
    if isinstance(spec, (int, float)):
        return float(spec)
    s = spec.strip().upper()
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(G|GB|GIB|M|MB|MIB)?", s)
    if not m:
        raise ValueError(f"Invalid --ram-budget {spec!r}. Examples: '6G', '8G', '6.0'.")
    val = float(m.group(1))
    unit = m.group(2) or "G"
    if unit.startswith("M"):
        return val / 1024.0
    return val


def get_host_ram_gib() -> float | None:
    """Return total host physical RAM in GiB on macOS, or None if unavailable."""
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return int(out) / GIB
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Incremental `<think>...</think>` Stream Parser
# ---------------------------------------------------------------------------


class ThinkStreamParser:
    """Splits streaming text chunks into `(content_delta, reasoning_delta)` pairs."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self, *, initially_in_think: bool = False) -> None:
        self.in_think = bool(initially_in_think)
        self._buf = ""

    def feed(self, chunk: str) -> tuple[str, str]:
        """Consume a new text piece and return `(content_out, reasoning_out)`."""
        if not chunk:
            return "", ""
        self._buf += chunk
        content_parts: list[str] = []
        reason_parts: list[str] = []

        while self._buf:
            tag = self._CLOSE if self.in_think else self._OPEN
            idx = self._buf.find(tag)
            if idx != -1:
                before = self._buf[:idx]
                if before:
                    (reason_parts if self.in_think else content_parts).append(before)
                self._buf = self._buf[idx + len(tag) :]
                self.in_think = not self.in_think
                continue

            # Hold back any trailing prefix that could be the start of `tag`
            hold = 0
            max_check = min(len(self._buf), len(tag) - 1)
            for k in range(max_check, 0, -1):
                if tag.startswith(self._buf[-k:]):
                    hold = k
                    break
            emit = self._buf[: len(self._buf) - hold] if hold > 0 else self._buf
            self._buf = self._buf[len(self._buf) - hold :] if hold > 0 else ""
            if emit:
                (reason_parts if self.in_think else content_parts).append(emit)
            break

        return "".join(content_parts), "".join(reason_parts)

    def flush(self) -> tuple[str, str]:
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        return ("", rem) if self.in_think else (rem, "")


# ---------------------------------------------------------------------------
# Qnow Streaming Inference Engine
# ---------------------------------------------------------------------------


@dataclass
class ServerConfig:
    model_dir: Path = Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit")
    experts_dir: Path = Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit-experts")
    predictors_dir: Path = Path("artifacts/predictors")
    phase2_cache_json: Path = Path("artifacts/phase2_cache_sim.json")
    model_id: str = "qwen4-35b-a3b-qnow"
    ram_budget_gib: float = 6.0
    policy: str = "auto"  # auto -> learned if weights exist else lrfu
    use_non_uniform: bool = True
    use_mtp: bool = True
    draft_k: int = 3
    use_prefetch: bool = False
    prefetch_depth: int = 2
    prefetch_m: int = 8
    w_ctx: float = 0.6
    eviction_refresh_interval: int = 8
    io_threads: int = 8
    allow_os_cache: bool = False
    mlx_cache_limit_mib: int = 256
    host: str = "127.0.0.1"
    port: int = 8080
    graph_route: bool | None = None

    def __post_init__(self) -> None:
        if self.graph_route is None:
            self.graph_route = os.getenv("QNOW_GRAPH_ROUTE", "1") == "1"


class QnowEngine:
    """Thread-safe streaming inference engine with a dedicated persistent MLX GPU thread.

    All MLX model loading, `@mx.compile` ops, and token generation run on a single
    dedicated worker thread so `Stream(gpu, 0)` is always bound in the active thread,
    while `ThreadingHTTPServer` serves `/health`, `/v1/models`, and SSE streams concurrently.
    """

    def __init__(self, cfg: ServerConfig) -> None:
        self.cfg = cfg
        self._req_queue: queue.Queue[Any] = queue.Queue()
        self._ready_ev = threading.Event()
        self._init_error: BaseException | None = None
        self._worker = threading.Thread(
            target=self._mlx_worker_loop, name="qnow-mlx", daemon=True
        )
        self._worker.start()
        self._ready_ev.wait()
        if self._init_error is not None:
            raise self._init_error

    def _init_mlx(self) -> None:
        import mlx.core as mx

        from qnow.cache import ExpertSlotBank, ExpertStore, load_non_uniform_slots
        from qnow.loader import load_backbone
        from qnow.moe_block import attach_slot_bank
        from qnow.mtp import load_mtp_drafter
        from qnow.prefetcher import (
            AsyncExpertPrefetcher,
            EvictionPredictorRuntime,
            PrefetchPredictorRuntime,
        )

        cfg = self.cfg

        # Warn if user requests >8.5 GiB on a 16 GB Mac (verified physical-RAM wall)
        host_ram = get_host_ram_gib()
        if host_ram is not None and host_ram <= 17.0 and cfg.ram_budget_gib > 8.5:
            print(
                f"[Qnow WARNING] --ram-budget {cfg.ram_budget_gib:.1f}G on a {host_ram:.0f} GB Mac "
                "exceeds the verified 6–8 GiB sweet spot and may trigger macOS VM compressor thrashing. "
                "Recommended: --ram-budget 6G (multitasking) or 8G (peak ~8.7 tok/s).",
                file=sys.stderr,
            )

        mx.set_cache_limit(cfg.mlx_cache_limit_mib * MIB)
        print(f"[Qnow] Loading resident backbone from {cfg.model_dir} ...")
        loaded = load_backbone(cfg.model_dir, load_tokenizer=True, compile_ops=True)
        self.model = loaded.model
        self.tokenizer = loaded.tokenizer
        self.model_config = loaded.config

        eos_raw = loaded.config.get("eos_token_id", [])
        self.eos_ids: set[int] = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))

        self.store = ExpertStore(
            cfg.experts_dir,
            io_threads=cfg.io_threads,
            no_os_cache=not cfg.allow_os_cache,
        )

        # Load Phase 3 Goal #2 eviction head if available
        eviction_path = cfg.predictors_dir / "eviction_head.npz"
        use_learned = cfg.policy == "learned" or (cfg.policy == "auto" and eviction_path.exists())
        effective_policy = "learned" if (use_learned and eviction_path.exists()) else (
            "lrfu" if cfg.policy == "auto" else cfg.policy
        )
        self.eviction_rt = (
            EvictionPredictorRuntime(
                eviction_path,
                num_layers=len(self.model.layers),
                refresh_interval=cfg.eviction_refresh_interval,
            )
            if effective_policy == "learned"
            else None
        )

        # Load Phase 2 non-uniform per-layer slot quotas if available
        per_layer_slots = (
            load_non_uniform_slots(
                cfg.phase2_cache_json,
                cfg.ram_budget_gib,
                include_mtp=cfg.use_mtp,
                mtp_slots=32,
            )
            if cfg.use_non_uniform
            else None
        )
        layer_keys = [str(i) for i in range(len(self.model.layers))] + (
            ["mtp.0"] if cfg.use_mtp else []
        )
        self.slot_bank = ExpertSlotBank(
            self.store,
            per_layer_slots=per_layer_slots,
            ram_budget_gib=cfg.ram_budget_gib,
            policy=effective_policy,
            lrfu_lambda=0.01,
            w_ctx=cfg.w_ctx,
            layer_keys=layer_keys,
        )

        self.graph_route = bool(
            cfg.graph_route and not cfg.use_prefetch and self.eviction_rt is not None
            and self.store._native is not None and self.store.num_experts_per_layer == 256
        )
        if self.graph_route:
            from qnow.graph_route import load_extension
            try:
                load_extension()
            except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                print(f"[Qnow] Graph routing unavailable, using Python routing ({exc})", file=sys.stderr)
                self.graph_route = False

        # Optional Goal #1 async prefetcher
        self.prefetcher = None
        if cfg.use_prefetch:
            p_path = cfg.predictors_dir / f"prefetch_d{cfg.prefetch_depth}.npz"
            if p_path.exists():
                p_rt = PrefetchPredictorRuntime(p_path, self.model, depth=cfg.prefetch_depth)
                self.prefetcher = AsyncExpertPrefetcher(
                    self.slot_bank,
                    p_rt,
                    prefetch_m=cfg.prefetch_m,
                    pipeline_mode="async",
                    io_threads=cfg.io_threads,
                )

        attach_slot_bank(
            self.model,
            self.slot_bank,
            eviction_runtime=self.eviction_rt,
            prefetcher=self.prefetcher,
        )

        # Live MTP drafter (54.53 MiB resident backbone)
        self.drafter = None
        if cfg.use_mtp:
            self.drafter, mtp_info = load_mtp_drafter(
                cfg.model_dir, self.model, loaded.config, self.slot_bank
            )
            print(
                f"[Qnow] Live MTP ready: k={cfg.draft_k} "
                f"({mtp_info['mtp_loaded_mib']:.1f} MiB resident, loaded in {mtp_info['mtp_load_seconds']:.2f}s)"
            )

        print(
            f"[Qnow] Engine ready | budget={cfg.ram_budget_gib:.1f} GiB | "
            f"policy={effective_policy} | non_uniform={per_layer_slots is not None} | "
            f"slots={self.slot_bank.total_capacity_slots} ({self.slot_bank.total_capacity_bytes / GIB:.2f} GiB) | "
            f"mtp={'k=' + str(cfg.draft_k) if self.drafter else 'off'} | "
            f"prefetch={'d=' + str(cfg.prefetch_depth) if self.prefetcher else 'off'}"
        )

    def _mlx_worker_loop(self) -> None:
        try:
            self._init_mlx()
        except BaseException as exc:
            self._init_error = exc
            self._ready_ev.set()
            return
        self._ready_ev.set()

        while True:
            item = self._req_queue.get()
            if item is None:
                break
            prompt_ids, max_tokens, temperature, top_p, out_q, cancel_ev, live, trace_done = item
            self.slot_bank.on_lookup = live.record_lookup if live is not None else None
            recording = live is not None and live.trace is not None
            self.slot_bank.on_layer_complete = live.record_layer if recording else None
            try:
                completed = False
                stream = self._stream_tokens_on_worker(
                    prompt_ids,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    cancel_ev=cancel_ev,
                    live=live,
                )
                with closing(stream):
                    for ev in stream:
                        completed = ev["type"] == "done"
                        if recording and completed:
                            live.record_result(ev)
                        out_q.put(ev)
                        if completed or cancel_ev.is_set():
                            break
                if recording and not completed:
                    live.record_result({"type": "cancelled"})
            except BaseException as exc:
                out_q.put({"type": "error", "error": exc})
            finally:
                self.slot_bank.on_lookup = None
                self.slot_bank.on_layer_complete = None
                if trace_done is not None:
                    trace_done.set()
                out_q.put(None)

        if self.prefetcher is not None:
            self.prefetcher.close()
        self.store.close()

    def format_chat_prompt(
        self,
        messages: list[dict[str, Any]],
        *,
        enable_thinking: bool = False,
    ) -> tuple[list[int], bool]:
        """Format OpenAI `messages` via tokenizer chat template.

        Returns `(prompt_token_ids, starts_in_think)`.
        """
        formatted: Any
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                formatted = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                formatted = self.tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True
                )
            if isinstance(formatted, str):
                starts_in_think = formatted.rstrip().endswith("<think>")
                return list(self.tokenizer.encode(formatted)), starts_in_think
            toks = list(formatted)
            tail = self.tokenizer.decode(toks[-4:]) if len(toks) >= 4 else ""
            return toks, tail.rstrip().endswith("<think>")

        # Fallback plain prompt
        text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant:"
        return list(self.tokenizer.encode(text)), False

    def stream_tokens(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        live: LiveStats | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Thread-safe generator dispatching inference onto the dedicated MLX GPU thread."""
        out_q: queue.Queue[Any] = queue.Queue()
        cancel_ev = threading.Event()
        poll_interval = live.refresh_seconds if live is not None and live.dashboard else None
        trace_done = threading.Event() if live is not None and live.trace is not None else None
        self._req_queue.put((prompt_ids, max_tokens, temperature, top_p, out_q, cancel_ev, live, trace_done))
        try:
            while True:
                try:
                    ev = out_q.get(timeout=poll_interval)
                except queue.Empty:
                    yield {"type": "heartbeat"}
                    continue
                if ev is None:
                    break
                if ev.get("type") == "error":
                    raise ev["error"]
                yield ev
        finally:
            cancel_ev.set()
            if trace_done is not None:
                trace_done.wait()

    def _stream_tokens_on_worker(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        cancel_ev: threading.Event | None = None,
        live: LiveStats | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Run inference strictly on the dedicated MLX worker thread."""
        import mlx.core as mx
        from mlx_lm.sample_utils import make_sampler

        from qnow.mtp import (
            _snapshot_hybrid_cache,
            _trim_kv_cache_to,
            get_or_install_rollback_recorder,
            target_forward_with_hidden,
        )

        if True:
            use_mtp_here = self.drafter is not None and temperature <= 1e-6 and self.cfg.draft_k > 0
            recording = live is not None and live.trace is not None
            if live is not None:
                live.mtp_enabled = use_mtp_here
            sampler = make_sampler(temp=temperature, top_p=top_p)

            if self.eviction_rt is not None:
                self.eviction_rt.reset()
            if self.prefetcher is not None:
                self.prefetcher.flush()
                self.prefetcher.stats.reset()

            self.slot_bank.stats.reset()
            target_cache = self.model.make_cache()
            mtp_cache = self.drafter.make_cache() if use_mtp_here else None
            rollback_rec = get_or_install_rollback_recorder(self.model) if use_mtp_here else None

            embed_tokens = self.model.model.embed_tokens
            lm_head = (
                (lambda x: embed_tokens.as_linear(x))
                if self.model.args.text.tie_word_embeddings
                else self.model.lm_head
            )

            # --- Prefill ---
            t_pre0 = time.perf_counter()
            source_forward = 0
            if live is not None:
                live.start_phase("Prefill", t_pre0)
            if recording:
                source_forward = live.record_forward("prefill", prompt_ids, 0)
            inp = mx.array([prompt_ids], dtype=mx.int32)
            if use_mtp_here:
                logits, h_4stream = target_forward_with_hidden(self.model, inp, target_cache)
                first_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
                anchor_h = h_4stream[:, -1:, :]
                mx.eval(anchor_h)
                if len(prompt_ids) > 1:
                    shifted_ids = prompt_ids[1:]
                    if recording:
                        live.record_forward("mtp_warmup", shifted_ids, 1)
                    shifted = mx.array([shifted_ids], dtype=mx.int32)
                    self.drafter.refresh_cache(
                        shifted,
                        h_4stream[:, :-1, :],
                        mtp_cache,
                        embed_tokens=embed_tokens,
                    )
                    mx.eval(*mtp_cache.state)
            else:
                logits = self.model(inp, cache=target_cache)
                first_tok_arr = sampler(logits[:, -1, :])
                mx.eval(first_tok_arr)
                first_tok = int(first_tok_arr.item())
            t_prefill = time.perf_counter() - t_pre0
            if self.prefetcher is not None:
                self.prefetcher.flush()
            if live is not None:
                live.finish_prefill(t_prefill)
            self.slot_bank.stats.reset()
            if self.prefetcher is not None:
                self.prefetcher.stats.reset()

            # Incremental UTF-8 safe detokenization via cumulative prefix diff
            gen_ids: list[int] = []
            prev_text = ""

            def _emit_token(tid: int) -> dict[str, Any]:
                nonlocal prev_text
                gen_ids.append(tid)
                full = self.tokenizer.decode(gen_ids)
                delta = full[len(prev_text) :]
                prev_text = full
                if live is not None:
                    live.record_token(len(gen_ids), draft_acc_total, draft_total, tid, delta, source_forward)
                return {"type": "token", "token_id": tid, "text": delta}

            t_dec0 = time.perf_counter()
            finish_reason = "length"
            draft_total = 0
            draft_acc_total = 0
            if live is not None:
                live.start_phase("Decode", t_dec0)

            routes = None
            if self.graph_route and live is None:
                from qnow.graph_route import GraphRoutes
                width = self.cfg.draft_k + 1 if use_mtp_here else 1
                top_k = self.model.args.text.num_experts_per_tok
                routes = GraphRoutes(self.slot_bank, self.eviction_rt, top_k * width)
                if not routes.states:
                    routes = None
                self.slot_bank.graph_routes = routes
            try:
                if first_tok in self.eos_ids:
                    finish_reason = "stop"
                else:
                    yield _emit_token(first_tok)

                anchor_tok = first_tok
                if finish_reason != "stop" and use_mtp_here:
                    while len(gen_ids) < max_tokens and anchor_tok not in self.eos_ids:
                        remaining = max_tokens - len(gen_ids)
                        k = min(self.cfg.draft_k, max(1, remaining - 1))

                        mtp_pre_off = int(mtp_cache[0].offset)
                        draft_ids: list[int] = []
                        cur_tok = anchor_tok
                        cur_h = anchor_h
                        input_start = len(prompt_ids) + len(gen_ids) - 1
                        for j in range(k):
                            if recording:
                                live.record_forward("mtp_draft", [cur_tok], input_start + j)
                            d_logits, cur_h = self.drafter(
                                mx.array([[cur_tok]], dtype=mx.int32),
                                cur_h,
                                mtp_cache,
                                embed_tokens=embed_tokens,
                                lm_head=lm_head,
                            )
                            nxt = int(mx.argmax(d_logits[:, -1, :], axis=-1).item())
                            draft_ids.append(nxt)
                            cur_tok = nxt
                        draft_total += k

                        _, kv_snap = _snapshot_hybrid_cache(target_cache)
                        verify_seq = [anchor_tok] + draft_ids
                        if recording:
                            source_forward = live.record_forward("mtp_verify", verify_seq, input_start)
                        rollback_rec.begin()
                        v_logits, v_h = target_forward_with_hidden(
                            self.model, mx.array([verify_seq], dtype=mx.int32), target_cache
                        )
                        rollback_rec.end()
                        pred_arr = mx.argmax(v_logits[0], axis=-1)
                        mx.eval(pred_arr, v_h)
                        if routes is not None:
                            routes.check()
                        target_preds = [int(t) for t in pred_arr.tolist()]

                        n_draft_acc = 0
                        for j in range(k):
                            if target_preds[j] == draft_ids[j]:
                                n_draft_acc += 1
                            else:
                                break
                        draft_acc_total += n_draft_acc

                        accepted_new = draft_ids[:n_draft_acc] + [target_preds[n_draft_acc]]
                        n_total_acc = n_draft_acc + 1

                        if n_draft_acc < k:
                            rollback_rec.rollback_to(target_cache, kv_snap, n_total_acc)
                            rollback_rec.clear()
                            anchor_h = v_h[:, n_draft_acc : n_draft_acc + 1, :]
                            _trim_kv_cache_to(mtp_cache, mtp_pre_off)
                            if n_draft_acc > 0:
                                replay_ids = verify_seq[1 : n_draft_acc + 1]
                                if recording:
                                    live.record_forward("mtp_replay", replay_ids, input_start + 1)
                                self.drafter.refresh_cache(
                                    mx.array([replay_ids], dtype=mx.int32),
                                    v_h[:, :n_draft_acc, :],
                                    mtp_cache,
                                    embed_tokens=embed_tokens,
                                )
                                mx.async_eval(*mtp_cache.state)
                        else:
                            rollback_rec.clear()
                            anchor_h = v_h[:, -1:, :]
                            _trim_kv_cache_to(mtp_cache, mtp_pre_off)
                            replay_ids = verify_seq[1 : k + 1]
                            if recording:
                                live.record_forward("mtp_replay", replay_ids, input_start + 1)
                            self.drafter.refresh_cache(
                                mx.array([replay_ids], dtype=mx.int32),
                                v_h[:, :k, :],
                                mtp_cache,
                                embed_tokens=embed_tokens,
                            )
                            mx.async_eval(*mtp_cache.state)

                        hit_eos = False
                        for tok in accepted_new:
                            if tok in self.eos_ids:
                                finish_reason = "stop"
                                hit_eos = True
                                break
                            yield _emit_token(tok)
                            if len(gen_ids) >= max_tokens:
                                break
                        if hit_eos:
                            break
                        anchor_tok = gen_ids[-1]

                elif finish_reason != "stop":
                    # Standard k=0 decode (supports arbitrary temperature / top_p sampling)
                    cur_tok = first_tok
                    while len(gen_ids) < max_tokens:
                        if recording:
                            source_forward = live.record_forward("decode", [cur_tok], len(prompt_ids) + len(gen_ids) - 1)
                        logits = self.model(mx.array([[cur_tok]], dtype=mx.int32), cache=target_cache)
                        nxt_arr = sampler(logits[:, -1, :])
                        mx.eval(nxt_arr)
                        if routes is not None:
                            routes.check()
                        nxt = int(nxt_arr.item())
                        if nxt in self.eos_ids:
                            finish_reason = "stop"
                            break
                        yield _emit_token(nxt)
                        cur_tok = nxt
            finally:
                if routes is not None:
                    self.slot_bank.graph_routes = None
                    # Also drain any partial graph on cancellation or exceptions.
                    mx.synchronize(mx.cpu)
                    mx.synchronize(mx.gpu)
                    routes.finish()
                t_decode = time.perf_counter() - t_dec0
                c_stats = self.slot_bank.stats.summary()
                if self.prefetcher is not None:
                    self.prefetcher.flush()
                try:
                    if live is not None:
                        live.finish(t_decode, draft_acc_total, draft_total)
                finally:
                    del target_cache, mtp_cache
                    mx.clear_cache()
                    gc.collect()

            n_gen = len(gen_ids)
            decode_tok_s = max(1, n_gen - 1) / t_decode if (n_gen > 1 and t_decode > 0) else 0.0
            prefill_tok_s = len(prompt_ids) / t_prefill if t_prefill > 0 else 0.0
            yield {
                "type": "done",
                "finish_reason": finish_reason,
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": n_gen,
                "timings": {
                    "prefill_seconds": round(t_prefill, 3),
                    "prefill_tok_s": round(prefill_tok_s, 2),
                    "decode_seconds": round(t_decode, 3),
                    "decode_tok_s": round(decode_tok_s, 2),
                    "cache_hit_rate_pct": c_stats["hit_rate_pct"],
                    "mtp_acceptance_rate_pct": (
                        round(100.0 * draft_acc_total / draft_total, 2) if draft_total > 0 else None
                    ),
                },
            }

    def health_info(self) -> dict[str, Any]:
        import mlx.core as mx

        return {
            "status": "ok",
            "model": self.cfg.model_id,
            "ram_budget_gib": self.cfg.ram_budget_gib,
            "policy": self.slot_bank.policy_name,
            "mtp_k": self.cfg.draft_k if self.drafter is not None else 0,
            "slots_total": self.slot_bank.total_capacity_slots,
            "mlx_active_mib": round(mx.get_active_memory() / MIB, 1),
        }

    def close(self) -> None:
        self._req_queue.put(None)
        self._worker.join(timeout=5.0)


# ---------------------------------------------------------------------------
# OpenAI-Compatible HTTP Request Handler
# ---------------------------------------------------------------------------


def _apply_stop_sequences(text: str, stops: list[str]) -> tuple[str, bool]:
    for s in stops:
        if s and s in text:
            return text[: text.index(s)], True
    return text, False


def build_handler(engine: QnowEngine) -> type[BaseHTTPRequestHandler]:
    class QnowHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[Qnow HTTP] {self.address_string()} - {fmt % args}")

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/health"):
                self._send_json(200, engine.health_info())
                return
            if path in ("/v1/models", "/models"):
                now = int(time.time())
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.cfg.model_id,
                                "object": "model",
                                "created": now,
                                "owned_by": "qnow",
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Unknown endpoint {path}"}})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}"}})
                return

            if path == "/v1/chat/completions":
                self._handle_chat_completions(req)
            elif path == "/v1/completions":
                self._handle_completions(req)
            else:
                self._send_json(404, {"error": {"message": f"Unknown endpoint {path}"}})

        def _handle_chat_completions(self, req: dict[str, Any]) -> None:
            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "`messages` must be a non-empty list."}})
                return

            model_name = str(req.get("model") or engine.cfg.model_id)
            max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or 512)
            temperature = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 0.95))
            stream = bool(req.get("stream", False))
            include_usage = bool((req.get("stream_options") or {}).get("include_usage", False))
            stop_raw = req.get("stop")
            stops = [stop_raw] if isinstance(stop_raw, str) else list(stop_raw or [])
            ct_kwargs = req.get("chat_template_kwargs") or {}
            enable_thinking = bool(ct_kwargs.get("enable_thinking", req.get("enable_thinking", False)))

            prompt_ids, starts_in_think = engine.format_chat_prompt(
                messages, enable_thinking=enable_thinking
            )
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            parser = ThinkStreamParser(initially_in_think=starts_in_think)

            if not stream:
                content_acc: list[str] = []
                reason_acc: list[str] = []
                done_ev: dict[str, Any] = {}
                finish_reason = "length"
                for ev in engine.stream_tokens(
                    prompt_ids, max_tokens=max_tokens, temperature=temperature, top_p=top_p
                ):
                    if ev["type"] == "done":
                        done_ev = ev
                        finish_reason = ev["finish_reason"]
                        break
                    c_out, r_out = parser.feed(ev["text"])
                    if r_out:
                        reason_acc.append(r_out)
                    if c_out:
                        content_acc.append(c_out)
                        if stops:
                            joined = "".join(content_acc)
                            trimmed, hit = _apply_stop_sequences(joined, stops)
                            if hit:
                                content_acc = [trimmed]
                                finish_reason = "stop"
                                break

                c_rem, r_rem = parser.flush()
                if c_rem:
                    content_acc.append(c_rem)
                if r_rem:
                    reason_acc.append(r_rem)

                msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(content_acc),
                }
                if reason_acc:
                    msg["reasoning_content"] = "".join(reason_acc)

                p_toks = int(done_ev.get("prompt_tokens", len(prompt_ids)))
                c_toks = int(done_ev.get("completion_tokens", 0))
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {"index": 0, "message": msg, "finish_reason": finish_reason}
                        ],
                        "usage": {
                            "prompt_tokens": p_toks,
                            "completion_tokens": c_toks,
                            "total_tokens": p_toks + c_toks,
                        },
                        "timings": done_ev.get("timings"),
                    },
                )
                return

            # --- Streaming SSE ---
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _send_sse(obj: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            # Initial role chunk
            _send_sse({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            })

            done_ev = {}
            finish_reason = "length"
            content_so_far = ""
            try:
                for ev in engine.stream_tokens(
                    prompt_ids, max_tokens=max_tokens, temperature=temperature, top_p=top_p
                ):
                    if ev["type"] == "done":
                        done_ev = ev
                        finish_reason = ev["finish_reason"]
                        break
                    c_out, r_out = parser.feed(ev["text"])
                    delta: dict[str, Any] = {}
                    if r_out:
                        delta["reasoning_content"] = r_out
                    if c_out:
                        if stops:
                            cand = content_so_far + c_out
                            trimmed, hit = _apply_stop_sequences(cand, stops)
                            if hit:
                                rem_c = trimmed[len(content_so_far) :]
                                if rem_c:
                                    delta["content"] = rem_c
                                if delta:
                                    _send_sse({
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                    })
                                finish_reason = "stop"
                                break
                            content_so_far = cand
                        delta["content"] = c_out
                    if delta:
                        _send_sse({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        })

                c_rem, r_rem = parser.flush()
                if c_rem or r_rem:
                    delta = {}
                    if r_rem:
                        delta["reasoning_content"] = r_rem
                    if c_rem:
                        delta["content"] = c_rem
                    _send_sse({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    })

                final_chunk: dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
                if include_usage and done_ev:
                    p_t = int(done_ev.get("prompt_tokens", len(prompt_ids)))
                    c_t = int(done_ev.get("completion_tokens", 0))
                    final_chunk["usage"] = {
                        "prompt_tokens": p_t,
                        "completion_tokens": c_t,
                        "total_tokens": p_t + c_t,
                    }
                _send_sse(final_chunk)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except BrokenPipeError:
                pass

        def _handle_completions(self, req: dict[str, Any]) -> None:
            prompt = str(req.get("prompt", ""))
            model_name = str(req.get("model") or engine.cfg.model_id)
            max_tokens = int(req.get("max_tokens") or 256)
            temperature = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 0.95))
            stream = bool(req.get("stream", False))

            prompt_ids = list(engine.tokenizer.encode(prompt))
            req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not stream:
                parts: list[str] = []
                done_ev: dict[str, Any] = {}
                for ev in engine.stream_tokens(
                    prompt_ids, max_tokens=max_tokens, temperature=temperature, top_p=top_p
                ):
                    if ev["type"] == "done":
                        done_ev = ev
                        break
                    parts.append(ev["text"])
                p_t = int(done_ev.get("prompt_tokens", len(prompt_ids)))
                c_t = int(done_ev.get("completion_tokens", 0))
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "text": "".join(parts),
                                "index": 0,
                                "finish_reason": done_ev.get("finish_reason", "length"),
                            }
                        ],
                        "usage": {
                            "prompt_tokens": p_t,
                            "completion_tokens": c_t,
                            "total_tokens": p_t + c_t,
                        },
                        "timings": done_ev.get("timings"),
                    },
                )
                return

            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for ev in engine.stream_tokens(
                    prompt_ids, max_tokens=max_tokens, temperature=temperature, top_p=top_p
                ):
                    if ev["type"] == "done":
                        chunk = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"text": "", "index": 0, "finish_reason": ev["finish_reason"]}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        break
                    chunk = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"text": ev["text"], "index": 0, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
            except BrokenPipeError:
                pass

    return QnowHTTPHandler


def serve(cfg: ServerConfig) -> None:
    """Start Qnow's OpenAI-compatible HTTP server."""
    engine = QnowEngine(cfg)
    handler_cls = build_handler(engine)
    httpd = ThreadingHTTPServer((cfg.host, cfg.port), handler_cls)
    print(f"\n[Qnow] Serving OpenAI-compatible API at http://{cfg.host}:{cfg.port}/v1")
    print(f"[Qnow] Model ID: {cfg.model_id} (Ctrl+C to stop)\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Qnow] Shutting down...")
    finally:
        httpd.server_close()
        engine.close()
