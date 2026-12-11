"""Phase 4 Task 2 — Async SSD Prefetcher & Live Predictor Runtimes (`qnow/prefetcher.py`).

Provides:
- `PosixPreadPool`: `ctypes` wrapper around `libc.pread()` using a fixed pool of
  pre-allocated staging buffers (releases the Python GIL during NVMe I/O and
  avoids per-expert 1.8125 MiB heap allocations).
- `PrefetchPredictorRuntime`: loads trained fp16 Goal #1 MLPs (`prefetch_d{d}.npz`)
  and runs `alpha * (h_L @ W_{L+d}^T) + MLP_L(h_L)` in MLX (~20 us/layer).
- `EvictionPredictorRuntime`: loads trained fp16 Goal #2 heads (`eviction_head.npz`),
  maintains per-layer rolling `EMA(h_L)`, and outputs `p_ctx` `(256,)` (~15 us/layer).
- `AsyncExpertPrefetcher`: deduplicated vertical lookahead prefetcher supporting
  both `pipeline_mode="async"` (overlapped NVMe DMA + Metal GPU) and
  `pipeline_mode="serialized"` (strictly serialized parallel `pread` -> GPU)
  for Phase 4 Task 3's Apple Silicon memory-controller A/B test.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, wait
import ctypes
import ctypes.util
from dataclasses import dataclass
import mmap
from pathlib import Path
import queue
import time
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from qnow.cache import ExpertSlotBank

MIB = 1024**2


# ---------------------------------------------------------------------------
# GIL-Free ctypes POSIX pread() Pool with Pre-Allocated Staging Buffers
# ---------------------------------------------------------------------------


def _load_libc_pread() -> Any:
    libc_name = ctypes.util.find_library("c") or "libc.dylib"
    libc = ctypes.CDLL(libc_name)
    pread_fn = libc.pread
    pread_fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
    pread_fn.restype = ctypes.c_ssize_t
    return pread_fn


class PosixPreadPool:
    """Thread pool performing GIL-free `libc.pread()` into 4 KB page-aligned `mmap` slots."""

    def __init__(
        self,
        expert_bytes: int,
        *,
        num_threads: int = 4,
        num_staging_buffers: int = 32,
    ) -> None:
        self.expert_bytes = int(expert_bytes)
        self._pread = _load_libc_pread()
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(num_threads)))
        self._num_slots = max(num_threads * 2, int(num_staging_buffers))
        self._mm = mmap.mmap(-1, self._num_slots * self.expert_bytes)
        self._buf = np.frombuffer(self._mm, dtype=np.uint8).reshape(
            self._num_slots, self.expert_bytes
        )
        self._base_ptr = int(self._buf.ctypes.data)
        self._slot_queue: queue.Queue[int] = queue.Queue()
        for sid in range(self._num_slots):
            self._slot_queue.put(sid)

    def pread_slot(self, fd: int, offset: int) -> int:
        """Read one expert into a 4 KB aligned `mmap` slot and return its `slot_id` (zero copy)."""
        sid = self._slot_queue.get()
        try:
            ptr = self._base_ptr + sid * self.expert_bytes
            n = self._pread(fd, ptr, self.expert_bytes, offset)
            if n != self.expert_bytes:
                raise OSError(f"libc.pread short read: {n} != {self.expert_bytes}")
            return sid
        except BaseException:
            self._slot_queue.put(sid)
            raise

    def get_view(self, sid: int) -> np.ndarray:
        return self._buf[sid]

    def release_slot(self, sid: int) -> None:
        self._slot_queue.put(sid)

    def submit(self, fd: int, offset: int) -> Future[int]:
        return self._pool.submit(self.pread_slot, fd, offset)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        if getattr(self, "_buf", None) is not None:
            self._buf = None
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None


# ---------------------------------------------------------------------------
# Live MLX Predictor Runtimes (Goal #1 Prefetch + Goal #2 Eviction)
# ---------------------------------------------------------------------------


def _make_compiled_prefetch_fn():
    import mlx.core as mx
    import mlx.nn as nn

    @mx.compile
    def _prefetch_logits(x_2d, fc1_w, fc1_b, ln_w, ln_b, fc2_w, fc2_b, alpha, w_tgt):
        x16 = x_2d.astype(mx.float16)
        h = x16 @ fc1_w.T + fc1_b
        h = mx.fast.layer_norm(h, ln_w, ln_b, 1e-5)
        h = nn.silu(h)
        return (x16 @ w_tgt.T) * alpha + (h @ fc2_w.T + fc2_b)

    return _prefetch_logits


def _make_compiled_eviction_fn():
    import mlx.core as mx
    import mlx.nn as nn

    @mx.compile
    def _eviction_probs(ema, fc1_w, fc1_b, ln_w, ln_b, fc2_w, fc2_b):
        h = ema[None, :] @ fc1_w.T + fc1_b
        h = mx.fast.layer_norm(h, ln_w, ln_b, 1e-5)
        h = nn.silu(h)
        return mx.sigmoid(h @ fc2_w.T + fc2_b)[0]

    return _eviction_probs


class PrefetchPredictorRuntime:
    """Fast compiled MLX inference wrapper for Phase 3 Goal #1 (`prefetch_d{d}.npz`)."""

    def __init__(
        self,
        weights_path: str | Path,
        model: Any,
        *,
        depth: int = 1,
    ) -> None:
        import mlx.core as mx

        self.depth = int(depth)
        self.num_layers = len(model.layers)
        self._layers: dict[int, tuple[Any, Any, Any, Any, Any, Any, Any, Any]] = {}
        self._compiled_logits = _make_compiled_prefetch_fn()

        with np.load(weights_path) as npz:
            for src_l in range(self.num_layers - self.depth):
                tgt_l = src_l + self.depth
                prefix = f"L{src_l:02d}."
                if f"{prefix}fc1.weight" not in npz:
                    continue
                fc1_w = mx.array(npz[f"{prefix}fc1.weight"], dtype=mx.float16)
                fc1_b = mx.array(npz[f"{prefix}fc1.bias"], dtype=mx.float16)
                ln_w = mx.array(npz[f"{prefix}ln.weight"], dtype=mx.float16)
                ln_b = mx.array(npz[f"{prefix}ln.bias"], dtype=mx.float16)
                fc2_w = mx.array(npz[f"{prefix}fc2.weight"], dtype=mx.float16)
                fc2_b = mx.array(npz[f"{prefix}fc2.bias"], dtype=mx.float16)
                alpha = mx.array(npz[f"{prefix}alpha"], dtype=mx.float16)
                # Reuse already-resident target router weight (0 extra RAM)
                w_tgt = model.layers[tgt_l].mlp.gate.weight.astype(mx.float16)
                mx.eval(fc1_w, fc1_b, ln_w, ln_b, fc2_w, fc2_b, alpha, w_tgt)
                self._layers[src_l] = (fc1_w, fc1_b, ln_w, ln_b, fc2_w, fc2_b, alpha, w_tgt)

    def build_top_m_graph(
        self,
        src_l: int,
        x: Any,
        *,
        m: int = 10,
        min_prob: float = 0.0,
    ) -> tuple[Any, Any | None] | None:
        """Build lazy MLX graph for top-`m` predicted experts (ZERO `mx.eval()` sync).

        Returns `(top_idx, top_probs_or_None)` so the caller can co-evaluate with
        router `indices` in a single Metal sync.
        """
        params = self._layers.get(src_l)
        if params is None:
            return None
        import mlx.core as mx

        fc1_w, fc1_b, ln_w, ln_b, fc2_w, fc2_b, alpha, w_tgt = params
        x_2d = x.reshape(-1, x.shape[-1])
        logits = self._compiled_logits(x_2d, fc1_w, fc1_b, ln_w, ln_b, fc2_w, fc2_b, alpha, w_tgt)
        top_idx = mx.argpartition(-logits, m - 1, axis=-1)[..., :m]
        if min_prob > 0.0:
            probs = mx.softmax(logits.astype(mx.float32), axis=-1)
            top_probs = mx.take_along_axis(probs, top_idx, axis=-1)
            return top_idx, top_probs
        return top_idx, None

    def predict_top_m(
        self,
        src_l: int,
        x: Any,
        *,
        m: int = 10,
        min_prob: float = 0.0,
    ) -> list[int]:
        """Predict deduplicated union of top-`m` experts for `src_l + depth`."""
        res = self.build_top_m_graph(src_l, x, m=m, min_prob=min_prob)
        if res is None:
            return []
        import mlx.core as mx

        top_idx, top_probs = res
        if top_probs is not None:
            mx.eval(top_idx, top_probs)
            flat_idx = top_idx.reshape(-1).tolist()
            flat_p = top_probs.reshape(-1).tolist()
            return list(
                dict.fromkeys(int(e) for e, p in zip(flat_idx, flat_p) if float(p) >= min_prob)
            )
        mx.eval(top_idx)
        flat = top_idx.reshape(-1).tolist()
        return list(dict.fromkeys(int(e) for e in flat))


class EvictionPredictorRuntime:
    """Fast compiled MLX inference wrapper for Phase 3 Goal #2 (`eviction_head.npz`)."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        num_layers: int = 40,
        ema_beta: float = 0.90,
        refresh_interval: int = 8,
    ) -> None:
        import mlx.core as mx

        self.num_layers = int(num_layers)
        self.ema_beta = float(ema_beta)
        self.refresh_interval = max(1, int(refresh_interval))
        self._ema: list[Any | None] = [None] * self.num_layers
        # Start at refresh_interval so the first eviction on each layer evaluates immediately
        self._calls_since_eval: list[int] = [self.refresh_interval] * self.num_layers
        self._layers: dict[int, tuple[Any, Any, Any, Any, Any, Any]] = {}
        self._compiled_probs = _make_compiled_eviction_fn()

        with np.load(weights_path) as npz:
            for l in range(self.num_layers):
                prefix = f"L{l:02d}."
                if f"{prefix}fc1.weight" not in npz:
                    continue
                fc1_w = mx.array(npz[f"{prefix}fc1.weight"], dtype=mx.float16)
                fc1_b = mx.array(npz[f"{prefix}fc1.bias"], dtype=mx.float16)
                ln_w = mx.array(npz[f"{prefix}ln.weight"], dtype=mx.float16)
                ln_b = mx.array(npz[f"{prefix}ln.bias"], dtype=mx.float16)
                fc2_w = mx.array(npz[f"{prefix}fc2.weight"], dtype=mx.float16)
                fc2_b = mx.array(npz[f"{prefix}fc2.bias"], dtype=mx.float16)
                mx.eval(fc1_w, fc1_b, ln_w, ln_b, fc2_w, fc2_b)
                self._layers[l] = (fc1_w, fc1_b, ln_w, ln_b, fc2_w, fc2_b)

    def reset(self) -> None:
        self._ema = [None] * self.num_layers
        self._calls_since_eval = [self.refresh_interval] * self.num_layers

    def update_ema(self, layer_idx: int, x: Any) -> None:
        """Lazily update layer `layer_idx`'s rolling `EMA(h_L)` with ZERO `mx.eval()` sync."""
        import mlx.core as mx

        x_2d = x.reshape(-1, x.shape[-1]).astype(mx.float16)
        x_cur = x_2d[0] if x_2d.shape[0] == 1 else mx.mean(x_2d, axis=0)
        prev = self._ema[layer_idx]
        self._ema[layer_idx] = (
            x_cur if prev is None else (self.ema_beta * prev + (1.0 - self.ema_beta) * x_cur)
        )

    def predict_scores(self, layer_idx: int) -> np.ndarray | None:
        """Evaluate compiled `EvictionReuseMLP(EMA(h_L))` at most every `refresh_interval` evictions."""
        ema = self._ema[layer_idx]
        if ema is None or layer_idx not in self._layers:
            return None
        if self.refresh_interval > 1:
            self._calls_since_eval[layer_idx] += 1
            if self._calls_since_eval[layer_idx] < self.refresh_interval:
                return None
            self._calls_since_eval[layer_idx] = 0
        import mlx.core as mx

        probs = self.score_graph(layer_idx)
        mx.eval(probs, ema)
        return np.asarray(probs, dtype=np.float32)

    def score_graph(self, layer_idx: int) -> Any | None:
        """Build a lazy context prediction without advancing the eviction counter."""
        ema = self._ema[layer_idx]
        if ema is None or layer_idx not in self._layers:
            return None
        return self._compiled_probs(ema, *self._layers[layer_idx])

    def update_and_predict(self, layer_idx: int, x: Any) -> np.ndarray | None:
        self.update_ema(layer_idx, x)
        return self.predict_scores(layer_idx)


# ---------------------------------------------------------------------------
# Async / Serialized Vertical Expert Prefetcher
# ---------------------------------------------------------------------------


@dataclass
class PrefetchStats:
    submitted: int = 0
    inserted: int = 0
    useful: int = 0
    wasted: int = 0
    bytes_prefetched: int = 0
    predict_seconds: float = 0.0
    wait_seconds: float = 0.0
    cancelled: int = 0

    def reset(self) -> None:
        self.submitted = 0
        self.inserted = 0
        self.useful = 0
        self.wasted = 0
        self.bytes_prefetched = 0
        self.predict_seconds = 0.0
        self.wait_seconds = 0.0
        self.cancelled = 0

    def summary(self) -> dict[str, Any]:
        total_eval = self.useful + self.wasted
        precision = (100.0 * self.useful / total_eval) if total_eval > 0 else 0.0
        return {
            "submitted": self.submitted,
            "inserted": self.inserted,
            "useful": self.useful,
            "wasted": self.wasted,
            "cancelled": self.cancelled,
            "precision_pct": round(precision, 2),
            "prefetched_mib": round(self.bytes_prefetched / MIB, 2),
            "predict_seconds": round(self.predict_seconds, 3),
            "wait_seconds": round(self.wait_seconds, 3),
        }


class AsyncExpertPrefetcher:
    """Vertical layer `L -> L+d` SSD prefetcher supporting async vs serialized A/B modes."""

    def __init__(
        self,
        slot_bank: ExpertSlotBank,
        predictor: PrefetchPredictorRuntime,
        *,
        prefetch_m: int = 10,
        min_prob: float = 0.0,
        mtp_min_prob: float = 0.02,
        pipeline_mode: str = "async",
        io_threads: int = 4,
        max_batch_tokens: int = 8,
    ) -> None:
        if pipeline_mode not in ("async", "serialized"):
            raise ValueError(f"pipeline_mode must be 'async' or 'serialized', got {pipeline_mode!r}")
        self.slot_bank = slot_bank
        self.predictor = predictor
        self.depth = predictor.depth
        self.prefetch_m = int(prefetch_m)
        self.min_prob = float(min_prob)
        self.mtp_min_prob = float(mtp_min_prob)
        self.pipeline_mode = pipeline_mode
        self.max_batch_tokens = int(max_batch_tokens)

        self._pool = PosixPreadPool(
            slot_bank.store.expert_bytes,
            num_threads=io_threads,
            num_staging_buffers=max(24, prefetch_m * 4),
        )
        self._inflight: dict[str, dict[int, Future[int]]] = {}
        self._detached_reads: set[Future[int]] = set()
        self.stats = PrefetchStats()

    def build_prediction_for_layer(
        self, src_l: int, x: Any, *, batch_tokens: int = 1
    ) -> tuple[str, Any, Any | None, float] | None:
        """Build lazy prediction graph for `src_l + depth` to co-evaluate with router `indices`."""
        tgt_l = src_l + self.depth
        if tgt_l >= self.predictor.num_layers:
            return None
        tgt_key = str(tgt_l)
        if tgt_key not in self.slot_bank.capacities:
            return None
        thresh = self.mtp_min_prob if batch_tokens > 1 else self.min_prob
        res = self.predictor.build_top_m_graph(src_l, x, m=self.prefetch_m, min_prob=thresh)
        if res is None:
            return None
        return tgt_key, res[0], res[1], thresh

    def submit_predicted(
        self,
        tgt_key: str,
        pred_eids: list[int],
    ) -> None:
        """Schedule deduplicated `pread()`s for already-evaluated `pred_eids`."""
        inflight_l = self._inflight.get(tgt_key, {})
        to_fetch = [
            eid
            for eid in pred_eids
            if not self.slot_bank.has_expert(tgt_key, eid) and eid not in inflight_l
        ]
        if not to_fetch:
            return
        self._inflight[tgt_key] = inflight_l

        store = self.slot_bank.store
        fd = store._fds[tgt_key]
        ebytes = store.expert_bytes

        for eid in to_fetch:
            inflight_l[eid] = self._pool.submit(fd, eid * ebytes)
        self.stats.submitted += len(to_fetch)
        self.stats.bytes_prefetched += len(to_fetch) * ebytes

        # The serialized benchmark still finishes I/O before the next layer runs.
        if self.pipeline_mode == "serialized":
            t0 = time.perf_counter()
            wait(inflight_l.values())
            self.stats.wait_seconds += time.perf_counter() - t0

    def trigger_from_layer(self, src_l: int, x: Any) -> None:
        """Predict experts for `src_l + depth` and schedule deduplicated `pread()`s."""
        tgt_l = src_l + self.depth
        if tgt_l >= self.predictor.num_layers:
            return
        tgt_key = str(tgt_l)
        if tgt_key not in self.slot_bank.capacities:
            return

        batch_tokens = int(x.shape[0] * x.shape[1]) if x.ndim >= 2 else 1
        thresh = self.mtp_min_prob if batch_tokens > 1 else self.min_prob
        t0 = time.perf_counter()
        pred_eids = self.predictor.predict_top_m(src_l, x, m=self.prefetch_m, min_prob=thresh)
        self.stats.predict_seconds += time.perf_counter() - t0
        self.submit_predicted(tgt_key, pred_eids)

    def get_slot_view(self, sid: int) -> np.ndarray:
        return self._pool.get_view(sid)

    def release_slots(self, sids: list[int]) -> None:
        for sid in sids:
            self._pool.release_slot(sid)

    def _release_future_slot(self, future: Future[int]) -> None:
        if future.cancelled():
            return
        try:
            sid = future.result()
        except Exception:
            return
        self._pool.release_slot(sid)

    def claim_for_layer(self, layer_key: str, misses: list[int]) -> dict[int, Future[int]]:
        """Hand off reads for routed misses. Discard unused predictions without waiting."""
        inflight = self._inflight.pop(layer_key, None)
        if not inflight:
            return {}

        self._detached_reads = {future for future in self._detached_reads if not future.done()}
        selected = {eid: inflight.pop(eid) for eid in misses if eid in inflight}
        # Drain outstanding reads at flush even if decode fails before consuming them.
        self._detached_reads.update(future for future in selected.values() if not future.done())
        for future in inflight.values():
            self._discard(future)
        return selected

    def _discard(self, future: Future[int]) -> None:
        if future.cancel():
            self.stats.cancelled += 1
            self.stats.bytes_prefetched -= self.slot_bank.store.expert_bytes
            return
        self.stats.wasted += 1
        future.add_done_callback(self._release_future_slot)
        if not future.done():
            self._detached_reads.add(future)

    def record_inserted(self, count: int, wait_seconds: float) -> None:
        self.stats.useful += count
        self.stats.inserted += count
        self.stats.wait_seconds += wait_seconds
        self._detached_reads = {future for future in self._detached_reads if not future.done()}

    def flush(self) -> None:
        """Cancel queued reads and drain running reads before reusing or closing the store."""
        for inflight_l in self._inflight.values():
            for fut in inflight_l.values():
                self._discard(fut)
        self._inflight.clear()
        wait(self._detached_reads)
        self._detached_reads.clear()

    def close(self) -> None:
        self.flush()
        self._pool.close()
