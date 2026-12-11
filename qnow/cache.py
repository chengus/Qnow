"""Fixed-size Expert Slot Bank & pluggable eviction policies (Phase 1 #3).

Reads 4 KB page-aligned routed experts from the repacked per-layer binary store
via read-only `os.pread()` (1 syscall = 1.8125 MiB per expert), with strict
per-layer slot caps so unified memory stays bounded and macOS swap stays flat.

Supports:
- Batch-ready `T >= 1` token lookups (deduplicates unique experts per layer)
- Chunked streaming when prompt prefill touches more unique experts than slots
- Pluggable eviction policies: LRU and LRFU (extensible to Phase 3 learned policy)
- Uniform or non-uniform per-layer slot quotas (ready for Phase 2/3 budgeting)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
import ctypes
from dataclasses import dataclass, field
import fcntl
import json
import math
import mmap
import os
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Any, Callable, Iterator

import mlx.core as mx
import numpy as np

from qnow.native import get_mlx_buffer_ptr, get_native

if TYPE_CHECKING:
    from qnow.prefetcher import AsyncExpertPrefetcher


MIB = 1024**2
GIB = 1024**3

_DTYPE_MAP: dict[str, mx.Dtype] = {
    "U32": mx.uint32,
    "BF16": mx.bfloat16,
    "F16": mx.float16,
    "F32": mx.float32,
    "U8": mx.uint8,
}


@dataclass(slots=True)
class ExpertWeights:
    """The 9 quantized MLX tensors for a single routed MoE expert (1.8125 MiB)."""

    gate_w: mx.array
    gate_s: mx.array
    gate_b: mx.array
    up_w: mx.array
    up_s: mx.array
    up_b: mx.array
    down_w: mx.array
    down_s: mx.array
    down_b: mx.array

    @classmethod
    def from_blob(cls, blob: bytes, layout: list[dict[str, Any]]) -> ExpertWeights:
        """Single-copy blob load: 1 MLX uint8 transfer + 9 zero-copy views."""
        raw = mx.array(memoryview(blob), dtype=mx.uint8)
        arrays: dict[str, mx.array] = {}
        for item in layout:
            off = item["offset"]
            nbytes = item["nbytes"]
            dtype = _DTYPE_MAP[item["dtype"]]
            shape = tuple(item["shape"])
            arrays[item["name"]] = raw[off : off + nbytes].view(dtype).reshape(shape)
        return cls(
            gate_w=arrays["gate_proj.weight"],
            gate_s=arrays["gate_proj.scales"],
            gate_b=arrays["gate_proj.biases"],
            up_w=arrays["up_proj.weight"],
            up_s=arrays["up_proj.scales"],
            up_b=arrays["up_proj.biases"],
            down_w=arrays["down_proj.weight"],
            down_s=arrays["down_proj.scales"],
            down_b=arrays["down_proj.biases"],
        )


def _staging_to_stacked_tensors(
    staging_u8: np.ndarray,
    m: int,
    layout: list[dict[str, Any]],
) -> dict[str, mx.array]:
    """Single-transfer load from pre-allocated `(M, expert_bytes)` staging buffer -> 9 views."""
    raw = mx.array(staging_u8[:m], dtype=mx.uint8)
    stacked: dict[str, mx.array] = {}
    for item in layout:
        off = item["offset"]
        nbytes = item["nbytes"]
        dtype = _DTYPE_MAP[item["dtype"]]
        shape = (m,) + tuple(item["shape"])
        stacked[item["name"]] = raw[:, off : off + nbytes].view(dtype).reshape(shape)
    return stacked


def _blobs_to_stacked_tensors(
    blobs: list[bytes],
    layout: list[dict[str, Any]],
    expert_bytes: int,
) -> dict[str, mx.array]:
    """Pack `M` expert blobs in 1 single MLX transfer + 9 zero-copy stacked views `(M, ...)`."""
    m = len(blobs)
    if m == 1:
        raw = mx.array(memoryview(blobs[0]), dtype=mx.uint8).reshape(1, expert_bytes)
    else:
        buf = bytearray(m * expert_bytes)
        for i, b in enumerate(blobs):
            start = i * expert_bytes
            buf[start : start + expert_bytes] = b
        raw = mx.array(memoryview(buf), dtype=mx.uint8).reshape(m, expert_bytes)

    stacked: dict[str, mx.array] = {}
    for item in layout:
        off = item["offset"]
        nbytes = item["nbytes"]
        dtype = _DTYPE_MAP[item["dtype"]]
        shape = (m,) + tuple(item["shape"])
        stacked[item["name"]] = raw[:, off : off + nbytes].view(dtype).reshape(shape)
    return stacked


_LAYOUT_ATTR_MAP: dict[str, str] = {
    "gate_proj.weight": "gate_w",
    "gate_proj.scales": "gate_s",
    "gate_proj.biases": "gate_b",
    "up_proj.weight": "up_w",
    "up_proj.scales": "up_s",
    "up_proj.biases": "up_b",
    "down_proj.weight": "down_w",
    "down_proj.scales": "down_s",
    "down_proj.biases": "down_b",
}


class LayerSlotBank:
    """Pre-allocated contiguous MLX slot bank for one MoE layer (zero per-step `mx.stack` churn).

    Materializes all 9 unified-memory `MTLBuffer`s once at startup and caches their
    raw 4 KB page-aligned pointers so `qnow._native` can `preadv()` experts directly
    from NVMe SSD into GPU-visible slots with zero staging copies and zero scatter ops.
    """

    def __init__(self, capacity: int, layout: list[dict[str, Any]]) -> None:
        self.capacity = int(capacity)
        self.eid_to_slot: dict[int, int] = {}
        self.slot_to_eid: list[int | None] = [None] * self.capacity
        self.free_slots: list[int] = list(range(self.capacity - 1, -1, -1))

        meta = {item["name"]: (_DTYPE_MAP[item["dtype"]], tuple(item["shape"])) for item in layout}
        def _alloc(name: str) -> mx.array:
            dt, sh = meta[name]
            return mx.zeros((self.capacity,) + sh, dtype=dt)

        self.gate_w = _alloc("gate_proj.weight")
        self.gate_s = _alloc("gate_proj.scales")
        self.gate_b = _alloc("gate_proj.biases")
        self.up_w = _alloc("up_proj.weight")
        self.up_s = _alloc("up_proj.scales")
        self.up_b = _alloc("up_proj.biases")
        self.down_w = _alloc("down_proj.weight")
        self.down_s = _alloc("down_proj.scales")
        self.down_b = _alloc("down_proj.biases")

        # Materialize all 9 Metal buffers once and extract raw unified-memory pointers
        mx.eval(
            self.gate_w, self.gate_s, self.gate_b,
            self.up_w, self.up_s, self.up_b,
            self.down_w, self.down_s, self.down_b,
        )
        self._mtl_base_ptrs: ctypes.Array | None = None
        self._mtl_tensor_offsets: ctypes.Array | None = None
        self._mtl_tensor_bytes: ctypes.Array | None = None
        self._init_mtl_ptrs(layout)

    def _init_mtl_ptrs(self, layout: list[dict[str, Any]]) -> None:
        if get_native() is None:
            return
        # Verify layout is strictly contiguous from offset 0 so preadv() is 1:1 with disk
        ordered = sorted(layout, key=lambda it: int(it["offset"]))
        expected_off = 0
        ptrs: list[int] = []
        offs: list[int] = []
        nbytes_list: list[int] = []
        try:
            for item in ordered:
                off = int(item["offset"])
                nb = int(item["nbytes"])
                if off != expected_off:
                    return
                expected_off += nb
                attr = _LAYOUT_ATTR_MAP.get(item["name"])
                if attr is None:
                    return
                ptrs.append(get_mlx_buffer_ptr(getattr(self, attr)))
                offs.append(off)
                nbytes_list.append(nb)
        except Exception:
            return
        n = len(ptrs)
        self._mtl_base_ptrs = (ctypes.c_uint64 * n)(*ptrs)
        self._mtl_tensor_offsets = (ctypes.c_uint64 * n)(*offs)
        self._mtl_tensor_bytes = (ctypes.c_uint64 * n)(*nbytes_list)

    @property
    def resident_count(self) -> int:
        return len(self.eid_to_slot)

    def scatter_batch(self, slot_indices: list[int], stacked: dict[str, mx.array]) -> None:
        """Write `M` stacked experts into `slot_indices` in place."""
        idx = mx.array(slot_indices, dtype=mx.uint32)
        self.gate_w[idx] = stacked["gate_proj.weight"]
        self.gate_s[idx] = stacked["gate_proj.scales"]
        self.gate_b[idx] = stacked["gate_proj.biases"]
        self.up_w[idx] = stacked["up_proj.weight"]
        self.up_s[idx] = stacked["up_proj.scales"]
        self.up_b[idx] = stacked["up_proj.biases"]
        self.down_w[idx] = stacked["down_proj.weight"]
        self.down_s[idx] = stacked["down_proj.scales"]
        self.down_b[idx] = stacked["down_proj.biases"]

    def scatter_single(self, slot_idx: int, ew: ExpertWeights) -> None:
        self.gate_w[slot_idx] = ew.gate_w
        self.gate_s[slot_idx] = ew.gate_s
        self.gate_b[slot_idx] = ew.gate_b
        self.up_w[slot_idx] = ew.up_w
        self.up_s[slot_idx] = ew.up_s
        self.up_b[slot_idx] = ew.up_b
        self.down_w[slot_idx] = ew.down_w
        self.down_s[slot_idx] = ew.down_s
        self.down_b[slot_idx] = ew.down_b

    def clear(self) -> None:
        self.eid_to_slot.clear()
        self.slot_to_eid = [None] * self.capacity
        self.free_slots = list(range(self.capacity - 1, -1, -1))


# ---------------------------------------------------------------------------
# Pluggable Eviction Policies
# ---------------------------------------------------------------------------


class EvictionPolicy(ABC):
    """Interface for per-layer expert cache eviction policies."""

    @abstractmethod
    def on_access(self, expert_id: int) -> None:
        """Record a cache hit or insertion for `expert_id`."""

    @abstractmethod
    def select_victim(self, pinned: set[int]) -> int:
        """Return the cached `expert_id` to evict (excluding `pinned`)."""

    @abstractmethod
    def remove(self, expert_id: int) -> None:
        """Remove `expert_id` from policy tracking after eviction."""

    @abstractmethod
    def clear(self) -> None:
        """Reset all policy state."""


class LRUPolicy(EvictionPolicy):
    """Least Recently Used eviction policy (O(1) access and eviction)."""

    def __init__(self) -> None:
        self._order: OrderedDict[int, None] = OrderedDict()

    def on_access(self, expert_id: int) -> None:
        if expert_id in self._order:
            self._order.move_to_end(expert_id)
        else:
            self._order[expert_id] = None

    def select_victim(self, pinned: set[int]) -> int:
        for eid in self._order:
            if eid not in pinned:
                return eid
        raise RuntimeError("All cached slots are pinned; cannot select an eviction victim.")

    def remove(self, expert_id: int) -> None:
        self._order.pop(expert_id, None)

    def clear(self) -> None:
        self._order.clear()


class LRFUPolicy(EvictionPolicy):
    """Least Recently / Frequently Used (CRF) eviction policy (vectorized NumPy).

    Score update on access at logical clock `t`:
        C_e(t) = C_e(t_last) * (0.5 ** (decay_lambda * (t - t_last))) + 1.0
    Smaller `decay_lambda` behaves more like LFU; larger behaves more like LRU.
    """

    def __init__(self, decay_lambda: float = 0.01, *, num_experts: int = 256) -> None:
        self.decay_lambda = float(decay_lambda)
        self._num_experts = int(num_experts)
        self._clock: int = 0
        self._resident = np.zeros(self._num_experts, dtype=np.bool_)
        self._scores = np.zeros(self._num_experts, dtype=np.float64)
        self._last_t = np.zeros(self._num_experts, dtype=np.int64)

    def _decayed(self, score: float, last_t: int) -> float:
        dt = self._clock - last_t
        if dt <= 0:
            return score
        return score * math.pow(0.5, self.decay_lambda * dt)

    def on_access(self, expert_id: int) -> None:
        self._clock += 1
        if not self._resident[expert_id]:
            self._resident[expert_id] = True
            self._scores[expert_id] = 1.0
            self._last_t[expert_id] = self._clock
        else:
            self._scores[expert_id] = self._decayed(
                float(self._scores[expert_id]), int(self._last_t[expert_id])
            ) + 1.0
            self._last_t[expert_id] = self._clock

    def select_victim(self, pinned: set[int]) -> int:
        mask = self._resident.copy()
        for eid in pinned:
            if 0 <= eid < self._num_experts:
                mask[eid] = False
        if not mask.any():
            raise RuntimeError("All cached slots are pinned; cannot select an eviction victim.")
        dt = self._clock - self._last_t
        crf = np.where(mask, self._scores * np.exp2(-self.decay_lambda * dt), np.inf)
        return int(np.argmin(crf))

    def remove(self, expert_id: int) -> None:
        self._resident[expert_id] = False
        self._scores[expert_id] = 0.0
        self._last_t[expert_id] = 0

    def clear(self) -> None:
        self._clock = 0
        self._resident.fill(False)
        self._scores.fill(0.0)
        self._last_t.fill(0)


class S3FIFOPolicy(EvictionPolicy):
    """S3-FIFO eviction policy (Yang et al., SOSP '23) with O(1) operations."""

    def __init__(self, capacity: int = 36, *, small_ratio: float = 0.1) -> None:
        self._cap = max(8, int(capacity))
        self._s_cap = max(1, int(round(self._cap * small_ratio)))
        self._g_cap = self._cap
        self._small: deque[int] = deque()
        self._main: deque[int] = deque()
        self._ghost: OrderedDict[int, None] = OrderedDict()
        self._freq: dict[int, int] = {}

    def on_access(self, expert_id: int) -> None:
        if expert_id in self._freq:
            if self._freq[expert_id] < 3:
                self._freq[expert_id] += 1
            return
        self._freq[expert_id] = 0
        if expert_id in self._ghost:
            del self._ghost[expert_id]
            self._main.append(expert_id)
        else:
            self._small.append(expert_id)

    def select_victim(self, pinned: set[int]) -> int:
        # 1. Evict from Small queue if above target size
        while len(self._small) > self._s_cap:
            rotations = 0
            while self._small and rotations < len(self._small):
                v = self._small.popleft()
                if v not in self._freq:
                    continue
                if v in pinned:
                    self._small.append(v)
                    rotations += 1
                    continue
                if self._freq[v] > 0:
                    self._freq[v] = 0
                    self._main.append(v)
                else:
                    self._ghost[v] = None
                    if len(self._ghost) > self._g_cap:
                        self._ghost.popitem(last=False)
                    return v
            break

        # 2. Evict from Main queue (clock/second-chance)
        max_iters = max(4 * len(self._main) + 4, 8)
        for _ in range(max_iters):
            if not self._main:
                break
            v = self._main.popleft()
            if v not in self._freq:
                continue
            if v in pinned:
                self._main.append(v)
                continue
            if self._freq[v] > 0:
                self._freq[v] -= 1
                self._main.append(v)
            else:
                return v

        # 3. Fallback: evict any non-pinned from Small queue
        for _ in range(len(self._small)):
            v = self._small.popleft()
            if v not in self._freq:
                continue
            if v in pinned:
                self._small.append(v)
                continue
            self._ghost[v] = None
            if len(self._ghost) > self._g_cap:
                self._ghost.popitem(last=False)
            return v

        # 4. Last-resort scan
        for eid in self._freq:
            if eid not in pinned:
                return eid
        raise RuntimeError("All cached slots are pinned; cannot select an eviction victim.")

    def remove(self, expert_id: int) -> None:
        self._freq.pop(expert_id, None)

    def clear(self) -> None:
        self._small.clear()
        self._main.clear()
        self._ghost.clear()
        self._freq.clear()


class LearnedEvictionPolicy(EvictionPolicy):
    """Phase 3 Goal #2 hybrid eviction policy: EMA(h_L) reuse head + LRFU CRF (vectorized)."""

    def __init__(
        self,
        *,
        w_ctx: float = 0.6,
        decay_lambda: float = 0.01,
        num_experts: int = 256,
    ) -> None:
        self.w_ctx = float(w_ctx)
        self.w_crf = 1.0 - self.w_ctx
        self.decay_lambda = float(decay_lambda)
        self._num_experts = int(num_experts)
        self._clock: int = 0
        self._resident = np.zeros(self._num_experts, dtype=np.bool_)
        self._scores = np.zeros(self._num_experts, dtype=np.float64)
        self._last_t = np.zeros(self._num_experts, dtype=np.int64)
        self._pinned_mask = np.zeros(self._num_experts, dtype=np.uint8)
        self._p_ctx: np.ndarray | None = None
        self._native = get_native()

    def set_context_scores(self, p_ctx: np.ndarray) -> None:
        """Update predicted reuse probabilities `(256,)` for the current token/step."""
        self._p_ctx = np.asarray(p_ctx, dtype=np.float64)

    def _decayed(self, score: float, last_t: int) -> float:
        dt = self._clock - last_t
        if dt <= 0:
            return score
        return score * math.pow(0.5, self.decay_lambda * dt)

    def on_access(self, expert_id: int) -> None:
        self._clock += 1
        if not self._resident[expert_id]:
            self._resident[expert_id] = True
            self._scores[expert_id] = 1.0
            self._last_t[expert_id] = self._clock
        else:
            self._scores[expert_id] = self._decayed(
                float(self._scores[expert_id]), int(self._last_t[expert_id])
            ) + 1.0
            self._last_t[expert_id] = self._clock

    def select_victim(self, pinned: set[int]) -> int:
        if self._native is not None:
            pm = self._pinned_mask
            pm.fill(0)
            for eid in pinned:
                if 0 <= eid < self._num_experts:
                    pm[eid] = 1
            v = self._native.select_victim_learned(
                self._resident,
                self._scores,
                self._last_t,
                self._p_ctx,
                pm,
                self._clock,
                self.decay_lambda,
                self.w_ctx,
            )
            if v < 0:
                raise RuntimeError("All cached slots are pinned; cannot select an eviction victim.")
            return v
        mask = self._resident.copy()
        for eid in pinned:
            if 0 <= eid < self._num_experts:
                mask[eid] = False
        if not mask.any():
            raise RuntimeError("All cached slots are pinned; cannot select an eviction victim.")
        dt = self._clock - self._last_t
        crf = self._scores * np.exp2(-self.decay_lambda * dt)
        if self._p_ctx is not None:
            keep = self.w_crf * (crf / (1.0 + crf)) + self.w_ctx * self._p_ctx
        else:
            keep = crf
        keep = np.where(mask, keep, np.inf)
        return int(np.argmin(keep))

    def remove(self, expert_id: int) -> None:
        self._resident[expert_id] = False
        self._scores[expert_id] = 0.0
        self._last_t[expert_id] = 0

    def clear(self) -> None:
        self._clock = 0
        self._resident.fill(False)
        self._scores.fill(0.0)
        self._last_t.fill(0)
        self._p_ctx = None


def make_policy(
    name: str,
    *,
    lrfu_lambda: float = 0.01,
    capacity: int = 36,
    w_ctx: float = 0.6,
) -> EvictionPolicy:
    low = name.strip().lower()
    if low == "lru":
        return LRUPolicy()
    if low == "lrfu":
        return LRFUPolicy(decay_lambda=lrfu_lambda)
    if low in ("s3fifo", "s3-fifo"):
        return S3FIFOPolicy(capacity=capacity)
    if low == "learned":
        return LearnedEvictionPolicy(w_ctx=w_ctx, decay_lambda=lrfu_lambda)
    raise ValueError(
        f"Unknown eviction policy {name!r}. Choose 'lru', 'lrfu', 's3fifo', or 'learned'."
    )


# ---------------------------------------------------------------------------
# Read-Only Repacked Expert Store
# ---------------------------------------------------------------------------


def _load_libc_pread() -> Any:
    import ctypes.util

    libc_name = ctypes.util.find_library("c") or "libc.dylib"
    libc = ctypes.CDLL(libc_name)
    pread_fn = libc.pread
    pread_fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
    pread_fn.restype = ctypes.c_ssize_t
    return pread_fn


class ExpertStore:
    """Read-only `libc.pread()` reader over the repacked per-layer `.bin` files.

    Uses a pre-allocated contiguous NumPy staging buffer so `pread_into_staging()`
    performs zero per-step `bytes` / `bytearray` allocations and releases the GIL
    across worker threads.
    """

    def __init__(
        self,
        experts_dir: str | Path,
        *,
        io_threads: int = 4,
        no_os_cache: bool = True,
        staging_slots: int = 16,
    ) -> None:
        self.experts_dir = Path(experts_dir)
        self.no_os_cache = no_os_cache
        index_path = self.experts_dir / "index.json"
        if not index_path.exists():
            raise FileNotFoundError(
                f"Repacked expert index not found at {index_path}. "
                "Run `uv run python scripts/phase1/repack_experts.py` first."
            )
        self.index: dict[str, Any] = json.loads(index_path.read_text(encoding="utf-8"))
        self.expert_bytes: int = int(self.index["expert_bytes"])
        self.num_experts_per_layer: int = int(self.index["num_experts_per_layer"])
        self.layout: list[dict[str, Any]] = self.index["expert_layout"]
        self.quantization: dict[str, dict[str, Any]] = self.index["quantization"]

        self._fds: dict[str, int] = {}
        f_nocache = getattr(fcntl, "F_NOCACHE", 48) if sys.platform == "darwin" else None
        for layer_key, meta in self.index["layers"].items():
            bin_path = self.experts_dir / meta["file"]
            if not bin_path.exists():
                raise FileNotFoundError(f"Missing repacked layer file: {bin_path}")
            fd = os.open(bin_path, os.O_RDONLY)
            if no_os_cache and f_nocache is not None:
                try:
                    fcntl.fcntl(fd, f_nocache, 1)
                except OSError:
                    pass
            self._fds[layer_key] = fd

        self._io_threads = max(1, int(io_threads))
        self._native = get_native()
        self._native_pool: int = (
            self._native.pool_create(self._io_threads) if self._native is not None else 0
        )

        self._pread = _load_libc_pread()
        self._staging_slots = max(8, int(staging_slots))
        # Only allocate the fallback mmap staging buffer if native zero-copy preadv is unavailable
        if self._native is None:
            self._staging_mm: mmap.mmap | None = mmap.mmap(
                -1, self._staging_slots * self.expert_bytes
            )
            self._staging: np.ndarray | None = np.frombuffer(
                self._staging_mm, dtype=np.uint8
            ).reshape(self._staging_slots, self.expert_bytes)
            self._staging_base_ptr = int(self._staging.ctypes.data)
            self._pool: ThreadPoolExecutor | None = (
                ThreadPoolExecutor(max_workers=self._io_threads) if self._io_threads > 1 else None
            )
        else:
            self._staging_mm = None
            self._staging = None
            self._staging_base_ptr = 0
            self._pool = None

    @property
    def layer_keys(self) -> list[str]:
        return list(self._fds.keys())

    def _pread_into_ptr(self, fd: int, dst_ptr: int, offset: int) -> None:
        n = self._pread(fd, dst_ptr, self.expert_bytes, offset)
        if n != self.expert_bytes:
            err = ctypes.get_errno()
            raise OSError(
                err,
                f"libc.pread short read at offset={offset}: {n} != {self.expert_bytes} (errno={err})",
            )

    def pread_into_staging(
        self, layer_key: str, expert_ids: list[int], *, reserved_slots: int = 0
    ) -> np.ndarray:
        """Read experts into the staging buffer, with optional room for prefetched rows.

        Reuses the pre-allocated buffer when the reads and reserved rows fit.
        Demand reads write directly into staging without an intermediate copy.
        """
        m = len(expert_ids)
        total_slots = m + reserved_slots
        if total_slots == 0:
            return self._staging[:0]

        if total_slots <= self._staging_slots:
            buf = self._staging
            base_ptr = self._staging_base_ptr
        else:
            buf = np.empty((total_slots, self.expert_bytes), dtype=np.uint8)
            base_ptr = int(buf.ctypes.data)

        if m == 0:
            return buf
        fd = self._fds[layer_key]
        ebytes = self.expert_bytes
        if m == 1 or self._pool is None:
            for i, eid in enumerate(expert_ids):
                self._pread_into_ptr(fd, base_ptr + i * ebytes, eid * ebytes)
        else:
            futs = [
                self._pool.submit(self._pread_into_ptr, fd, base_ptr + i * ebytes, eid * ebytes)
                for i, eid in enumerate(expert_ids)
            ]
            try:
                for fut in futs:
                    fut.result()
            except BaseException:
                # Other workers may still be writing into the reusable staging buffer.
                wait(futs)
                raise
        return buf

    def pread_raw(self, layer_key: str, expert_id: int) -> bytes:
        fd = self._fds[layer_key]
        blob = os.pread(fd, self.expert_bytes, expert_id * self.expert_bytes)
        if len(blob) != self.expert_bytes:
            raise IOError(
                f"Short pread on layer={layer_key} expert={expert_id}: "
                f"{len(blob)} != {self.expert_bytes}"
            )
        return blob

    def pread_batch(self, layer_key: str, expert_ids: list[int]) -> dict[int, bytes]:
        if not expert_ids:
            return {}
        if len(expert_ids) == 1 or self._pool is None:
            return {eid: self.pread_raw(layer_key, eid) for eid in expert_ids}
        futures = {eid: self._pool.submit(self.pread_raw, layer_key, eid) for eid in expert_ids}
        return {eid: fut.result() for eid, fut in futures.items()}

    def close(self) -> None:
        if getattr(self, "_native", None) is not None and getattr(self, "_native_pool", 0):
            self._native.pool_destroy(self._native_pool)
            self._native_pool = 0
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
        if getattr(self, "_staging", None) is not None:
            self._staging = None  # release buffer export before closing mmap
        if getattr(self, "_staging_mm", None) is not None:
            try:
                self._staging_mm.close()
            except Exception:
                pass
            self._staging_mm = None

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Fixed-Size Expert Slot Bank
# ---------------------------------------------------------------------------


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    bytes_read: int = 0
    pread_calls: int = 0
    pread_seconds: float = 0.0
    per_layer_hits: dict[str, int] = field(default_factory=dict)
    per_layer_misses: dict[str, int] = field(default_factory=dict)

    @property
    def total_lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        total = self.total_lookups
        return (self.hits / total) if total > 0 else 0.0

    @property
    def avg_pread_ms(self) -> float:
        return (1000.0 * self.pread_seconds / self.pread_calls) if self.pread_calls > 0 else 0.0

    def reset(self) -> None:
        self.hits = 0
        self.misses = 0
        self.bytes_read = 0
        self.pread_calls = 0
        self.pread_seconds = 0.0
        self.per_layer_hits.clear()
        self.per_layer_misses.clear()

    def summary(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_pct": round(100.0 * self.hit_rate, 2),
            "pread_calls": self.pread_calls,
            "ssd_read_mib": round(self.bytes_read / MIB, 2),
            "pread_seconds": round(self.pread_seconds, 3),
            "avg_pread_ms": round(self.avg_pread_ms, 3),
        }


def compute_slots_per_layer(
    ram_budget_gib: float,
    *,
    num_layers: int = 40,
    expert_bytes: int = 1_900_544,
    backbone_gib: float = 2.82,
    kv_state_gib: float = 0.24,
    runtime_gib: float = 0.25,
    min_slots_per_layer: int = 8,
) -> int:
    """Compute uniform per-layer slot count that stays inside `ram_budget_gib`."""
    avail_gib = ram_budget_gib - backbone_gib - kv_state_gib - runtime_gib
    if avail_gib <= 0:
        return min_slots_per_layer
    avail_bytes = int(avail_gib * GIB)
    slots = avail_bytes // (num_layers * expert_bytes)
    return max(min_slots_per_layer, min(256, slots))


def load_non_uniform_slots(
    phase2_json_path: str | Path,
    ram_budget_gib: float,
    *,
    num_layers: int = 40,
    include_mtp: bool = False,
    mtp_slots: int = 32,
) -> dict[str, int] | None:
    """Scale Phase 2's learned non-uniform per-layer slot distribution to `ram_budget_gib`."""
    path = Path(phase2_json_path)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    allocs = data.get("non_uniform_allocation", [])
    if not allocs:
        return None

    # Compute exact target total slots for main layers
    uni_cap = compute_slots_per_layer(
        ram_budget_gib,
        num_layers=num_layers + (1 if include_mtp else 0),
        backbone_gib=2.87 if include_mtp else 2.82,
    )
    target_main_slots = uni_cap * num_layers
    target_expert_gib = (target_main_slots * 1_900_544) / GIB

    # Pick closest budget entry from Phase 2 and scale proportionally to exact total slots
    closest = min(allocs, key=lambda x: abs(float(x["budget_gib"]) - target_expert_gib))
    raw = [int(x) for x in closest["non_uniform_slots"]]
    if len(raw) != num_layers:
        return None

    scale = target_main_slots / max(1, sum(raw))
    scaled = [max(8, min(256, int(round(c * scale)))) for c in raw]
    # Adjust rounding drift to match target_main_slots exactly
    diff = target_main_slots - sum(scaled)
    idx = 0
    while diff != 0 and idx < num_layers * 8:
        l = idx % num_layers
        if diff > 0 and scaled[l] < 256:
            scaled[l] += 1
            diff -= 1
        elif diff < 0 and scaled[l] > 8:
            scaled[l] -= 1
            diff += 1
        idx += 1

    out = {str(i): scaled[i] for i in range(num_layers)}
    if include_mtp:
        out["mtp.0"] = max(8, min(256, mtp_slots if mtp_slots else uni_cap))
    return out


class ExpertSlotBank:
    """Fixed-capacity per-layer unified-memory cache for routed MoE experts."""

    def __init__(
        self,
        store: ExpertStore,
        *,
        slots_per_layer: int | None = None,
        per_layer_slots: dict[str, int] | None = None,
        ram_budget_gib: float = 6.0,
        policy: str = "lru",
        lrfu_lambda: float = 0.01,
        w_ctx: float = 0.6,
        layer_keys: list[str] | None = None,
    ) -> None:
        self.store = store
        self.policy_name = policy
        self.lrfu_lambda = lrfu_lambda
        self.w_ctx = w_ctx
        keys = layer_keys if layer_keys is not None else [k for k in store.layer_keys if not k.startswith("mtp.")]

        if per_layer_slots is not None:
            self.capacities: dict[str, int] = {k: max(8, int(per_layer_slots[k])) for k in keys}
        else:
            if slots_per_layer is None:
                slots_per_layer = compute_slots_per_layer(
                    ram_budget_gib,
                    num_layers=len(keys),
                    expert_bytes=store.expert_bytes,
                )
            cap = max(8, min(store.num_experts_per_layer, int(slots_per_layer)))
            self.capacities = {k: cap for k in keys}

        # Fixed-capacity per-layer contiguous stacked banks for fused mx.gather_qmm
        self._banks: dict[str, LayerSlotBank] = {
            k: LayerSlotBank(self.capacities[k], store.layout) for k in keys
        }
        self._policies: dict[str, EvictionPolicy] = {
            k: make_policy(policy, lrfu_lambda=lrfu_lambda, capacity=self.capacities[k], w_ctx=w_ctx)
            for k in keys
        }
        self.stats = CacheStats()
        self.graph_routes = None
        self.on_lookup: Callable[[str, list[int], dict[int, Future[bytes]], list[int]], None] | None = None
        self.on_layer_complete: Callable[[str, list[int], int], None] | None = None

    def get_bank(self, layer_key: str) -> LayerSlotBank:
        return self._banks[layer_key]

    def has_expert(self, layer_key: str, expert_id: int) -> bool:
        return expert_id in self._banks[layer_key].eid_to_slot

    def set_context_scores(self, layer_key: str, p_ctx: np.ndarray) -> None:
        pol = self._policies.get(layer_key)
        if isinstance(pol, LearnedEvictionPolicy):
            pol.set_context_scores(p_ctx)

    def _alloc_slot_for(self, layer_key: str, expert_id: int, pinned: set[int]) -> int:
        bank = self._banks[layer_key]
        pol = self._policies[layer_key]
        existing = bank.eid_to_slot.get(expert_id)
        if existing is not None:
            pol.on_access(expert_id)
            return existing

        if bank.free_slots:
            slot_idx = bank.free_slots.pop()
        else:
            victim = pol.select_victim(pinned)
            slot_idx = bank.eid_to_slot.pop(victim)
            pol.remove(victim)

        bank.eid_to_slot[expert_id] = slot_idx
        bank.slot_to_eid[slot_idx] = expert_id
        pol.on_access(expert_id)
        return slot_idx

    def insert_prefetched(
        self,
        layer_key: str,
        expert_id: int,
        weights: ExpertWeights,
        *,
        pinned: set[int] | None = None,
    ) -> bool:
        """Insert a speculatively prefetched expert if not already resident."""
        bank = self._banks[layer_key]
        if expert_id in bank.eid_to_slot:
            return False
        slot_idx = self._alloc_slot_for(layer_key, expert_id, pinned or set())
        bank.scatter_single(slot_idx, weights)
        return True

    def insert_prefetched_batch(
        self,
        layer_key: str,
        expert_ids: list[int],
        blobs: list[bytes],
        *,
        pinned: set[int] | None = None,
    ) -> list[int]:
        """Insert a batch of prefetched experts in a single MLX transfer + 1 batched scatter."""
        bank = self._banks[layer_key]
        pin_set = pinned or set(expert_ids)
        new_eids: list[int] = []
        new_blobs: list[bytes] = []
        for eid, blob in zip(expert_ids, blobs, strict=True):
            if eid not in bank.eid_to_slot:
                new_eids.append(eid)
                new_blobs.append(blob)
        if not new_eids:
            return []
        slot_indices = [self._alloc_slot_for(layer_key, eid, pin_set) for eid in new_eids]
        stacked = _blobs_to_stacked_tensors(new_blobs, self.store.layout, self.store.expert_bytes)
        bank.scatter_batch(slot_indices, stacked)
        return new_eids

    @property
    def total_capacity_slots(self) -> int:
        return sum(self.capacities.values())

    @property
    def total_capacity_bytes(self) -> int:
        return self.total_capacity_slots * self.store.expert_bytes

    @property
    def resident_slots(self) -> int:
        return sum(b.resident_count for b in self._banks.values())

    @property
    def resident_bytes(self) -> int:
        return self.resident_slots * self.store.expert_bytes

    def _load_misses(
        self,
        layer_key: str,
        misses: list[int],
        pinned: set[int],
        prefetched: dict[int, Future[int]],
        prefetcher: AsyncExpertPrefetcher | None,
    ) -> None:
        prefetched_ids = [eid for eid in misses if eid in prefetched] if prefetched else []
        demand_ids = [eid for eid in misses if eid not in prefetched] if prefetched_ids else misses
        bank = self._banks[layer_key]
        native = self.store._native

        # Option 2 Zero-Copy Native Path: preadv() directly into the 9 MTLBuffer slots
        # (0 staging buffer, 0 mx.array copy, 0 LayerSlotBank.scatter_batch Metal ops!)
        if native is not None and bank._mtl_base_ptrs is not None:
            if demand_ids:
                demand_slots = [self._alloc_slot_for(layer_key, eid, pinned) for eid in demand_ids]
                t0 = time.perf_counter()
                native.preadv_batch(
                    self.store._native_pool,
                    self.store._fds[layer_key],
                    bank._mtl_base_ptrs,
                    bank._mtl_tensor_bytes,
                    self.store.expert_bytes,
                    demand_ids,
                    demand_slots,
                )
                self.stats.pread_seconds += time.perf_counter() - t0
                self.stats.pread_calls += len(demand_ids)
                self.stats.bytes_read += len(demand_ids) * self.store.expert_bytes

            if prefetched_ids and prefetcher is not None:
                pref_slots = [self._alloc_slot_for(layer_key, eid, pinned) for eid in prefetched_ids]
                t0 = time.perf_counter()
                sids: list[int] = []
                try:
                    for eid, slot_idx in zip(prefetched_ids, pref_slots, strict=True):
                        sid = prefetched[eid].result()
                        sids.append(sid)
                        view = prefetcher.get_slot_view(sid)
                        native.copy_blob_to_slot(
                            int(view.ctypes.data),
                            bank._mtl_base_ptrs,
                            bank._mtl_tensor_offsets,
                            bank._mtl_tensor_bytes,
                            slot_idx,
                        )
                finally:
                    prefetcher.release_slots(sids)
                prefetcher.record_inserted(len(prefetched_ids), time.perf_counter() - t0)
            return

        # Fallback Python/MLX staging + scatter path
        if not demand_ids and len(prefetched_ids) == 1 and prefetcher is not None:
            t0 = time.perf_counter()
            sid = prefetched[prefetched_ids[0]].result()
            wait_seconds = time.perf_counter() - t0
            try:
                view = prefetcher.get_slot_view(sid)
                stacked = _staging_to_stacked_tensors(view[None, :], 1, self.store.layout)
            finally:
                prefetcher.release_slots([sid])
            slot_indices = [self._alloc_slot_for(layer_key, prefetched_ids[0], pinned)]
            self._banks[layer_key].scatter_batch(slot_indices, stacked)
            prefetcher.record_inserted(1, wait_seconds)
            return

        # Start the uncovered reads while the selected prefetches are still running.
        t0 = time.perf_counter()
        staging = self.store.pread_into_staging(
            layer_key, demand_ids, reserved_slots=len(prefetched_ids)
        )
        if demand_ids:
            self.stats.pread_seconds += time.perf_counter() - t0
            self.stats.pread_calls += len(demand_ids)
            self.stats.bytes_read += len(demand_ids) * self.store.expert_bytes

        wait_seconds = 0.0
        load_order = demand_ids
        if prefetched_ids and prefetcher is not None:
            t0 = time.perf_counter()
            sids: list[int] = []
            try:
                for row, eid in enumerate(prefetched_ids, start=len(demand_ids)):
                    sid = prefetched[eid].result()
                    sids.append(sid)
                    staging[row] = prefetcher.get_slot_view(sid)
            finally:
                prefetcher.release_slots(sids)
            wait_seconds = time.perf_counter() - t0
            load_order = demand_ids + prefetched_ids

        stacked = _staging_to_stacked_tensors(staging, len(load_order), self.store.layout)
        slot_indices = [self._alloc_slot_for(layer_key, eid, pinned) for eid in load_order]
        self._banks[layer_key].scatter_batch(slot_indices, stacked)
        if prefetched_ids and prefetcher is not None:
            prefetcher.record_inserted(len(prefetched_ids), wait_seconds)

    def fetch_slot_chunks(
        self,
        layer_key: str,
        unique_expert_ids: list[int],
        *,
        on_eviction_needed: Callable[[], np.ndarray | None] | None = None,
        prefetcher: AsyncExpertPrefetcher | None = None,
    ) -> Iterator[tuple[LayerSlotBank, dict[int, int]]]:
        """Yield `(bank, {expert_id: slot_idx})` covering all `unique_expert_ids`."""
        bank = self._banks[layer_key]
        pol = self._policies[layer_key]
        cap = self.capacities[layer_key]

        hits: list[int] = []
        misses: list[int] = []
        for eid in unique_expert_ids:
            if eid in bank.eid_to_slot:
                hits.append(eid)
            else:
                misses.append(eid)

        prefetched = prefetcher.claim_for_layer(layer_key, misses) if prefetcher is not None else {}
        # Cache hits include selected prefetches that replace a demand read.
        n_hits = len(hits) + len(prefetched)
        n_misses = len(misses) - len(prefetched)
        self.stats.hits += n_hits
        self.stats.misses += n_misses
        self.stats.per_layer_hits[layer_key] = self.stats.per_layer_hits.get(layer_key, 0) + n_hits
        self.stats.per_layer_misses[layer_key] = self.stats.per_layer_misses.get(layer_key, 0) + n_misses
        if self.on_lookup is not None:
            self.on_lookup(layer_key, hits, prefetched, misses)

        for eid in hits:
            pol.on_access(eid)

        # Lazily refresh learned eviction context ONLY if eviction is actually needed
        if misses and on_eviction_needed is not None and (bank.resident_count + len(misses) > cap):
            p_ctx = on_eviction_needed()
            if p_ctx is not None:
                self.set_context_scores(layer_key, p_ctx)

        # Fast path: entire working set fits in this layer's slot bank
        if len(unique_expert_ids) <= cap:
            if misses:
                self._load_misses(layer_key, misses, set(unique_expert_ids), prefetched, prefetcher)
            yield bank, {eid: bank.eid_to_slot[eid] for eid in unique_expert_ids}
            return

        # Prefill chunked path: serve all hits first before evicting any of them
        if hits:
            yield bank, {eid: bank.eid_to_slot[eid] for eid in hits}

        for start in range(0, len(misses), cap):
            chunk = misses[start : start + cap]
            self._load_misses(layer_key, chunk, set(chunk), prefetched, prefetcher)
            yield bank, {eid: bank.eid_to_slot[eid] for eid in chunk}

    def clear(self) -> None:
        for b in self._banks.values():
            b.clear()
        for pol in self._policies.values():
            pol.clear()
        self.stats.reset()
