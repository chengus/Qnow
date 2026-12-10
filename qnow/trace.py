"""Routing & hidden-state trace collection utilities for Qnow (Phase 2 #1).

Provides:
- `TracingSparseMoeBlock` & `attach_trace_hooks`: zero-duplicate-compute wrapper
  around Qwen4's `SparseMoeBlock` that captures sorted `top_k_ids`,
  `top_k_weights`, and per-token `int8`-quantized pre-MoE hidden states `h_L`.
- `TraceCollector`: bounded-RAM per-sequence accumulator that flushes atomic
  split shards (`routing/seq_XXXX.npz` and `hidden/seq_XXXX.npz`).
- `export_router_weights`: saves `[40, 256, 2048]` float16 router matrices once
  so Phase 2 Task 3 (`prefetch_sim.py`) and Phase 3 can run fully offline.
- `load_trace_manifest` & `iter_trace_shards`: readers for downstream simulators.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator

import numpy as np


def quantize_hidden_int8_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-token absmax int8 quantization (NumPy reference/utility).

    Args:
        x: Array of shape `(..., D)` in float16/bfloat16/float32.

    Returns:
        `(q, scale)` where `q` is `int8` of shape `(..., D)` and `scale` is
        `float16` of shape `(...)`.
    """
    x_f32 = np.asarray(x, dtype=np.float32)
    absmax = np.max(np.abs(x_f32), axis=-1)
    scale_f32 = np.maximum(absmax / 127.0, 1e-8)
    scale_f16 = scale_f32.astype(np.float16)
    # Quantize against the stored fp16 scale so dequantization matches exactly
    denom = np.maximum(scale_f16.astype(np.float32), 1e-8)[..., None]
    q = np.clip(np.rint(x_f32 / denom), -127.0, 127.0).astype(np.int8)
    return q, scale_f16


def dequantize_hidden_int8_np(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Dequantize `(q, scale)` produced by `quantize_hidden_int8_*` to float32."""
    return q.astype(np.float32) * scale.astype(np.float32)[..., None]


def quantize_hidden_int8_mlx(x: Any) -> tuple[Any, Any]:
    """Symmetric per-token absmax int8 quantization in MLX.

    Args:
        x: `mx.array` of shape `(N, D)`.

    Returns:
        `(q_int8, scale_fp16)` MLX arrays of shapes `(N, D)` and `(N,)`.
    """
    import mlx.core as mx

    x_f32 = x.astype(mx.float32)
    absmax = mx.max(mx.abs(x_f32), axis=-1)
    scale_f16 = mx.maximum(absmax / 127.0, 1e-8).astype(mx.float16)
    denom = mx.maximum(scale_f16.astype(mx.float32), 1e-8)[:, None]
    q = mx.clip(mx.round(x_f32 / denom), -127.0, 127.0).astype(mx.int8)
    return q, scale_f16


def select_hidden_indices(
    start_pos: int,
    length: int,
    *,
    stride: int,
    window: int,
) -> list[int]:
    """Return local offsets `0..length-1` whose global pos falls in a sample window."""
    if stride <= 0 or window <= 0:
        return []
    if stride == 1 or window >= stride:
        return list(range(length))
    return [i for i in range(length) if ((start_pos + i) % stride) < window]


def _atomic_savez(path: Path, **arrays: np.ndarray) -> int:
    """Write an uncompressed `.npz` atomically and return its size in bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)
    return path.stat().st_size


class TraceCollector:
    """Per-sequence accumulator for MoE routing traces and dense `int8` hidden states."""

    def __init__(
        self,
        *,
        num_layers: int = 40,
        top_k: int = 8,
        hidden_dim: int = 2048,
        hidden_stride: int = 1,
        hidden_window: int = 1,
    ) -> None:
        self.num_layers = int(num_layers)
        self.top_k = int(top_k)
        self.hidden_dim = int(hidden_dim)
        self.hidden_stride = int(hidden_stride)
        self.hidden_window = int(hidden_window)
        self.enabled: bool = False

        self._layer_pos: list[int] = [0] * self.num_layers
        self._ids: list[list[np.ndarray]] = [[] for _ in range(self.num_layers)]
        self._weights: list[list[np.ndarray]] = [[] for _ in range(self.num_layers)]
        self._h_pos: list[list[np.ndarray]] = [[] for _ in range(self.num_layers)]
        self._h_int8: list[list[np.ndarray]] = [[] for _ in range(self.num_layers)]
        self._h_scales: list[list[np.ndarray]] = [[] for _ in range(self.num_layers)]

    def begin_sequence(self) -> None:
        """Reset all per-sequence buffers and enable recording."""
        self._layer_pos = [0] * self.num_layers
        self._ids = [[] for _ in range(self.num_layers)]
        self._weights = [[] for _ in range(self.num_layers)]
        self._h_pos = [[] for _ in range(self.num_layers)]
        self._h_int8 = [[] for _ in range(self.num_layers)]
        self._h_scales = [[] for _ in range(self.num_layers)]
        self.enabled = True

    def reset(self) -> None:
        """Disable recording and drop any buffered arrays."""
        self.enabled = False
        self._layer_pos = [0] * self.num_layers
        self._ids = [[] for _ in range(self.num_layers)]
        self._weights = [[] for _ in range(self.num_layers)]
        self._h_pos = [[] for _ in range(self.num_layers)]
        self._h_int8 = [[] for _ in range(self.num_layers)]
        self._h_scales = [[] for _ in range(self.num_layers)]

    def record(self, layer_idx: int, idx: Any, weights: Any, hidden: Any) -> None:
        """Record one forward step `(B=1, S, ...)` for `layer_idx`."""
        if not self.enabled:
            return
        import mlx.core as mx

        B, S, K = idx.shape
        if B != 1:
            raise ValueError(f"TraceCollector expects batch size B=1, got B={B}")

        idx_2d = idx.reshape(S, K)
        w_2d = weights.reshape(S, K)
        order = mx.argsort(-w_2d, axis=-1)
        sorted_idx = mx.take_along_axis(idx_2d, order, axis=-1).astype(mx.uint8)
        sorted_w = mx.take_along_axis(w_2d, order, axis=-1).astype(mx.float16)

        start_pos = self._layer_pos[layer_idx]
        sel_local = select_hidden_indices(
            start_pos,
            S,
            stride=self.hidden_stride,
            window=self.hidden_window,
        )

        if sel_local:
            x_2d = hidden.reshape(S, self.hidden_dim)
            if len(sel_local) == S:
                x_sel = x_2d
            else:
                x_sel = x_2d[mx.array(sel_local, dtype=mx.uint32)]
            q_mx, s_mx = quantize_hidden_int8_mlx(x_sel)
            mx.eval(sorted_idx, sorted_w, q_mx, s_mx)
            self._h_pos[layer_idx].append(
                np.asarray([start_pos + i for i in sel_local], dtype=np.int32)
            )
            self._h_int8[layer_idx].append(np.asarray(q_mx, dtype=np.int8))
            self._h_scales[layer_idx].append(np.asarray(s_mx, dtype=np.float16))
        else:
            mx.eval(sorted_idx, sorted_w)

        self._ids[layer_idx].append(np.asarray(sorted_idx, dtype=np.uint8))
        self._weights[layer_idx].append(np.asarray(sorted_w, dtype=np.float16))
        self._layer_pos[layer_idx] = start_pos + S

    def finish_sequence(
        self,
        out_dir: Path,
        *,
        seq_id: int,
        token_ids: list[int],
        is_decode_mask: list[int],
        in_think_mask: list[int],
        domain: str,
        split: str,
        mode: str,
        prompt_tokens: int,
        decode_tokens: int,
        elapsed_seconds: float,
        swap_mib: float,
        source: str = "",
    ) -> dict[str, Any]:
        """Flush buffered sequence data to split `routing/` & `hidden/` shards."""
        self.enabled = False
        T = len(token_ids)
        if T == 0:
            self.reset()
            raise ValueError(f"Sequence {seq_id} has 0 recorded tokens.")

        for layer_idx in range(self.num_layers):
            if self._layer_pos[layer_idx] != T:
                raise RuntimeError(
                    f"Sequence {seq_id} token count mismatch at layer {layer_idx}: "
                    f"recorded {self._layer_pos[layer_idx]} vs token_ids {T}"
                )

        # Stack per-layer routing into (T, L, K)
        top_k_ids = np.stack(
            [np.concatenate(self._ids[l], axis=0) for l in range(self.num_layers)],
            axis=1,
        )
        top_k_weights = np.stack(
            [np.concatenate(self._weights[l], axis=0) for l in range(self.num_layers)],
            axis=1,
        )
        tok_arr = np.asarray(token_ids, dtype=np.int32)
        dec_arr = np.asarray(is_decode_mask, dtype=np.uint8)
        think_arr = np.asarray(in_think_mask, dtype=np.uint8)

        routing_rel = f"routing/seq_{seq_id:04d}.npz"
        routing_bytes = _atomic_savez(
            out_dir / routing_rel,
            top_k_ids=top_k_ids,
            top_k_weights=top_k_weights,
            token_ids=tok_arr,
            is_decode=dec_arr,
            in_think=think_arr,
        )

        hidden_rel: str | None = None
        hidden_bytes = 0
        num_hidden = 0
        if self.hidden_stride > 0 and self._h_pos[0]:
            hidden_positions = np.concatenate(self._h_pos[0], axis=0)
            num_hidden = int(hidden_positions.shape[0])
            hidden_int8 = np.stack(
                [np.concatenate(self._h_int8[l], axis=0) for l in range(self.num_layers)],
                axis=1,
            )
            hidden_scales = np.stack(
                [np.concatenate(self._h_scales[l], axis=0) for l in range(self.num_layers)],
                axis=1,
            )
            hidden_rel = f"hidden/seq_{seq_id:04d}.npz"
            hidden_bytes = _atomic_savez(
                out_dir / hidden_rel,
                hidden_positions=hidden_positions,
                hidden_int8=hidden_int8,
                hidden_scales=hidden_scales,
            )

        self.reset()

        tok_s = T / elapsed_seconds if elapsed_seconds > 0 else 0.0
        return {
            "seq_id": seq_id,
            "domain": domain,
            "split": split,
            "mode": mode,
            "source": source,
            "num_tokens": T,
            "prompt_tokens": prompt_tokens,
            "decode_tokens": decode_tokens,
            "num_hidden_samples": num_hidden,
            "routing_file": routing_rel,
            "hidden_file": hidden_rel,
            "routing_bytes": routing_bytes,
            "hidden_bytes": hidden_bytes,
            "elapsed_seconds": round(elapsed_seconds, 3),
            "tok_s": round(tok_s, 2),
            "swap_mib": round(swap_mib, 2),
        }


def attach_trace_hooks(model: Any, collector: TraceCollector) -> list[Any]:
    """Wrap each decoder layer's `SparseMoeBlock` to record routing & hidden states.

    Performs zero duplicate `gate` matmuls and leaves `PagedSwitchGLU` untouched.
    """
    import mlx.core as mx
    import mlx.nn as nn

    class TracingSparseMoeBlock(nn.Module):
        def __init__(self, inner: nn.Module, layer_idx: int, col: TraceCollector) -> None:
            super().__init__()
            self.inner = inner
            self.layer_idx = layer_idx
            self.collector = col

        @property
        def gate(self) -> Any:
            return self.inner.gate

        @property
        def switch_mlp(self) -> Any:
            return self.inner.switch_mlp

        @switch_mlp.setter
        def switch_mlp(self, val: Any) -> None:
            self.inner.switch_mlp = val

        def __call__(self, x: mx.array) -> mx.array:
            mlp = self.inner
            logits = mlp.gate(x.astype(mx.float32))
            idx = mx.argpartition(-logits, mlp.top_k - 1, axis=-1)[..., : mlp.top_k]
            idx = mx.stop_gradient(idx)
            w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
            if self.collector.enabled:
                self.collector.record(self.layer_idx, idx, w, x)
            out = (mlp.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)
            return out + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)

    wrapped: list[Any] = []
    for idx, layer in enumerate(model.layers):
        block = TracingSparseMoeBlock(layer.mlp, idx, collector)
        layer.mlp = block
        wrapped.append(block)
    return wrapped


def export_router_weights(model: Any, out_path: str | Path) -> Path:
    """Save `[num_layers, num_experts, hidden_size]` float16 router weights once."""
    import mlx.core as mx

    path = Path(out_path)
    mats: list[np.ndarray] = []
    for layer in model.layers:
        w = layer.mlp.gate.weight.astype(mx.float16)
        mx.eval(w)
        mats.append(np.asarray(w, dtype=np.float16))
    stacked = np.stack(mats, axis=0)  # (L, E, D)
    _atomic_savez(path, weights=stacked)
    return path


def load_trace_manifest(trace_dir: str | Path) -> list[dict[str, Any]]:
    """Load all completed sequence entries from `manifest.jsonl`."""
    manifest_path = Path(trace_dir) / "manifest.jsonl"
    if not manifest_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def iter_trace_shards(
    trace_dir: str | Path,
    *,
    split: str | None = None,
    domain: str | None = None,
    decode_only: bool = False,
    load_hidden: bool = False,
) -> Iterator[tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray] | None]]:
    """Stream `(manifest_entry, routing_arrays, hidden_arrays_or_None)` shard-by-shard."""
    base = Path(trace_dir)
    for entry in load_trace_manifest(base):
        if split is not None and entry.get("split") != split:
            continue
        if domain is not None and entry.get("domain") != domain:
            continue
        if decode_only and entry.get("decode_tokens", 0) <= 0:
            continue
        with np.load(base / entry["routing_file"]) as r_npz:
            routing = {k: r_npz[k] for k in r_npz.files}
        hidden: dict[str, np.ndarray] | None = None
        if load_hidden and entry.get("hidden_file"):
            with np.load(base / entry["hidden_file"]) as h_npz:
                hidden = {k: h_npz[k] for k in h_npz.files}
        yield entry, routing, hidden
