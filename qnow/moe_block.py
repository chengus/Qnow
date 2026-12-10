"""Batch-ready drop-in PagedSwitchGLU for Qwen4-35B-A3B on mlx-lm (Phase 1 #3).

Replaces `layer.mlp.switch_mlp` on every decoder layer so routed MoE experts are
served from Qnow's fixed-size `ExpertSlotBank` and fetched read-only via `pread()`
on cache misses.

Design highlights:
- Accepts `T >= 1` tokens natively (single-token decode, MTP verification, and
  long prompt prefill) with zero dynamic weight-bank growth.
- Deduplicates the union of expert IDs per layer into batched `pread()` calls.
- Runs `mx.quantized_matmul` directly on each slot's tensors (no weight stacking
  copies) using Qwen4's exact mixed precision: 4-bit gate/up + 5-bit down
  (`group_size=64`, `mode="affine"`).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.common import swiglu

from qnow.cache import ExpertSlotBank, ExpertWeights


class PagedSwitchGLU(nn.Module):
    """Drop-in replacement for `SwitchGLU` backed by `ExpertSlotBank`."""

    def __init__(
        self,
        layer_key: str,
        slot_bank: ExpertSlotBank,
        *,
        trace_callback: Callable[[str, mx.array, mx.array], None] | None = None,
        eviction_runtime: Any | None = None,
        prefetcher: Any | None = None,
    ) -> None:
        super().__init__()
        self.layer_key = layer_key
        self.slot_bank = slot_bank
        self.trace_callback = trace_callback
        self.eviction_runtime = eviction_runtime
        self.prefetcher = prefetcher
        self._layer_idx: int | None = int(layer_key) if layer_key.isdigit() else None

        q = slot_bank.store.quantization
        self.gate_bits = int(q["gate_proj"]["bits"])
        self.gate_group = int(q["gate_proj"]["group_size"])
        self.gate_mode = str(q["gate_proj"]["mode"])

        self.up_bits = int(q["up_proj"]["bits"])
        self.up_group = int(q["up_proj"]["group_size"])
        self.up_mode = str(q["up_proj"]["mode"])

        self.down_bits = int(q["down_proj"]["bits"])
        self.down_group = int(q["down_proj"]["group_size"])
        self.down_mode = str(q["down_proj"]["mode"])

    def _run_expert(self, x: mx.array, ew: ExpertWeights) -> mx.array:
        g = mx.quantized_matmul(
            x,
            ew.gate_w,
            ew.gate_s,
            ew.gate_b,
            transpose=True,
            group_size=self.gate_group,
            bits=self.gate_bits,
            mode=self.gate_mode,
        )
        u = mx.quantized_matmul(
            x,
            ew.up_w,
            ew.up_s,
            ew.up_b,
            transpose=True,
            group_size=self.up_group,
            bits=self.up_bits,
            mode=self.up_mode,
        )
        h = swiglu(g, u)
        return mx.quantized_matmul(
            h,
            ew.down_w,
            ew.down_s,
            ew.down_b,
            transpose=True,
            group_size=self.down_group,
            bits=self.down_bits,
            mode=self.down_mode,
        )

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        """Compute routed expert outputs for `x` of shape `(B, S, D)` and `indices` `(B, S, K)`.

        Returns tensor of shape `(B, S, K, D)` matching `mlx_lm.layers.moe.SwitchGLU`.
        """
        if self.trace_callback is not None:
            self.trace_callback(self.layer_key, indices, x)

        B, S, D = x.shape
        K = indices.shape[-1]
        N = B * S

        # Phase 4: update EMA(h_L) context scores for LearnedEvictionPolicy
        if self.eviction_runtime is not None and self._layer_idx is not None:
            p_ctx = self.eviction_runtime.update_and_predict(self._layer_idx, x)
            self.slot_bank.set_context_scores(self.layer_key, p_ctx)

        # Phase 4: consume any prefetched experts staged for this layer, and
        # schedule vertical prefetch for layer L + d (skip during long prompt prefill)
        if self.prefetcher is not None and self._layer_idx is not None and N <= self.prefetcher.max_batch_tokens:
            self.prefetcher.consume_for_layer(self.layer_key)
            self.prefetcher.trigger_from_layer(self._layer_idx, x)

        # Fast path: single-token decode (T = 1)
        if N == 1:
            x_1 = x.reshape(1, D)
            eids = [int(e) for e in indices.reshape(-1).tolist()]
            unique_eids = list(dict.fromkeys(eids))
            if self.prefetcher is not None and self._layer_idx is not None:
                self.prefetcher.record_actual_usage(self.layer_key, unique_eids)
            # For T=1, len(unique_eids) <= K (8) <= capacity, so fetch_chunks yields 1 dict
            weights_map: dict[int, ExpertWeights] = {}
            for chunk in self.slot_bank.fetch_chunks(self.layer_key, unique_eids):
                weights_map.update(chunk)
            outs = [self._run_expert(x_1, weights_map[eid]) for eid in eids]
            return mx.concatenate(outs, axis=0).reshape(B, S, K, D)

        # Batch path: T > 1 (prompt prefill or MTP verification)
        x_flat = x.reshape(N, D)
        idx_rows = indices.reshape(N, K).tolist()

        # Group (token_idx, k_idx) pairs by expert_id
        expert_positions: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for tok_i, row in enumerate(idx_rows):
            for k_j, eid in enumerate(row):
                expert_positions[int(eid)].append((tok_i, k_j))

        unique_eids = list(expert_positions.keys())
        if self.prefetcher is not None and self._layer_idx is not None and N <= self.prefetcher.max_batch_tokens:
            self.prefetcher.record_actual_usage(self.layer_key, unique_eids)
        cap = self.slot_bank.capacities[self.layer_key]
        chunked = len(unique_eids) > cap

        y_parts: list[mx.array] = []
        flat_positions: list[int] = []

        for chunk_weights in self.slot_bank.fetch_chunks(self.layer_key, unique_eids):
            chunk_ys: list[mx.array] = []
            for eid, ew in chunk_weights.items():
                positions = expert_positions[eid]
                tok_idx = mx.array([t for t, _ in positions], dtype=mx.uint32)
                x_e = x_flat[tok_idx]
                y_e = self._run_expert(x_e, ew)
                chunk_ys.append(y_e)
                flat_positions.extend(t * K + k for t, k in positions)
            if chunked and chunk_ys:
                # Materialize chunk outputs before next chunk evicts these slots
                mx.eval(*chunk_ys)
            y_parts.extend(chunk_ys)

        all_y = mx.concatenate(y_parts, axis=0)  # (N * K, D)
        inv_order = [0] * (N * K)
        for out_i, flat_p in enumerate(flat_positions):
            inv_order[flat_p] = out_i
        reordered = all_y[mx.array(inv_order, dtype=mx.uint32)]
        return reordered.reshape(B, S, K, D)


def attach_slot_bank(
    model: nn.Module,
    slot_bank: ExpertSlotBank,
    *,
    trace_callback: Callable[[str, mx.array, mx.array], None] | None = None,
    eviction_runtime: Any | None = None,
    prefetcher: Any | None = None,
) -> list[PagedSwitchGLU]:
    """Attach `PagedSwitchGLU` backed by `slot_bank` to every decoder layer of `model`."""
    blocks: list[PagedSwitchGLU] = []
    for idx, layer in enumerate(model.layers):
        block = PagedSwitchGLU(
            str(idx),
            slot_bank,
            trace_callback=trace_callback,
            eviction_runtime=eviction_runtime,
            prefetcher=prefetcher,
        )
        layer.mlp.switch_mlp = block
        blocks.append(block)
    return blocks
