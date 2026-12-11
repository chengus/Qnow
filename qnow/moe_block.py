"""Batch-ready drop-in PagedSwitchGLU for Qwen4-35B-A3B on mlx-lm (Phase 1 #3 / Phase 4 opt).

Replaces `layer.mlp.switch_mlp` on every decoder layer so routed MoE experts are
served from Qnow's fixed-size contiguous `LayerSlotBank` and executed via **3 fused
`mx.gather_qmm` Metal kernels per layer** (instead of per-expert Python loops).

Design highlights:
- Accepts `T >= 1` tokens natively (single-token decode, MTP verification, and
  long prompt prefill) with zero dynamic weight-bank growth.
- Deduplicates the union of expert IDs per layer into batched `pread()` calls +
  single-transfer stacked MLX scatter updates.
- Updates Goal #2 `EMA(h_L)` lazily with ZERO `mx.eval()` syncs on cache-hit layers.
- Runs Qwen4's exact mixed precision: 4-bit gate/up + 5-bit down (`group_size=64`,
  `mode="affine"`).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.common import swiglu

from qnow.cache import ExpertSlotBank, LayerSlotBank


class PagedSwitchGLU(nn.Module):
    """Drop-in replacement for `SwitchGLU` backed by stacked `ExpertSlotBank` + `mx.gather_qmm`."""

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

    def _gather_glu(
        self,
        x_in: mx.array,
        bank: LayerSlotBank,
        slot_indices: mx.array,
    ) -> mx.array:
        """Execute all routed experts in 3 fused `mx.gather_qmm` Metal kernels."""
        g = mx.gather_qmm(
            x_in,
            bank.gate_w,
            bank.gate_s,
            bank.gate_b,
            rhs_indices=slot_indices,
            transpose=True,
            group_size=self.gate_group,
            bits=self.gate_bits,
            mode=self.gate_mode,
        )
        u = mx.gather_qmm(
            x_in,
            bank.up_w,
            bank.up_s,
            bank.up_b,
            rhs_indices=slot_indices,
            transpose=True,
            group_size=self.up_group,
            bits=self.up_bits,
            mode=self.up_mode,
        )
        h = swiglu(g, u)
        return mx.gather_qmm(
            h,
            bank.down_w,
            bank.down_s,
            bank.down_b,
            rhs_indices=slot_indices,
            transpose=True,
            group_size=self.down_group,
            bits=self.down_bits,
            mode=self.down_mode,
        )

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        """Compute routed expert outputs for `x` `(B, S, D)` and `indices` `(B, S, K)`.

        Returns tensor of shape `(B, S, K, D)` matching `mlx_lm.layers.moe.SwitchGLU`.
        """
        if self.trace_callback is not None:
            self.trace_callback(self.layer_key, indices, x)

        B, S, D = x.shape
        K = indices.shape[-1]
        N = B * S

        # Lazy EMA update (ZERO mx.eval sync); eviction head only evaluates if eviction occurs
        on_evict = None
        if self.eviction_runtime is not None and self._layer_idx is not None:
            self.eviction_runtime.update_ema(self._layer_idx, x)
            l_idx = self._layer_idx
            ev_rt = self.eviction_runtime
            on_evict = lambda: ev_rt.predict_scores(l_idx)

        routes = self.slot_bank.graph_routes
        if routes is not None and self.layer_key in routes.states:
            bank = self.slot_bank.get_bank(self.layer_key)
            slots = routes.resolve(self.layer_key, indices)
            # Keep the gather lazy. MLX orders it after the CPU slot write.
            return self._gather_glu(mx.expand_dims(x, (-2, -3)), bank, slots).squeeze(-2)

        # Co-evaluate L+d predictions with the router before resolving current misses.
        prefetcher = self.prefetcher
        pred_graph = None
        if (
            prefetcher is not None
            and self._layer_idx is not None
            and N <= prefetcher.max_batch_tokens
        ):
            pred_graph = prefetcher.build_prediction_for_layer(self._layer_idx, x, batch_tokens=N)
        else:
            prefetcher = None

        if prefetcher is not None and pred_graph is not None:
            tgt_key, top_idx, top_probs, thresh = pred_graph
            if top_probs is not None:
                mx.eval(indices, top_idx, top_probs)
                flat_p_idx = top_idx.reshape(-1).tolist()
                flat_p_val = top_probs.reshape(-1).tolist()
                pred_eids = list(
                    dict.fromkeys(
                        int(e) for e, p in zip(flat_p_idx, flat_p_val) if float(p) >= thresh
                    )
                )
            else:
                mx.eval(indices, top_idx)
                pred_eids = list(dict.fromkeys(int(e) for e in top_idx.reshape(-1).tolist()))
            prefetcher.submit_predicted(tgt_key, pred_eids)

        idx_flat = [int(e) for e in indices.reshape(-1).tolist()]
        unique_eids = list(dict.fromkeys(idx_flat))
        cap = self.slot_bank.capacities[self.layer_key]
        chunks = self.slot_bank.fetch_slot_chunks(
            self.layer_key, unique_eids, on_eviction_needed=on_evict, prefetcher=prefetcher
        )
        on_layer_complete = self.slot_bank.on_layer_complete

        # Fast path (100% of decode T=1 and MTP verification T=2..5):
        # All unique experts live in pre-allocated LayerSlotBank -> 3 fused mx.gather_qmm calls!
        if len(unique_eids) <= cap:
            bank, eid_to_slot = next(chunks)
            slot_indices = mx.array(
                [eid_to_slot[e] for e in idx_flat], dtype=mx.uint32
            ).reshape(B, S, K)
            x_in = mx.expand_dims(x, (-2, -3))  # (B, S, 1, 1, D)
            out = self._gather_glu(x_in, bank, slot_indices).squeeze(-2)
            mx.async_eval(out)
            if on_layer_complete is not None:
                on_layer_complete(self.layer_key, idx_flat, K)
            return out

        # Long prompt prefill chunked path (len(unique_eids) > cap):
        x_flat = x.reshape(N, D)
        expert_positions: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for flat_i, eid in enumerate(idx_flat):
            tok_i, k_j = divmod(flat_i, K)
            expert_positions[eid].append((tok_i, k_j))

        y_parts: list[mx.array] = []
        flat_positions: list[int] = []

        for bank, chunk_map in chunks:
            tok_ids: list[int] = []
            slot_ids: list[int] = []
            for eid, slot_idx in chunk_map.items():
                for tok_i, k_j in expert_positions[eid]:
                    tok_ids.append(tok_i)
                    slot_ids.append(slot_idx)
                    flat_positions.append(tok_i * K + k_j)
            if not tok_ids:
                continue
            x_c = x_flat[mx.array(tok_ids, dtype=mx.uint32)][:, None, None, :]  # (M, 1, 1, D)
            s_c = mx.array(slot_ids, dtype=mx.uint32)[:, None]  # (M, 1)
            y_c = self._gather_glu(x_c, bank, s_c).reshape(-1, D)
            mx.eval(y_c)
            y_parts.append(y_c)

        all_y = mx.concatenate(y_parts, axis=0)  # (N * K, D)
        inv_order = [0] * (N * K)
        for out_i, flat_p in enumerate(flat_positions):
            inv_order[flat_p] = out_i
        out = all_y[mx.array(inv_order, dtype=mx.uint32)].reshape(B, S, K, D)
        if on_layer_complete is not None:
            on_layer_complete(self.layer_key, idx_flat, K)
        return out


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
