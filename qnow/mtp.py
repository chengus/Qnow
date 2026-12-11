"""Phase 4 Task 1 — Live MTP Speculative Drafting & Batched Verification (`qnow/mtp.py`).

Loads ONLY the ~54.53 MiB resident MTP backbone from `model-mtp.safetensors`
(paging `mtp.layers.0.mlp.switch_mlp` through Qnow's shared `ExpertSlotBank`),
drafts `k*` candidate tokens autoregressively, and verifies all `k* + 1` tokens
in a single batched target forward pass using `PagedSwitchGLU`'s deduplicated
expert-union `pread()` path.

Handles hybrid DeltaNet (`ArraysCache`) + Full Attention (`CacheList(KVCache)`)
rollback cleanly with zero SSD reads on rejected tokens.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import gc
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from qnow.cache import ExpertSlotBank
from qnow.loader import _FOLD_ONE, _merge_linears, _read_safetensors_header
from qnow.moe_block import PagedSwitchGLU

MIB = 1024**2

_MTP_FOLD_ONE = _FOLD_ONE + (
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)


class Qwen4MTPDrafter(nn.Module):
    """Resident 54.53 MiB Qwen4 MTP drafter with SSD-paged `mtp.0` routed experts."""

    def __init__(self, text_args: Any) -> None:
        super().__init__()
        from mlx_lm.models.qwen4_exp.layers import DecoderLayer, GatedResidual, RMSNorm

        # Build single-layer full-attention args for MTP layer 0 (no PLE)
        mtp_args = copy.deepcopy(text_args)
        mtp_args.num_hidden_layers = 1
        mtp_args.layer_types = ["full_attention"]
        mtp_args.ple_layer_ids = []

        self.hc = int(mtp_args.hc_count)
        self.d = int(mtp_args.hidden_size)
        hc_dim = self.hc * self.d

        self.pre_fc_norm_embedding = RMSNorm(self.d, eps=mtp_args.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(hc_dim, group_size=self.d, eps=mtp_args.rms_norm_eps)
        self.fc_embedding = nn.Linear(self.d, self.d, bias=False)
        self.fc_hidden = nn.Linear(self.d, self.d, bias=False)
        self.layers = [DecoderLayer(mtp_args, layer_idx=0)]
        self.hyper_connection_mixer = GatedResidual(mtp_args, use_combine=False)

        from mlx_lm.layers.attention import create_attention_mask

        self._create_attention_mask = create_attention_mask
        self._compiled_project: Any | None = None

    def compile_ops(self) -> None:
        """Compile the input projection block (`pre_fc_norm_*` + `fc_*` + fuse) once weights are loaded."""
        hc = self.hc
        d = self.d
        norm_emb = self.pre_fc_norm_embedding
        fc_emb = self.fc_embedding
        norm_h = self.pre_fc_norm_hidden
        fc_h = self.fc_hidden

        def _project(emb_raw: mx.array, hidden_4stream: mx.array) -> tuple[mx.array, mx.array]:
            emb = norm_emb(emb_raw)
            emb_proj = fc_emb(emb)
            h_norm = norm_h(hidden_4stream)
            h_streams = h_norm.reshape(*h_norm.shape[:-1], hc, d)
            h_proj = fc_h(h_streams)
            h_in = (h_proj + emb_proj[..., None, :]).reshape(*emb.shape[:-1], hc * d)
            return emb, h_in

        self._compiled_project = mx.compile(_project)

    def make_cache(self) -> Any:
        from mlx_lm.models.cache import CacheList, KVCache

        return CacheList(KVCache(), KVCache())

    def _build_h_in(
        self,
        ids: mx.array,
        hidden_4stream: mx.array,
        embed_tokens: nn.Module,
    ) -> tuple[mx.array, mx.array]:
        emb_raw = embed_tokens(ids)
        if self._compiled_project is not None:
            return self._compiled_project(emb_raw, hidden_4stream)
        emb = self.pre_fc_norm_embedding(emb_raw)
        emb_proj = self.fc_embedding(emb)  # (B, S, D)

        h_norm = self.pre_fc_norm_hidden(hidden_4stream)  # (B, S, 4*D)
        h_streams = h_norm.reshape(*h_norm.shape[:-1], self.hc, self.d)
        h_proj = self.fc_hidden(h_streams)  # (B, S, 4, D)

        h_in = (h_proj + emb_proj[..., None, :]).reshape(*ids.shape, self.hc * self.d)
        return emb, h_in

    def refresh_cache(
        self,
        ids: mx.array,
        hidden_4stream: mx.array,
        cache: Any,
        *,
        embed_tokens: nn.Module,
    ) -> mx.array:
        """Update `mtp_cache` (self_attn + indexer KV) WITHOUT running dead MoE/lm_head.

        Since `layers[0].mlp` (`mtp.0` SSD-paged MoE), `hyper_connection_mixer`, and
        the `515 MiB` `lm_head` never touch `cache`, skipping them during prompt
        priming and per-step MTP KV refresh is 100% bit-exact while eliminating
        dead SSD reads, GPU syncs, and 515 MiB of DRAM traffic every verify step.
        """
        emb, h_in = self._build_h_in(ids, hidden_4stream, embed_tokens)
        mask = self._create_attention_mask(emb, cache=cache[0] if cache is not None else None)
        layer0 = self.layers[0]
        x, _ = layer0.attn_hyper_connection(h_in)
        return layer0.self_attn(x, mask, cache)

    def __call__(
        self,
        ids: mx.array,
        hidden_4stream: mx.array,
        cache: Any,
        *,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
    ) -> tuple[mx.array, mx.array]:
        """Run one MTP step on `ids` `(B, S)` and `hidden_4stream` `(B, S, 4*D)`.

        Returns `(logits, h_out_4stream)` where `h_out_4stream` can feed the
        next autoregressive MTP draft step.
        """
        emb, h_in = self._build_h_in(ids, hidden_4stream, embed_tokens)
        mask = self._create_attention_mask(emb, cache=cache[0] if cache is not None else None)
        h_out = self.layers[0](h_in, mask=mask, conv_mask=None, cache=cache, ids=ids)
        mixed = self.hyper_connection_mixer(h_out)
        logits = lm_head(mixed)
        return logits, h_out


def load_mtp_drafter(
    model_dir: str | Path,
    model: nn.Module,
    config: dict[str, Any],
    slot_bank: ExpertSlotBank,
) -> tuple[Qwen4MTPDrafter, dict[str, Any]]:
    """Lazily load ONLY the ~54.53 MiB MTP backbone and attach `mtp.0` to `slot_bank`."""
    from mlx_lm.utils import infer_quant_config

    t0 = time.perf_counter()
    mtp_path = Path(model_dir) / "model-mtp.safetensors"
    if not mtp_path.exists():
        raise FileNotFoundError(f"MTP checkpoint not found at {mtp_path}")

    _, header = _read_safetensors_header(mtp_path)
    keep_keys = [
        k for k in header if k != "__metadata__" and ".switch_mlp." not in k
    ]

    # Instantiate drafter and immediately replace switch_mlp with SSD-paged PagedSwitchGLU
    drafter = Qwen4MTPDrafter(model.args.text)
    drafter.layers[0].mlp.switch_mlp = PagedSwitchGLU("mtp.0", slot_bank)

    # Selectively load only resident MTP backbone tensors
    shard_dict = mx.load(str(mtp_path))
    raw_weights = {k: shard_dict[k] for k in keep_keys}
    del shard_dict
    mx.eval(*raw_weights.values())

    # Sanitize keys: strip leading "mtp.", fold 1 + w norms, merge block_inject_weight
    weights: dict[str, mx.array] = {}
    for k, v in raw_weights.items():
        if k.startswith("mtp."):
            k = k[len("mtp.") :]
        if k.endswith(_MTP_FOLD_ONE):
            v = 1.0 + v
        weights[k] = v
    raw_weights.clear()

    for k in [k for k in weights if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        down = p + "input_mix_weight_down"
        _merge_linears(weights, [down, p + "block_inject_weight"], target=down)

    # Quantize resident MTP modules to match exact checkpoint quantization
    quant_cfg = config.get("quantization")
    if quant_cfg is not None:
        def class_predicate(p: str, m: nn.Module):
            if not hasattr(m, "to_quantized"):
                return False
            for key in (f"mtp.{p}", p):
                if key in quant_cfg and isinstance(quant_cfg[key], dict):
                    return quant_cfg[key]
            if f"{p}.scales" not in weights:
                return False
            return infer_quant_config(p, m, weights)

        nn.quantize(
            drafter,
            group_size=quant_cfg["group_size"],
            bits=quant_cfg["bits"],
            mode=quant_cfg.get("mode", "affine"),
            class_predicate=class_predicate,
        )

    drafter.load_weights(list(weights.items()), strict=True)
    mx.eval(drafter.parameters())
    drafter.eval()
    drafter.compile_ops()

    loaded_bytes = sum(v.nbytes for v in weights.values())
    num_tensors = len(weights)
    weights.clear()
    gc.collect()

    return drafter, {
        "mtp_load_seconds": round(time.perf_counter() - t0, 2),
        "mtp_loaded_tensors": num_tensors,
        "mtp_loaded_mib": round(loaded_bytes / MIB, 2),
    }


# ---------------------------------------------------------------------------
# Target Forward with 4-Stream Hidden Capture + Hybrid Cache Snapshot/Rollback
# ---------------------------------------------------------------------------


def target_forward_with_hidden(
    model: nn.Module,
    inputs: mx.array,
    cache: list[Any],
) -> tuple[mx.array, mx.array]:
    """Run main Qwen4 model and return `(logits, h_4stream_before_mixer)`."""
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask

    inner = model.model
    h = inner.embed_tokens(inputs)
    attn_cache = cache[inner.first_attention]
    mask = create_attention_mask(h, cache=attn_cache[0] if attn_cache is not None else None)
    conv_mask = create_ssm_mask(h, cache=cache[inner.first_linear])

    h = mx.tile(h, (1, 1, inner.hc))
    for layer, c in zip(inner.layers, cache, strict=True):
        h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=inputs)

    out = inner.hyper_connection_mixer(h)
    if model.args.text.tie_word_embeddings:
        logits = inner.embed_tokens.as_linear(out)
    else:
        logits = model.lm_head(out)
    return logits, h


def _snapshot_hybrid_cache(cache: list[Any]) -> tuple[list[tuple[int, list[Any]]], list[tuple[int, int]]]:
    """Snapshot recurrent `ArraysCache` states (zero-copy) and `KVCache` offsets."""
    from mlx_lm.models.cache import ArraysCache, CacheList

    arr_snaps: list[tuple[int, list[Any]]] = []
    kv_offsets: list[tuple[int, int]] = []
    for idx, c in enumerate(cache):
        if isinstance(c, ArraysCache):
            arr_snaps.append((idx, list(c.cache)))
        elif isinstance(c, CacheList):
            kv_offsets.append((idx, int(c[0].offset)))
    return arr_snaps, kv_offsets


def _restore_hybrid_cache(
    cache: list[Any],
    arr_snaps: list[tuple[int, list[Any]]],
    kv_offsets: list[tuple[int, int]],
) -> None:
    """Restore hybrid cache to exact pre-verify state."""
    for idx, saved_list in arr_snaps:
        cache[idx].cache = list(saved_list)
    for idx, prev_off in kv_offsets:
        cur_off = int(cache[idx][0].offset)
        trim_n = cur_off - prev_off
        if trim_n > 0:
            cache[idx].trim(trim_n)


def _trim_kv_cache_to(kv_cache: Any, target_offset: int) -> None:
    cur = int(kv_cache[0].offset)
    if cur > target_offset:
        kv_cache.trim(cur - target_offset)


class HybridRollbackRecorder:
    """Zero-rerun MTP rollback for hybrid DeltaNet + Full-Attention + PLE caches.

    During a batched verify pass (`S = k + 1`), records only the tiny causal
    recurrence inputs (`conv_input`, `q, k, v, a, b`, `prev_state`, and PLE
    conv/n-gram buffers, ~5 MiB transient). On draft rejection at `n_total_acc < S`:
    - Full-attention `KVCache`s trim in O(1).
    - DeltaNet `conv_state` and PLE `cache[2]` / `cache[3]` slice in O(1).
    - Only the 30 tiny `gated_delta_update` recurrences replay on `[:n_total_acc]`
      — completely eliminating the 40-layer target model rollback re-run while
      preserving 100% bit-exact greedy parity.
    """

    def __init__(self) -> None:
        self.active: bool = False
        self._deltanet: list[tuple[Any, ...]] = []
        self._ple_conv: list[tuple[Any, ...]] = []
        self._ple_ngram: list[tuple[Any, ...]] = []

    def begin(self) -> None:
        self.clear()
        self.active = True

    def end(self) -> None:
        self.active = False

    def clear(self) -> None:
        self.active = False
        self._deltanet.clear()
        self._ple_conv.clear()
        self._ple_ngram.clear()

    def rollback_to(
        self,
        cache: list[Any],
        kv_offsets: list[tuple[int, int]],
        n_total_acc: int,
    ) -> None:
        """Rewind hybrid cache from `S` verify tokens back to `n_total_acc` tokens."""
        from mlx_lm.layers.recurrent import gated_delta_update

        # 1. Trim all full-attention KVCaches (+ indexer KVCaches) in O(1)
        for idx, prev_off in kv_offsets:
            target_off = prev_off + n_total_acc
            cur_off = int(cache[idx][0].offset)
            trim_n = cur_off - target_off
            if trim_n > 0:
                cache[idx].trim(trim_n)

        eval_list: list[mx.array] = []

        # 2. Slice PLE conv_state (`cache[2]`) and n-gram history (`cache[3]`) in O(1)
        for c, full, n_keep in self._ple_conv:
            new_c2 = mx.contiguous(full[:, n_total_acc : n_total_acc + n_keep])
            c[2] = new_c2
            eval_list.append(new_c2)

        for c, history, n_keep, eos in self._ple_ngram:
            new_c3 = mx.contiguous(history[:, n_total_acc : n_total_acc + n_keep]) ^ eos
            c[3] = new_c3
            eval_list.append(new_c3)

        # 3. Slice DeltaNet conv_state (`cache[0]`) + replay tiny SSM recurrence on `[:n_total_acc]`
        for c, conv_input, q, k, v, a, b, prev_state, a_log, dt_bias, n_keep in self._deltanet:
            new_c0 = mx.contiguous(conv_input[:, n_total_acc : n_total_acc + n_keep])
            c[0] = new_c0
            _, new_state = gated_delta_update(
                q[:, :n_total_acc],
                k[:, :n_total_acc],
                v[:, :n_total_acc],
                a=a[:, :n_total_acc],
                b=b[:, :n_total_acc],
                A_log=a_log,
                dt_bias=dt_bias,
                state=prev_state,
                mask=None,
                use_kernel=True,
            )
            c[1] = new_state
            eval_list.append(new_c0)
            eval_list.append(new_state)

        if eval_list:
            mx.eval(*eval_list)


class _LinearAttnRecorderProxy(nn.Module):
    """Class-level `__call__` proxy around `GatedDeltaNet` for zero-rerun MTP rollback."""

    def __init__(
        self,
        inner: nn.Module,
        recorder: HybridRollbackRecorder,
        *,
        gated_delta_update: Any,
        normalize_qk: Any,
        keep_last: Any,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_recorder", recorder)
        object.__setattr__(self, "_gdu", gated_delta_update)
        object.__setattr__(self, "_norm_qk", normalize_qk)
        object.__setattr__(self, "_keep_last", keep_last)

    def __getattr__(self, name: str) -> Any:
        if name in ("_inner", "_recorder", "_gdu", "_norm_qk", "_keep_last"):
            raise AttributeError(name)
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_inner"), name)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        rec = object.__getattribute__(self, "_recorder")
        mod = object.__getattribute__(self, "_inner")
        if not rec.active or cache is None or mask is not None:
            return mod(x, mask=mask, cache=cache)

        B, S, _ = x.shape
        mixed_qkv = mod.in_proj_qkv(x)
        z = mod.in_proj_z(x).reshape(B, S, mod.n_v, mod.dv)
        b = mod.in_proj_b(x)
        a = mod.in_proj_a(x)

        conv_state = (
            cache[0]
            if cache[0] is not None
            else mx.zeros((B, mod.conv_kernel_size - 1, mod.conv_dim), dtype=x.dtype)
        )
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        n_keep = mod.conv_kernel_size - 1
        cache[0] = object.__getattribute__(self, "_keep_last")(
            conv_input, n=n_keep, lengths=cache.lengths
        )
        conv_out = nn.silu(mod.conv1d(conv_input))

        q, k, v = mx.split(conv_out, [mod.key_dim, 2 * mod.key_dim], axis=-1)
        q = q.reshape(B, S, mod.n_k, mod.dk)
        k = k.reshape(B, S, mod.n_k, mod.dk)
        v = v.reshape(B, S, mod.n_v, mod.dv)
        q, k = object.__getattribute__(self, "_norm_qk")(
            q, k, inv_scale=mod.dk**-0.5, eps=1e-6
        )

        prev_state = cache[1]
        rec._deltanet.append(
            (cache, conv_input, q, k, v, a, b, prev_state, mod.A_log, mod.dt_bias, n_keep)
        )
        out, state = object.__getattribute__(self, "_gdu")(
            q,
            k,
            v,
            a=a,
            b=b,
            A_log=mod.A_log,
            dt_bias=mod.dt_bias,
            state=prev_state,
            mask=None,
            use_kernel=not mod.training,
        )
        cache[1] = state
        cache.advance(S)
        return mod.out_proj(mod.norm(out, gate=z).reshape(B, S, -1))


class _PLEEmbRecorderProxy(nn.Module):
    """Class-level `__call__` proxy around `ple_embedding` for zero-rerun MTP rollback."""

    def __init__(self, inner: nn.Module, recorder: HybridRollbackRecorder) -> None:
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_recorder", recorder)

    def __getattr__(self, name: str) -> Any:
        if name in ("_inner", "_recorder"):
            raise AttributeError(name)
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_inner"), name)

    def __call__(self, ids: mx.array, cache: Any | None = None) -> mx.array:
        rec = self._recorder
        if rec.active and cache is not None:
            mod = self._inner
            n, eos = mod.ngram_size, mod.eos_token_id
            if cache[3] is not None:
                prev = cache[3] ^ eos
            else:
                prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
            history = mx.concatenate([prev, ids], axis=1)
            rec._ple_ngram.append((cache, history, n - 1, eos))
        return self._inner(ids, cache)


def get_or_install_rollback_recorder(model: nn.Module) -> HybridRollbackRecorder:
    """Install lightweight reversible hooks on DeltaNet + PLE layers (idempotent)."""
    existing = getattr(model, "_qnow_rollback_recorder", None)
    if existing is not None:
        return existing

    from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
    from mlx_lm.models.qwen4_exp.layers import _keep_last

    recorder = HybridRollbackRecorder()

    for layer in model.model.layers:
        lin = getattr(layer, "linear_attn", None)
        if lin is not None and not isinstance(lin, _LinearAttnRecorderProxy):
            layer.linear_attn = _LinearAttnRecorderProxy(
                lin,
                recorder,
                gated_delta_update=gated_delta_update,
                normalize_qk=normalize_qk,
                keep_last=_keep_last,
            )

        ple = getattr(layer, "ple", None)
        if ple is not None:
            orig_short_conv = ple._short_conv

            def _make_ple_conv_wrapper(mod: Any, orig_fn: Any):
                def _wrapped_short_conv(x: mx.array, cache: Any | None) -> mx.array:
                    if not recorder.active or cache is None:
                        return orig_fn(x, cache)
                    n = mod.short_conv_state_len
                    state = (
                        cache[2]
                        if cache[2] is not None
                        else mx.zeros((x.shape[0], n, x.shape[-1]), dtype=x.dtype)
                    )
                    full = mx.concatenate([state, x], axis=1)
                    cache[2] = _keep_last(full, n=n, lengths=cache.lengths)
                    recorder._ple_conv.append((cache, full, n))
                    return nn.silu(mod.conv1d(full))

                return _wrapped_short_conv

            ple._short_conv = _make_ple_conv_wrapper(ple, orig_short_conv)

            ple_emb = getattr(ple, "ple_embedding", None)
            if ple_emb is not None and not isinstance(ple_emb, _PLEEmbRecorderProxy):
                ple.ple_embedding = _PLEEmbRecorderProxy(ple_emb, recorder)

    model._qnow_rollback_recorder = recorder
    return recorder


@dataclass
class MTPStats:
    verify_steps: int = 0
    draft_tokens: int = 0
    accepted_draft_tokens: int = 0
    total_accepted_tokens: int = 0
    rollbacks: int = 0
    draft_seconds: float = 0.0
    verify_seconds: float = 0.0
    rollback_seconds: float = 0.0

    def summary(self) -> dict[str, Any]:
        acc_rate = (
            100.0 * self.accepted_draft_tokens / self.draft_tokens
            if self.draft_tokens > 0
            else 0.0
        )
        avg_acc = (
            self.total_accepted_tokens / self.verify_steps
            if self.verify_steps > 0
            else 0.0
        )
        return {
            "verify_steps": self.verify_steps,
            "draft_tokens": self.draft_tokens,
            "accepted_draft_tokens": self.accepted_draft_tokens,
            "total_accepted_tokens": self.total_accepted_tokens,
            "draft_acceptance_rate_pct": round(acc_rate, 2),
            "avg_accepted_per_step": round(avg_acc, 2),
            "rollbacks": self.rollbacks,
            "draft_seconds": round(self.draft_seconds, 3),
            "verify_seconds": round(self.verify_seconds, 3),
            "rollback_seconds": round(self.rollback_seconds, 3),
        }


def mtp_generate(
    model: nn.Module,
    drafter: Qwen4MTPDrafter,
    prompt_ids: list[int],
    *,
    max_tokens: int = 128,
    draft_k: int = 3,
    eos_ids: set[int] | None = None,
    slot_bank: ExpertSlotBank | None = None,
) -> tuple[list[int], MTPStats, float, float]:
    """Run greedy live MTP speculative decoding with batched target verification.

    Returns:
        `(generated_ids, mtp_stats, prefill_seconds, decode_seconds)`
    """
    eos = eos_ids or set()
    embed_tokens = model.model.embed_tokens
    lm_head = (
        (lambda x: embed_tokens.as_linear(x))
        if model.args.text.tie_word_embeddings
        else model.lm_head
    )

    target_cache = model.make_cache()
    mtp_cache = drafter.make_cache()
    rollback_rec = get_or_install_rollback_recorder(model)

    # --- Prefill target model ---
    if slot_bank is not None:
        slot_bank.stats.reset()
    t_pre0 = time.perf_counter()
    inp = mx.array([prompt_ids], dtype=mx.int32)
    logits, h_4stream = target_forward_with_hidden(model, inp, target_cache)
    first_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    anchor_h = h_4stream[:, -1:, :]
    mx.eval(anchor_h)

    # Prime MTP KV cache on prompt positions [0 .. P-2] paired with shifted tokens [1 .. P-1]
    if len(prompt_ids) > 1:
        shifted_ids = mx.array([prompt_ids[1:]], dtype=mx.int32)
        drafter.refresh_cache(
            shifted_ids,
            h_4stream[:, :-1, :],
            mtp_cache,
            embed_tokens=embed_tokens,
        )
        mx.eval(*mtp_cache.state)
    t_prefill = time.perf_counter() - t_pre0

    # --- Decode loop with MTP drafting + batched verification ---
    if slot_bank is not None:
        slot_bank.stats.reset()

    generated: list[int] = [first_tok]
    stats = MTPStats()
    t_dec0 = time.perf_counter()
    anchor_tok = first_tok

    while len(generated) < max_tokens and anchor_tok not in eos:
        remaining = max_tokens - len(generated)
        k = min(draft_k, max(1, remaining - 1))

        # 1. Draft k candidate tokens with resident 1-layer MTP drafter
        t_d0 = time.perf_counter()
        mtp_pre_off = int(mtp_cache[0].offset)
        draft_ids: list[int] = []
        cur_tok = anchor_tok
        cur_h = anchor_h
        for _ in range(k):
            d_inp = mx.array([[cur_tok]], dtype=mx.int32)
            d_logits, cur_h = drafter(
                d_inp,
                cur_h,
                mtp_cache,
                embed_tokens=embed_tokens,
                lm_head=lm_head,
            )
            nxt = int(mx.argmax(d_logits[:, -1, :], axis=-1).item())
            draft_ids.append(nxt)
            cur_tok = nxt
        stats.draft_seconds += time.perf_counter() - t_d0
        stats.draft_tokens += k

        # 2. Single batched target verification on [anchor_tok, d_1, ..., d_k]
        t_v0 = time.perf_counter()
        _, kv_snap = _snapshot_hybrid_cache(target_cache)
        verify_seq = [anchor_tok] + draft_ids
        v_inp = mx.array([verify_seq], dtype=mx.int32)
        rollback_rec.begin()
        v_logits, v_h = target_forward_with_hidden(model, v_inp, target_cache)
        rollback_rec.end()
        pred_arr = mx.argmax(v_logits[0], axis=-1)
        mx.eval(pred_arr, v_h)
        target_preds = [int(t) for t in pred_arr.tolist()]
        stats.verify_seconds += time.perf_counter() - t_v0
        stats.verify_steps += 1

        # 3. Greedy verification: accept matching prefix + 1 bonus/correction token
        n_draft_acc = 0
        for j in range(k):
            if target_preds[j] == draft_ids[j]:
                n_draft_acc += 1
            else:
                break

        accepted_new = draft_ids[:n_draft_acc] + [target_preds[n_draft_acc]]
        n_total_acc = n_draft_acc + 1  # number of tokens consumed from verify_seq
        stats.accepted_draft_tokens += n_draft_acc
        stats.total_accepted_tokens += n_total_acc

        # 4. Zero-rerun hybrid cache rollback if any draft token was rejected
        if n_draft_acc < k:
            t_r0 = time.perf_counter()
            stats.rollbacks += 1
            rollback_rec.rollback_to(target_cache, kv_snap, n_total_acc)
            rollback_rec.clear()
            anchor_h = v_h[:, n_draft_acc : n_draft_acc + 1, :]
            # Refresh MTP KV cache with exact target hidden states for accepted drafts
            _trim_kv_cache_to(mtp_cache, mtp_pre_off)
            if n_draft_acc > 0:
                mtp_sync_ids = mx.array([verify_seq[1 : n_draft_acc + 1]], dtype=mx.int32)
                drafter.refresh_cache(
                    mtp_sync_ids,
                    v_h[:, :n_draft_acc, :],
                    mtp_cache,
                    embed_tokens=embed_tokens,
                )
                mx.async_eval(*mtp_cache.state)
            stats.rollback_seconds += time.perf_counter() - t_r0
        else:
            # All k drafts accepted: refresh MTP KV with exact target hidden states
            rollback_rec.clear()
            anchor_h = v_h[:, -1:, :]
            _trim_kv_cache_to(mtp_cache, mtp_pre_off)
            mtp_sync_ids = mx.array([verify_seq[1 : k + 1]], dtype=mx.int32)
            drafter.refresh_cache(
                mtp_sync_ids,
                v_h[:, :k, :],
                mtp_cache,
                embed_tokens=embed_tokens,
            )
            mx.async_eval(*mtp_cache.state)

        for tok in accepted_new:
            generated.append(tok)
            if tok in eos or len(generated) >= max_tokens:
                break
        anchor_tok = generated[-1]

    t_decode = time.perf_counter() - t_dec0
    return generated[:max_tokens], stats, t_prefill, t_decode
