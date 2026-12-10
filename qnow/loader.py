"""Lazy backbone loader for Qwen4-35B-A3B-MLX-4bit (Phase 1 #2).

Loads ONLY the ~2.82 GiB resident text backbone into MLX unified memory:
- Skips `vision_tower` / `model-vision.safetensors` (851.77 MiB)
- Skips routed MoE `switch_mlp` weights (18.125 GiB main + 464 MiB MTP),
  replacing each layer's `switch_mlp` with a zero-parameter placeholder until
  Phase 1 #3 attaches the SSD-paged Expert Slot Bank.
- Skips PLE n-gram embedding shards (10.73 GiB), replacing `layers.1.ple.ple_embedding`
  with `SSDNgramEmbedding`, which serves exact 4-bit dequantized rows directly from
  the original `.safetensors` shards via read-only `os.pread()` (0 B table RAM,
  0 B extra SSD writes).
- Preserves all `mlx_lm.models.qwen4_exp.checkpoint.sanitize` transforms
  (including `1 + w` norm folding and `block_inject_weight` merging) and validates
  every loaded backbone tensor with `strict=True`.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import struct
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from qnow.mlx_qwen4_moe import patch_qwen4_moe


MIB = 1024**2
GIB = 1024**3

# Exact norm suffixes that require `1 + w` folding (from mlx_lm.models.qwen4_exp.checkpoint)
_FOLD_ONE = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)

_NGRAM_CONSTANTS = (
    "ple_embedding.layer_multipliers",
    "ple_embedding.ngram_heads_vocab_sizes",
    "ple_embedding.ngram_heads_offsets",
)


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    """Return (data_base_offset, header_dict) reading only the JSON header."""
    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header JSON in {path}")
    return 8 + header_len, json.loads(header_bytes.decode("utf-8"))


class UnloadedSwitchMLP(nn.Module):
    """Zero-parameter placeholder for SSD-paged MoE routed experts."""

    def __init__(self, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        raise RuntimeError(
            f"Layer {self.layer_idx} routed experts are SSD-paged and not attached yet. "
            "Attach Qnow's slot-bank SparseMoeBlock before running a forward pass."
        )


class SSDNgramEmbedding(nn.Module):
    """Read-only SSD-paged drop-in replacement for Qwen4's 10.73 GiB NGramEmbedding.

    Reads only the active n-gram rows per token via `os.pread()` directly from the
    original `.safetensors` shards and dequantizes 4-bit affine rows on the fly.
    """

    def __init__(
        self,
        source_embedding: nn.Module,
        shard_table: dict[int, dict[str, tuple[Path, int, int, list[int]]]],
        *,
        bits: int = 4,
        group_size: int = 64,
        mode: str = "affine",
    ):
        super().__init__()
        self.ngram_size = source_embedding.ngram_size
        self.heads_per_ngram = source_embedding.heads_per_ngram
        self.ngram_heads = source_embedding.ngram_heads
        self.eos_token_id = source_embedding.eos_token_id
        self.head_vocab_sizes = list(source_embedding.head_vocab_sizes)
        self._mults = source_embedding._mults
        self._sizes = source_embedding._sizes
        self._offsets = source_embedding._offsets
        self._offsets_py = [int(x) for x in self._offsets.tolist()]

        self.bits = bits
        self.group_size = group_size
        self.mode = mode

        if not shard_table:
            raise ValueError("SSDNgramEmbedding requires a non-empty shard_table")
        first = shard_table[0]
        self.shard_rows = first["weight"][3][0]
        self.weight_cols = first["weight"][3][1]
        self.scale_cols = first["scales"][3][1]
        self.weight_row_bytes = first["weight"][2] // self.shard_rows
        self.scale_row_bytes = first["scales"][2] // self.shard_rows
        self.bias_row_bytes = first["biases"][2] // self.shard_rows
        self.head_dim = (self.weight_cols * 32) // self.bits

        # Keep read-only file descriptors open per unique shard file
        self._fds: dict[Path, int] = {}
        self._shard_meta: list[tuple[int, int, int, int, int, int]] = []
        num_shards = len(shard_table)
        for s_idx in range(num_shards):
            entry = shard_table[s_idx]
            w_path, w_off, _, _ = entry["weight"]
            s_path, s_off, _, _ = entry["scales"]
            b_path, b_off, _, _ = entry["biases"]
            for p in (w_path, s_path, b_path):
                if p not in self._fds:
                    self._fds[p] = os.open(p, os.O_RDONLY)
            self._shard_meta.append(
                (self._fds[w_path], w_off, self._fds[s_path], s_off, self._fds[b_path], b_off)
            )

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __del__(self) -> None:
        self.close()

    def _ngram_tokens(self, history: mx.array) -> list[mx.array]:
        n, eos = self.ngram_size, self.eos_token_id
        new = history.shape[1] - (n - 1)
        tokens = [history[:, n - 1 :], history[:, n - 2 : n - 2 + new]]
        for s in range(2, n):
            older = history[:, n - 1 - s : n - 1 - s + new]
            tokens.append(mx.where(tokens[-1] == eos, eos, older))
        return tokens

    def _keep_last(self, x: mx.array, *, n: int, lengths: mx.array | None) -> mx.array:
        if lengths is None:
            return mx.contiguous(x[:, -n:])
        positions = mx.clip(lengths, 0, x.shape[1] - n)[:, None] + mx.arange(n)
        if x.ndim == 3:
            positions = positions[..., None]
        return mx.take_along_axis(x, positions, axis=1)

    def __call__(self, ids: mx.array, cache: Any | None = None) -> mx.array:
        n, eos = self.ngram_size, self.eos_token_id
        if cache is not None and cache[3] is not None:
            prev = cache[3] ^ eos
        else:
            prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[3] = self._keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos

        tokens = self._ngram_tokens(history.astype(mx.int64))
        mixed = tokens[0] * self._mults[0]
        rows_list = []
        for s in range(1, n):
            mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
            lo = (s - 1) * self.heads_per_ngram
            rows_list.append(mixed[..., None] % self._sizes[lo : lo + self.heads_per_ngram])
        rows = mx.concatenate(rows_list, axis=-1)  # (B, S, 16)
        B, S, H = rows.shape
        rows_py = rows.tolist()

        # Deduplicate global row IDs across the batch/sequence for minimal pread()s
        unique_global: dict[int, int] = {}
        flat_indices: list[int] = []
        for b in range(B):
            for t in range(S):
                row_heads = rows_py[b][t]
                for h in range(H):
                    g_row = self._offsets_py[h] + row_heads[h]
                    idx = unique_global.get(g_row)
                    if idx is None:
                        idx = len(unique_global)
                        unique_global[g_row] = idx
                    flat_indices.append(idx)

        n_uniq = len(unique_global)
        w_buf = bytearray(n_uniq * self.weight_row_bytes)
        s_buf = bytearray(n_uniq * self.scale_row_bytes)
        b_buf = bytearray(n_uniq * self.bias_row_bytes)

        for g_row, u_idx in unique_global.items():
            shard_idx, local_row = divmod(g_row, self.shard_rows)
            w_fd, w_off, s_fd, s_off, b_fd, b_off = self._shard_meta[shard_idx]

            wb = os.pread(w_fd, self.weight_row_bytes, w_off + local_row * self.weight_row_bytes)
            sb = os.pread(s_fd, self.scale_row_bytes, s_off + local_row * self.scale_row_bytes)
            bb = os.pread(b_fd, self.bias_row_bytes, b_off + local_row * self.bias_row_bytes)

            w_dst = u_idx * self.weight_row_bytes
            s_dst = u_idx * self.scale_row_bytes
            b_dst = u_idx * self.bias_row_bytes
            w_buf[w_dst : w_dst + self.weight_row_bytes] = wb
            s_buf[s_dst : s_dst + self.scale_row_bytes] = sb
            b_buf[b_dst : b_dst + self.bias_row_bytes] = bb

        w_arr = mx.array(memoryview(w_buf), dtype=mx.uint8).view(mx.uint32).reshape(n_uniq, self.weight_cols)
        s_arr = mx.array(memoryview(s_buf), dtype=mx.uint8).view(mx.bfloat16).reshape(n_uniq, self.scale_cols)
        b_arr = mx.array(memoryview(b_buf), dtype=mx.uint8).view(mx.bfloat16).reshape(n_uniq, self.scale_cols)

        uniq_emb = mx.dequantize(
            w_arr,
            s_arr,
            b_arr,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )  # (n_uniq, head_dim)
        gather_idx = mx.array(flat_indices, dtype=mx.uint32)
        return uniq_emb[gather_idx].reshape(B, S, H * self.head_dim)


def _should_skip_weight(name: str, *, include_mtp: bool) -> bool:
    """Return True for tensors that must NOT be loaded into resident RAM."""
    if name.startswith(("vision_tower.", "model.visual.", "visual.")):
        return True
    if not include_mtp and name.startswith(("mtp.", "model.mtp.")):
        return True
    if ".switch_mlp." in name:
        return True
    if ".ngram_embedding.shards." in name or ".ngram_embedding.shard_" in name:
        return True
    return False


def _merge_linears(weights: dict[str, mx.array], parts: list[str], *, target: str) -> None:
    for suffix in ("weight", "scales", "biases"):
        keys = [f"{p}.{suffix}" for p in parts]
        if all(k in weights for k in keys):
            weights[f"{target}.{suffix}"] = mx.concatenate([weights.pop(k) for k in keys], axis=-2)


def _check_ngram_constant(ple_embedding: nn.Module, key: str, value: mx.array) -> None:
    rebuilt = {
        "layer_multipliers": ple_embedding._mults,
        "ngram_heads_vocab_sizes": ple_embedding._sizes,
        "ngram_heads_offsets": ple_embedding._offsets,
    }[key.rsplit(".", 1)[1]]
    if not mx.array_equal(rebuilt, value.astype(rebuilt.dtype)):
        raise ValueError(
            f"{key}: rebuilt n-gram constant does not match checkpoint "
            f"({rebuilt.tolist()} vs {value.tolist()})"
        )


def _scan_model_headers(
    model_dir: Path, *, include_mtp: bool
) -> tuple[dict[Path, list[str]], dict[int, dict[str, tuple[Path, int, int, list[int]]]], bool]:
    """Zero-RAM scan of all .safetensors headers.

    Returns:
      - shard_to_backbone_keys: map of safetensors file -> list of resident keys to load
      - ple_shard_table: map of shard_idx -> {"weight"|"scales"|"biases": (path, abs_off, nbytes, shape)}
      - fold_norms: whether `_FOLD_ONE` norms need `1.0 + v` folding
    """
    shard_to_keys: dict[Path, list[str]] = {}
    ple_shard_table: dict[int, dict[str, tuple[Path, int, int, list[int]]]] = {}
    fold_norms = False

    for sf_path in sorted(model_dir.glob("*.safetensors")):
        if sf_path.name == "model-vision.safetensors":
            continue
        if not include_mtp and sf_path.name == "model-mtp.safetensors":
            continue

        data_base, header = _read_safetensors_header(sf_path)
        keep_keys: list[str] = []
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if name.startswith("model.language_model.") or (
                name.startswith("language_model.") and ".ngram_embedding.shards." in name
            ):
                fold_norms = True

            if ".ngram_embedding.shards." in name:
                # e.g. language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight
                tail = name.split(".ngram_embedding.shards.", 1)[1]
                s_idx_str, part = tail.split(".", 1)
                start, end = meta["data_offsets"]
                ple_shard_table.setdefault(int(s_idx_str), {})[part] = (
                    sf_path,
                    data_base + start,
                    end - start,
                    meta["shape"],
                )
                continue

            if not _should_skip_weight(name, include_mtp=include_mtp):
                keep_keys.append(name)

        if keep_keys:
            shard_to_keys[sf_path] = keep_keys

    return shard_to_keys, ple_shard_table, fold_norms


@dataclass
class LoadedBackbone:
    model: nn.Module
    tokenizer: Any | None
    config: dict[str, Any]
    stats: dict[str, Any]


_BACKBONE_COMPILED = False


def compile_backbone_ops(hc: int = 4, d: int = 2048) -> None:
    """Fuse Qwen4's 81 `GatedResidual` hyper-connection blocks and `_inject` via `mx.compile`.

    Replaces repeated small elementwise Metal dispatches (`silu`, `sigmoid`,
    `reshape`, `mul`, `mean`, `add`) across all 81 hyper-connection calls/step
    with compiled fused Metal kernels (all compiled args are pure `mx.array`).
    """
    global _BACKBONE_COMPILED
    if _BACKBONE_COMPILED:
        return
    from mlx_lm.models.qwen4_exp import layers as q4_layers

    inv_hc = 1.0 / float(hc)

    @mx.compile
    def _compiled_inject(hyper: mx.array, x: mx.array, inject: mx.array) -> mx.array:
        return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)

    @mx.compile
    def _compiled_hc_mix_combine(
        normed: mx.array,
        up_out: mx.array,
        inject_logits: mx.array,
    ) -> tuple[mx.array, mx.array]:
        w = mx.sigmoid(up_out).reshape(*up_out.shape[:-1], hc, d)
        mixed = (w * normed.reshape(*normed.shape[:-1], hc, d)).mean(axis=-2)
        inject = 2.0 * mx.sigmoid(inject_logits * inv_hc)
        return mixed, inject

    @mx.compile
    def _compiled_hc_mix_only(
        normed: mx.array,
        up_out: mx.array,
    ) -> mx.array:
        w = mx.sigmoid(up_out).reshape(*up_out.shape[:-1], hc, d)
        return (w * normed.reshape(*normed.shape[:-1], hc, d)).mean(axis=-2)

    @mx.compile
    def _compiled_silu_div(x: mx.array) -> mx.array:
        return nn.silu(x * inv_hc)

    def _fast_gated_residual_call(self: Any, hyper: mx.array) -> mx.array | tuple[mx.array, mx.array]:
        normed = self.hc_norm(hyper)
        down = self.input_mix_weight_down(normed)
        w = _compiled_silu_div(down[..., : self.lowrank])
        up_out = self.input_mix_weight_up(w)
        if not self.use_combine:
            return _compiled_hc_mix_only(normed, up_out)
        return _compiled_hc_mix_combine(normed, up_out, down[..., self.lowrank :])

    q4_layers._inject = _compiled_inject
    q4_layers.GatedResidual.__call__ = _fast_gated_residual_call
    _BACKBONE_COMPILED = True


def load_backbone(
    model_dir: str | Path = "/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit",
    *,
    load_tokenizer: bool = True,
    trust_remote_code: bool = True,
    compile_ops: bool = True,
) -> LoadedBackbone:
    """Lazily load ONLY the ~2.82 GiB resident text backbone into MLX unified memory."""
    t0 = time.perf_counter()
    model_path = Path(model_dir)

    # 1. Register Unsloth's qwen4_moe adapter on mlx-lm
    patch_res = patch_qwen4_moe()
    if not patch_res.get("mlx_lm"):
        raise RuntimeError(
            f"patch_qwen4_moe() failed for mlx_lm ({patch_res}). "
            "Ensure mlx-lm from GitHub main (with qwen4_exp) is installed."
        )

    from mlx_lm.utils import _get_classes, infer_quant_config, load_config

    config = load_config(model_path)
    model_class, model_args_class = _get_classes(config)
    model_args = model_args_class.from_dict(config)

    # 2. Zero-RAM header scan to locate resident backbone tensors + PLE shard offsets
    shard_to_keys, ple_shard_table, fold_norms = _scan_model_headers(model_path, include_mtp=False)

    # 3. Instantiate model lazily (0 B allocated until eval) and immediately detach
    #    18.125 GiB switch_mlp + 10.73 GiB NGramEmbedding BEFORE quantization/eval!
    model = model_class(model_args)
    for idx, layer in enumerate(model.layers):
        layer.mlp.switch_mlp = UnloadedSwitchMLP(idx)
        if getattr(layer, "ple", None) is not None and ple_shard_table:
            layer.ple.ple_embedding = SSDNgramEmbedding(
                layer.ple.ple_embedding,
                ple_shard_table,
                bits=4,
                group_size=64,
                mode="affine",
            )

    # 4. Selectively load ONLY resident backbone tensors shard-by-shard
    raw_weights: dict[str, mx.array] = {}
    for sf_path, keys in shard_to_keys.items():
        # mx.load on safetensors is lazy; extract only wanted keys and eval immediately
        shard_dict = mx.load(str(sf_path))
        selected = {k: shard_dict[k] for k in keys}
        del shard_dict
        mx.eval(*selected.values())
        raw_weights.update(selected)
        del selected
        gc.collect()

    # 5. Sanitize keys (exact parity with mlx_lm.models.qwen4_exp.checkpoint.sanitize)
    weights: dict[str, mx.array] = {}
    for k, v in raw_weights.items():
        if k.startswith("model.language_model."):
            k = "model." + k[len("model.language_model.") :]
        elif k.startswith("language_model."):
            k = k[len("language_model.") :]

        if k.endswith(_NGRAM_CONSTANTS):
            layer_idx = int(k.split(".layers.")[1].split(".")[0])
            _check_ngram_constant(model.model.layers[layer_idx].ple.ple_embedding, k, v)
            continue

        if k.endswith("conv1d.weight") and v.ndim == 3 and v.shape[1] == 1:
            v = v.transpose(0, 2, 1)
        if fold_norms and k.endswith(_FOLD_ONE):
            v = 1.0 + v
        weights[k] = v
    raw_weights.clear()

    # Merge block_inject_weight into input_mix_weight_down along axis=-2
    for k in [k for k in weights if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        down = p + "input_mix_weight_down"
        _merge_linears(weights, [down, p + "block_inject_weight"], target=down)

    # 6. Quantize resident backbone modules to match exact checkpoint quantization
    quant_cfg = config.get("quantization")
    if quant_cfg is not None:
        def class_predicate(p: str, m: nn.Module):
            if not hasattr(m, "to_quantized"):
                return False
            if p in quant_cfg and isinstance(quant_cfg[p], dict):
                return quant_cfg[p]
            if f"{p}.scales" not in weights:
                return False
            return infer_quant_config(p, m, weights)

        nn.quantize(
            model,
            group_size=quant_cfg["group_size"],
            bits=quant_cfg["bits"],
            mode=quant_cfg.get("mode", "affine"),
            class_predicate=class_predicate,
        )

    # 7. Load weights strictly and materialize resident backbone
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    model.eval()
    if compile_ops:
        compile_backbone_ops(
            hc=int(model_args.text.hc_count),
            d=int(model_args.text.hidden_size),
        )
    total_loaded_bytes = sum(v.nbytes for v in weights.values())
    num_loaded_tensors = len(weights)
    weights.clear()
    gc.collect()

    tokenizer = None
    if load_tokenizer:
        from mlx_lm.tokenizer_utils import load as load_tok
        tokenizer = load_tok(model_path, tokenizer_config_extra={"trust_remote_code": trust_remote_code})

    dt = time.perf_counter() - t0
    stats = {
        "load_seconds": round(dt, 2),
        "loaded_tensors": num_loaded_tensors,
        "loaded_bytes": total_loaded_bytes,
        "loaded_mib": round(total_loaded_bytes / MIB, 2),
        "mlx_active_mib": round(mx.get_active_memory() / MIB, 2),
        "mlx_peak_mib": round(mx.get_peak_memory() / MIB, 2),
        "ple_shards_indexed": len(ple_shard_table),
        "fold_norms": fold_norms,
    }
    return LoadedBackbone(model=model, tokenizer=tokenizer, config=config, stats=stats)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Test Qnow lazy backbone loader (no routed experts loaded)")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit"),
        help="Path to local Qwen4-35B-A3B-MLX-4bit checkpoint",
    )
    parser.add_argument("--no-tokenizer", action="store_true", help="Skip loading tokenizer")
    args = parser.parse_args()

    loaded = load_backbone(args.model_dir, load_tokenizer=not args.no_tokenizer)
    print("=" * 68)
    print("Qnow Lazy Backbone Loader — OK")
    print("=" * 68)
    for k, v in loaded.stats.items():
        print(f"  {k:<22}: {v}")
    if loaded.tokenizer is not None:
        print(f"  {'tokenizer':<22}: {type(loaded.tokenizer).__name__}")


if __name__ == "__main__":
    main()
