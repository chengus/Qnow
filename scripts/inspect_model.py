#!/usr/bin/env python3
"""Zero-RAM metadata audit & exact RAM budget calculator for Qwen4-35B-A3B-MLX-4bit.

Reads only config.json, model.safetensors.index.json, and the 8-byte + JSON
headers of each .safetensors file. Never loads tensor payloads into RAM.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import struct
from typing import Any


KIB = 1024
MIB = 1024**2
GIB = 1024**3
PAGE_SIZE = 4096


def fmt_bytes(n: int) -> str:
    if n >= GIB:
        return f"{n:,} B ({n / MIB:,.2f} MiB | {n / GIB:.4f} GiB)"
    if n >= MIB:
        return f"{n:,} B ({n / MIB:,.2f} MiB)"
    return f"{n:,} B ({n / KIB:,.2f} KiB)"


def read_safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header JSON in {path}")
    return json.loads(header_bytes.decode("utf-8"))


def categorize_tensor(name: str, source_file: str) -> str:
    lower = name.lower()
    if "vision" in lower or "visual" in lower or source_file == "model-vision.safetensors":
        return "vision"
    if name.startswith("mtp.") or source_file == "model-mtp.safetensors":
        if ".switch_mlp." in lower:
            return "mtp_routed_experts"
        return "mtp_backbone"
    if ".switch_mlp." in lower:
        return "routed_experts_main"
    if ".ple." in lower or "engram" in lower:
        if ".ngram_embedding.shards." in lower:
            return "ple_engram_shards"
        return "ple_engram_resident"
    return "always_on_backbone"


def subcategorize_backbone(name: str) -> str:
    lower = name.lower()
    if "embed_tokens" in lower:
        return "embeddings"
    if "lm_head" in lower:
        return "lm_head"
    if "hyper_connection" in lower:
        return "hyper_connections"
    if "shared_expert" in lower:
        return "shared_experts"
    if ".mlp.gate." in lower or lower.endswith(".mlp.gate.weight"):
        return "moe_routers"
    if "linear_attn" in lower:
        return "linear_attn (DeltaNet)"
    if "self_attn" in lower:
        return "self_attn (Full Attn)"
    if "norm" in lower:
        return "norms"
    return "other_backbone"


def compute_state_sizes(text_cfg: dict[str, Any]) -> dict[str, int]:
    """Compute exact per-token KV/indexer bytes and fixed DeltaNet/PLE state bytes."""
    layer_types = text_cfg.get("layer_types", [])
    n_full = sum(1 for t in layer_types if t == "full_attention")
    n_linear = sum(1 for t in layer_types if t == "linear_attention")
    mtp_cfg = text_cfg.get("mtp", {})
    n_mtp_full = sum(1 for t in mtp_cfg.get("layer_types", []) if t == "full_attention")

    # Full attention KV cache (bf16/fp16 = 2 bytes per element)
    kv_heads = text_cfg["num_key_value_heads"]
    head_dim = text_cfg["head_dim"]
    kv_bytes_per_layer_per_tok = 2 * kv_heads * head_dim * 2  # K + V, 2 bytes
    main_kv_per_tok = n_full * kv_bytes_per_layer_per_tok
    mtp_kv_per_tok = n_mtp_full * kv_bytes_per_layer_per_tok

    # Sparse attention indexer key cache (compressed by indexer_compress_ratio)
    idx_kv_heads = text_cfg.get("indexer_kv_heads", 0)
    idx_head_dim = text_cfg.get("indexer_head_dim", 0)
    idx_compress = max(1, text_cfg.get("indexer_compress_ratio", 1))
    # Report uncompressed upper bound and compressed estimate (bf16 = 2 bytes)
    indexer_raw_per_tok = n_full * idx_kv_heads * idx_head_dim * 2
    indexer_compressed_per_tok = indexer_raw_per_tok // idx_compress

    # DeltaNet fixed recurrent state per linear layer:
    # S: [num_value_heads, key_head_dim, value_head_dim] in mamba_ssm_dtype (float32 = 4B)
    # Conv1d state: [(2 * k_heads * k_dim + v_heads * v_dim), conv_kernel_dim - 1] in bf16 (2B)
    lin_k_heads = text_cfg["linear_num_key_heads"]
    lin_k_dim = text_cfg["linear_key_head_dim"]
    lin_v_heads = text_cfg["linear_num_value_heads"]
    lin_v_dim = text_cfg["linear_value_head_dim"]
    lin_conv_k = text_cfg["linear_conv_kernel_dim"]
    ssm_bytes = 4 if text_cfg.get("mamba_ssm_dtype", "float32") == "float32" else 2

    ssm_state_per_layer = lin_v_heads * lin_k_dim * lin_v_dim * ssm_bytes
    conv_dim = 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim
    conv_state_per_layer = conv_dim * (lin_conv_k - 1) * 2
    deltanet_fixed_bytes = n_linear * (ssm_state_per_layer + conv_state_per_layer)

    # PLE conv1d state: [ple_embed_dim * 4 (hc_count), ple_conv_kernel_size - 1] in bf16 (2B)
    ple_conv_k = text_cfg.get("ple_conv_kernel_size", 4)
    ple_embed_dim = text_cfg.get("ple_embed_dim", text_cfg["hidden_size"])
    hc_count = text_cfg.get("hc_count", 4)
    ple_conv_state_bytes = (ple_embed_dim * hc_count) * (ple_conv_k - 1) * 2

    return {
        "n_full_layers": n_full,
        "n_linear_layers": n_linear,
        "n_mtp_full_layers": n_mtp_full,
        "main_kv_per_tok": main_kv_per_tok,
        "mtp_kv_per_tok": mtp_kv_per_tok,
        "indexer_raw_per_tok": indexer_raw_per_tok,
        "indexer_compressed_per_tok": indexer_compressed_per_tok,
        "deltanet_fixed_bytes": deltanet_fixed_bytes,
        "ple_conv_state_bytes": ple_conv_state_bytes,
    }


def audit_model(model_dir: Path) -> dict[str, Any]:
    config_path = model_dir / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    index_path = model_dir / "model.safetensors.index.json"
    index_data = None
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            index_data = json.load(f)

    safetensors_files = sorted(model_dir.glob("*.safetensors"))
    if not safetensors_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    categories: dict[str, int] = defaultdict(int)
    cat_counts: dict[str, int] = defaultdict(int)
    backbone_sub: dict[str, int] = defaultdict(int)
    backbone_sub_counts: dict[str, int] = defaultdict(int)

    # Verify ALL switch_mlp layers (not just layer 0)
    expert_signatures: dict[str, set[tuple[str, tuple[int, ...], int]]] = defaultdict(set)
    expert_layers_seen: dict[str, set[str]] = defaultdict(set)
    ple_resident_tensors: list[tuple[str, str, list[int], int]] = []
    ple_shard_row_bytes: set[tuple[str, int, int]] = set()
    mtp_backbone_tensors: list[tuple[str, str, list[int], int]] = []

    seen_tensors: dict[str, str] = {}
    duplicate_tensors: list[str] = []
    total_tensor_bytes = 0

    for sf_path in safetensors_files:
        header = read_safetensors_header(sf_path)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if name in seen_tensors:
                duplicate_tensors.append(name)
            seen_tensors[name] = sf_path.name

            start, end = meta["data_offsets"]
            nbytes = end - start
            dtype = meta["dtype"]
            shape = meta["shape"]
            total_tensor_bytes += nbytes

            cat = categorize_tensor(name, sf_path.name)
            categories[cat] += nbytes
            cat_counts[cat] += 1

            if cat == "always_on_backbone":
                sub = subcategorize_backbone(name)
                backbone_sub[sub] += nbytes
                backbone_sub_counts[sub] += 1
            elif cat == "ple_engram_resident":
                ple_resident_tensors.append((name, dtype, shape, nbytes))
            elif cat == "ple_engram_shards":
                suffix = name.rsplit(".", 1)[-1]
                rows = shape[0]
                ple_shard_row_bytes.add((suffix, rows, nbytes // rows))
            elif cat == "mtp_backbone":
                mtp_backbone_tensors.append((name, dtype, shape, nbytes))
            elif cat in ("routed_experts_main", "mtp_routed_experts"):
                prefix, suffix = name.split(".switch_mlp.", 1)
                expert_layers_seen[cat].add(prefix)
                expert_signatures[f"{cat}:{suffix}"].add((dtype, tuple(shape), nbytes))

    # Cross-check index.json against safetensors headers
    index_check: dict[str, Any] = {"present": index_data is not None}
    if index_data is not None:
        weight_map = index_data.get("weight_map", {})
        expected_total = index_data.get("metadata", {}).get("total_size")
        in_index_not_sf = sorted(set(weight_map.keys()) - set(seen_tensors.keys()))
        in_sf_not_index = sorted(set(seen_tensors.keys()) - set(weight_map.keys()))
        file_mismatches = [
            k for k in set(weight_map.keys()) & set(seen_tensors.keys())
            if weight_map[k] != seen_tensors[k]
        ]
        index_check.update({
            "expected_total_size": expected_total,
            "total_size_matches": expected_total == total_tensor_bytes,
            "weight_map_count": len(weight_map),
            "seen_tensor_count": len(seen_tensors),
            "duplicate_tensors": duplicate_tensors,
            "in_index_not_sf": in_index_not_sf,
            "in_sf_not_index": in_sf_not_index,
            "file_mismatches": file_mismatches,
        })

    # Summarize quantization overrides in config.json
    quant_cfg = config.get("quantization", {})
    quant_overrides: dict[tuple[int, int, str], int] = defaultdict(int)
    for v in quant_cfg.values():
        if isinstance(v, dict):
            quant_overrides[(v.get("bits"), v.get("group_size"), v.get("mode"))] += 1

    text_cfg = config.get("text_config", config)
    state_sizes = compute_state_sizes(text_cfg)

    return {
        "config": config,
        "files": [p.name for p in safetensors_files],
        "total_tensor_bytes": total_tensor_bytes,
        "index_check": index_check,
        "quant_overrides": dict(quant_overrides),
        "state_sizes": state_sizes,
        "categories": dict(categories),
        "cat_counts": dict(cat_counts),
        "backbone_sub": dict(backbone_sub),
        "backbone_sub_counts": dict(backbone_sub_counts),
        "expert_signatures": {k: sorted(v) for k, v in expert_signatures.items()},
        "expert_layer_counts": {k: len(v) for k, v in expert_layers_seen.items()},
        "ple_resident_tensors": ple_resident_tensors,
        "ple_shard_row_bytes": sorted(ple_shard_row_bytes),
        "mtp_backbone_tensors": mtp_backbone_tensors,
    }


def print_report(res: dict[str, Any]) -> None:
    cfg = res["config"]
    text_cfg = cfg.get("text_config", cfg)
    quant_cfg = cfg.get("quantization", {})
    idx = res["index_check"]
    st = res["state_sizes"]

    print("=" * 82)
    print("Qnow Zero-RAM Metadata Audit")
    print("=" * 82)
    print(f"Architectures       : {cfg.get('architectures')}")
    print(f"num_hidden_layers   : {text_cfg.get('num_hidden_layers')} "
          f"({st['n_linear_layers']} linear_attn + {st['n_full_layers']} full_attn)")
    print(f"hidden_size         : {text_cfg.get('hidden_size')} | moe_intermediate={text_cfg.get('moe_intermediate_size')}")
    print(f"num_experts         : {text_cfg.get('num_experts')} (top_k={text_cfg.get('num_experts_per_tok')})")
    print(f"num_kv_heads        : {text_cfg.get('num_key_value_heads')} (head_dim={text_cfg.get('head_dim')})")
    print(f"ple_layer_ids       : {text_cfg.get('ple_layer_ids')} (weights live under layers.1.ple)")
    print(f"quantization        : default bits={quant_cfg.get('bits')}, group_size={quant_cfg.get('group_size')}, mode={quant_cfg.get('mode')}")
    print(f"quant overrides     : {res['quant_overrides']}")
    print(f"Safetensors files   : {len(res['files'])}")
    print(f"Total tensor bytes  : {fmt_bytes(res['total_tensor_bytes'])}")
    if idx["present"]:
        ok = (
            idx["total_size_matches"]
            and not idx["duplicate_tensors"]
            and not idx["in_index_not_sf"]
            and not idx["in_sf_not_index"]
            and not idx["file_mismatches"]
        )
        status = "PASS (exact 1:1 match)" if ok else "MISMATCH"
        print(f"Index verification  : {status} ({idx['seen_tensor_count']} tensors)")
    print()

    print("--- Component Breakdown ---")
    for cat in (
        "always_on_backbone",
        "ple_engram_resident",
        "mtp_backbone",
        "ple_engram_shards",
        "routed_experts_main",
        "mtp_routed_experts",
        "vision",
    ):
        b = res["categories"].get(cat, 0)
        c = res["cat_counts"].get(cat, 0)
        print(f"  {cat:<22} : {c:4d} tensors | {fmt_bytes(b)}")

    resident_no_mtp = res["categories"].get("always_on_backbone", 0) + res["categories"].get("ple_engram_resident", 0)
    resident_with_mtp = resident_no_mtp + res["categories"].get("mtp_backbone", 0)
    print(f"  -> Resident baseline (no MTP)   : {fmt_bytes(resident_no_mtp)}")
    print(f"  -> Resident baseline (with MTP) : {fmt_bytes(resident_with_mtp)}")

    print()
    print("--- Always-On Backbone Breakdown ---")
    for sub, b in sorted(res["backbone_sub"].items(), key=lambda x: -x[1]):
        c = res["backbone_sub_counts"][sub]
        print(f"  {sub:<24} : {c:4d} tensors | {fmt_bytes(b)}")

    print()
    print("--- PLE / Engram Details ---")
    print(f"  SSD-paged shards row layout : {res['ple_shard_row_bytes']}")
    row_bytes_total = sum(rb for _, _, rb in res["ple_shard_row_bytes"])
    heads_total = text_cfg.get("heads_per_ngram", 8) * (text_cfg.get("ngram_size", 3) - 1)
    print(f"  Per-row payload             : {row_bytes_total} B ({heads_total} heads/tok = {row_bytes_total * heads_total} B/tok)")
    print(f"  Resident PLE tensors ({len(res['ple_resident_tensors'])}):")
    for name, dtype, shape, nbytes in res["ple_resident_tensors"]:
        print(f"    {name} | {dtype} | {shape} | {fmt_bytes(nbytes)}")

    print()
    print("--- Routed Expert Uniformity Check (All Layers) ---")
    print(f"  Layer counts : {res['expert_layer_counts']}")
    main_layer_bytes = 0
    mtp_layer_bytes = 0
    all_uniform = True
    for key, sigs in sorted(res["expert_signatures"].items()):
        if len(sigs) != 1:
            all_uniform = False
        dt, sh, nb = sigs[0]
        flag = "OK" if len(sigs) == 1 else f"NON-UNIFORM ({len(sigs)} variants!)"
        print(f"  {key:<42} | {dt:<4} | {str(list(sh)):<18} | {fmt_bytes(nb)} | {flag}")
        if key.startswith("routed_experts_main:"):
            main_layer_bytes += nb
        else:
            mtp_layer_bytes += nb
    num_experts = text_cfg.get("num_experts", 256)
    expert_bytes = main_layer_bytes // num_experts
    aligned = (expert_bytes % PAGE_SIZE) == 0
    print(f"  -> Uniform across all 41 layers : {all_uniform}")
    print(f"  -> Per-expert size              : {fmt_bytes(expert_bytes)} "
          f"({expert_bytes // PAGE_SIZE} x 4 KiB pages, page-aligned={aligned})")

    print()
    print("--- KV Cache & Recurrent State Math (Exact from config.json) ---")
    print(f"  DeltaNet fixed state (30 layers, fp32 SSM + bf16 conv) : {fmt_bytes(st['deltanet_fixed_bytes'])}")
    print(f"  PLE conv1d fixed state                                 : {fmt_bytes(st['ple_conv_state_bytes'])}")
    print(f"  Main KV cache (10 full_attn layers, bf16)              : {fmt_bytes(st['main_kv_per_tok'])} / token")
    print(f"  MTP KV cache (1 full_attn layer, bf16)                 : {fmt_bytes(st['mtp_kv_per_tok'])} / token")
    print(f"  Indexer key cache (10 layers, bf16)                    : {fmt_bytes(st['indexer_raw_per_tok'])} / tok raw "
          f"({fmt_bytes(st['indexer_compressed_per_tok'])} / tok @ {text_cfg.get('indexer_compress_ratio')}x compress)")

    print()
    print("--- Dynamic RAM Budget Tiers (Exact Slot Math) ---")
    # Tiers: (name, cap_gib, use_mtp, ctx_tokens, runtime_mib)
    tiers = [
        ("Tight", 4.0, False, 4096, 220),
        ("Balanced", 6.0, True, 8192, 260),
        ("Performance", 8.0, True, 12288, 280),
        ("High-Cache", 10.0, True, 16384, 300),
        ("Dedicated", 12.0, True, 16384, 300),
    ]
    print(f"  {'Tier':<12} {'Cap':>6} {'Backbone':>9} {'KV+State':>9} {'Runtime':>8} "
          f"{'SlotBank':>10} {'Slots':>11} {'PerLayer':>11} {'Coverage':>8}")
    for name, cap_gib, use_mtp, ctx, runtime_mib in tiers:
        cap_bytes = int(cap_gib * GIB)
        bb_bytes = resident_with_mtp if use_mtp else resident_no_mtp
        kv_per_tok = st["main_kv_per_tok"] + (st["mtp_kv_per_tok"] if use_mtp else 0) + st["indexer_compressed_per_tok"]
        state_bytes = st["deltanet_fixed_bytes"] + st["ple_conv_state_bytes"] + ctx * kv_per_tok
        rt_bytes = runtime_mib * MIB
        avail_bytes = max(0, cap_bytes - bb_bytes - state_bytes - rt_bytes)

        n_layers = 41 if use_mtp else 40
        total_experts = n_layers * num_experts
        per_layer = avail_bytes // (n_layers * expert_bytes)
        slots = per_layer * n_layers
        slot_bytes = slots * expert_bytes
        cov = 100.0 * slots / total_experts
        print(
            f"  {name:<12} {cap_gib:5.1f}G {bb_bytes/GIB:8.2f}G {state_bytes/GIB:8.2f}G {rt_bytes/GIB:7.2f}G "
            f"{slot_bytes/GIB:9.2f}G {slots:5d} ({slot_bytes/MIB:6.0f}M) {per_layer:3d}/{n_layers:<2d}L    {cov:6.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-RAM metadata audit for Qwen4-35B-A3B-MLX-4bit")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit"),
        help="Path to the local HuggingFace model directory",
    )
    args = parser.parse_args()
    res = audit_model(args.model_dir)
    print_report(res)


if __name__ == "__main__":
    main()
