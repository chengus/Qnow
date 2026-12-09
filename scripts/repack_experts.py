#!/usr/bin/env python3
"""One-time, low-RAM, 4 KB page-aligned MoE expert repacker for Qnow (Phase 1 #1).

Streams through Qwen4-35B-A3B-MLX-4bit safetensors shards one layer at a time
(~464 MiB peak RAM) and packs all 40 main MoE layers + 1 MTP MoE layer into
contiguous per-layer binary files so any (layer, expert_id) can be fetched in a
single 1.8125 MiB (1,900,544 B = 464 x 4 KiB pages) pread() syscall.

SSD Safety (see SSD.md):
- Writes ~18.58 GiB once; skips already-complete layer files unless --force.
- Uses atomic .tmp -> rename per layer so interrupted runs are safely resumable.
- Supports --dry-run to validate headers and disk space without writing.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import shutil
import struct
import sys
import time
from typing import Any


PAGE_SIZE = 4096
MIB = 1024**2
GIB = 1024**3

# Canonical order of the 9 tensors inside each contiguous expert blob.
# Every sub-tensor slice is 32 KiB-aligned, and the total is 1,900,544 B (464 x 4 KiB).
TENSOR_ORDER: tuple[str, ...] = (
    "gate_proj.weight",
    "gate_proj.scales",
    "gate_proj.biases",
    "up_proj.weight",
    "up_proj.scales",
    "up_proj.biases",
    "down_proj.weight",
    "down_proj.scales",
    "down_proj.biases",
)


def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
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


def build_tensor_locator(model_dir: Path) -> dict[str, tuple[Path, int, int, int, str, list[int]]]:
    """Map tensor_name -> (file_path, abs_byte_offset, nbytes, num_experts, dtype, shape)."""
    locator: dict[str, tuple[Path, int, int, int, str, list[int]]] = {}
    for sf_path in sorted(model_dir.glob("*.safetensors")):
        data_base, header = read_safetensors_header(sf_path)
        for name, meta in header.items():
            if name == "__metadata__" or ".switch_mlp." not in name:
                continue
            start, end = meta["data_offsets"]
            nbytes = end - start
            shape = meta["shape"]
            locator[name] = (sf_path, data_base + start, nbytes, shape[0], meta["dtype"], shape)
    return locator


def discover_layers(
    locator: dict[str, tuple[Path, int, int, int, str, list[int]]],
    num_main_layers: int,
    include_mtp: bool,
) -> list[tuple[str, str, str]]:
    """Return ordered list of (layer_key, output_filename, tensor_prefix)."""
    layers: list[tuple[str, str, str]] = []
    for i in range(num_main_layers):
        prefix = f"language_model.model.layers.{i}.mlp.switch_mlp"
        layers.append((str(i), f"layer_{i:02d}.bin", prefix))
    if include_mtp:
        mtp_prefix = "mtp.layers.0.mlp.switch_mlp"
        if f"{mtp_prefix}.{TENSOR_ORDER[0]}" in locator:
            layers.append(("mtp.0", "mtp_00.bin", mtp_prefix))
    # Verify all 9 tensors exist for every discovered layer
    for layer_key, _, prefix in layers:
        for suffix in TENSOR_ORDER:
            full_name = f"{prefix}.{suffix}"
            if full_name not in locator:
                raise FileNotFoundError(f"Missing expected tensor for layer {layer_key}: {full_name}")
    return layers


def build_expert_layout(
    locator: dict[str, tuple[Path, int, int, int, str, list[int]]],
    layers: list[tuple[str, str, str]],
) -> tuple[int, int, list[dict[str, Any]]]:
    """Verify uniformity across all layers and return (num_experts, expert_bytes, layout)."""
    ref_prefix = layers[0][2]
    num_experts = locator[f"{ref_prefix}.{TENSOR_ORDER[0]}"][3]

    layout: list[dict[str, Any]] = []
    offset = 0
    for suffix in TENSOR_ORDER:
        _, _, nbytes, n_exp, dtype, shape = locator[f"{ref_prefix}.{suffix}"]
        if n_exp != num_experts or nbytes % num_experts != 0:
            raise ValueError(f"Unexpected expert count/size for {ref_prefix}.{suffix}: shape={shape}, nbytes={nbytes}")
        per_expert_bytes = nbytes // num_experts
        layout.append({
            "name": suffix,
            "dtype": dtype,
            "shape": shape[1:],
            "offset": offset,
            "nbytes": per_expert_bytes,
        })
        offset += per_expert_bytes

    expert_bytes = offset
    if expert_bytes % PAGE_SIZE != 0:
        raise ValueError(
            f"Expert blob size ({expert_bytes} B) is not a multiple of {PAGE_SIZE} B; padding required."
        )

    # Verify every layer matches the reference layout identically
    for layer_key, _, prefix in layers[1:]:
        for item in layout:
            full_name = f"{prefix}.{item['name']}"
            _, _, nbytes, n_exp, dtype, shape = locator[full_name]
            if n_exp != num_experts or dtype != item["dtype"] or shape[1:] != item["shape"] or nbytes // n_exp != item["nbytes"]:
                raise ValueError(
                    f"Non-uniform expert tensor at layer {layer_key} ({full_name}): "
                    f"got dtype={dtype}, shape={shape}, nbytes={nbytes}"
                )

    return num_experts, expert_bytes, layout


def repack_layer(
    layer_key: str,
    prefix: str,
    out_path: Path,
    locator: dict[str, tuple[Path, int, int, int, str, list[int]]],
    num_experts: int,
    expert_bytes: int,
    layout: list[dict[str, Any]],
) -> None:
    """Read one layer's 9 switch_mlp tensors (~464 MiB), write contiguous experts, then free."""
    raw_tensors: list[bytes] = []
    for item in layout:
        sf_path, abs_offset, nbytes, _, _, _ = locator[f"{prefix}.{item['name']}"]
        with sf_path.open("rb") as f:
            f.seek(abs_offset)
            buf = f.read(nbytes)
            if len(buf) != nbytes:
                raise IOError(f"Short read on {sf_path} for {prefix}.{item['name']}: {len(buf)} != {nbytes}")
            raw_tensors.append(buf)

    tmp_path = out_path.with_suffix(".bin.tmp")
    expert_buf = bytearray(expert_bytes)
    try:
        with tmp_path.open("wb", buffering=4 * MIB) as out_f:
            for e in range(num_experts):
                for tensor_bytes, item in zip(raw_tensors, layout):
                    sub_nbytes = item["nbytes"]
                    src_start = e * sub_nbytes
                    dst_start = item["offset"]
                    expert_buf[dst_start : dst_start + sub_nbytes] = tensor_bytes[src_start : src_start + sub_nbytes]
                out_f.write(expert_buf)
            out_f.flush()
            os.fsync(out_f.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        raw_tensors.clear()
        del expert_buf
        gc.collect()


def verify_repacked(
    output_dir: Path,
    locator: dict[str, tuple[Path, int, int, int, str, list[int]]],
    layers: list[tuple[str, str, str]],
    num_experts: int,
    expert_bytes: int,
    layout: list[dict[str, Any]],
    samples: int = 16,
) -> None:
    """Spot-check random (layer, expert_id) blobs via os.pread() against original safetensors."""
    rng = random.Random(42)
    expected_file_bytes = num_experts * expert_bytes

    # Check every layer file exists with exact size
    for layer_key, filename, _ in layers:
        p = output_dir / filename
        if not p.exists():
            raise FileNotFoundError(f"Missing repacked layer file: {p}")
        actual = p.stat().st_size
        if actual != expected_file_bytes:
            raise ValueError(f"Size mismatch for {p}: {actual} != {expected_file_bytes}")

    # Byte-exact pread() verification on random (layer, expert_id) pairs
    picks = [
        (rng.choice(layers), rng.randrange(num_experts))
        for _ in range(samples)
    ]
    # Always include first expert of layer 0 and last expert of last layer
    picks.append((layers[0], 0))
    picks.append((layers[-1], num_experts - 1))

    for (layer_key, filename, prefix), eid in picks:
        fd = os.open(output_dir / filename, os.O_RDONLY)
        try:
            blob = os.pread(fd, expert_bytes, eid * expert_bytes)
        finally:
            os.close(fd)
        if len(blob) != expert_bytes:
            raise IOError(f"Short pread on {filename} expert {eid}")

        for item in layout:
            sf_path, abs_offset, _, _, _, _ = locator[f"{prefix}.{item['name']}"]
            sub_nbytes = item["nbytes"]
            src_fd = os.open(sf_path, os.O_RDONLY)
            try:
                expected = os.pread(src_fd, sub_nbytes, abs_offset + eid * sub_nbytes)
            finally:
                os.close(src_fd)
            actual = blob[item["offset"] : item["offset"] + sub_nbytes]
            if actual != expected:
                raise ValueError(f"Byte mismatch at layer={layer_key}, expert={eid}, tensor={item['name']}")

    print(f"[verify] PASS: {len(layers)} layer files size-verified + {len(picks)} random pread() byte-exact checks.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-time page-aligned MoE expert repacker for Qwen4-35B-A3B-MLX-4bit"
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit"),
        help="Path to the HuggingFace model directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/Users/lucentlu/models/Qwen4-35B-A3B-MLX-4bit-experts"),
        help="Destination directory for repacked per-layer .bin files and index.json",
    )
    parser.add_argument(
        "--no-mtp",
        action="store_true",
        help="Skip repacking mtp.layers.0.mlp.switch_mlp",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing complete layer files (increases SSD writes; avoid unless needed)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate source headers and disk space without writing any files",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing repacked store against the source safetensors",
    )
    parser.add_argument(
        "--verify-samples",
        type=int,
        default=16,
        help="Number of random (layer, expert_id) pread() spot-checks after repacking",
    )
    args = parser.parse_args()

    config_path = args.model_dir / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    text_cfg = config.get("text_config", config)
    num_main_layers = int(text_cfg["num_hidden_layers"])

    print(f"Scanning safetensors headers in {args.model_dir} ...")
    locator = build_tensor_locator(args.model_dir)
    layers = discover_layers(locator, num_main_layers=num_main_layers, include_mtp=not args.no_mtp)
    num_experts, expert_bytes, layout = build_expert_layout(locator, layers)

    layer_bytes = num_experts * expert_bytes
    total_bytes = len(layers) * layer_bytes
    print(f"Layers to pack : {len(layers)} ({num_main_layers} main + {len(layers) - num_main_layers} MTP)")
    print(f"Expert blob    : {expert_bytes:,} B ({expert_bytes / MIB:.4f} MiB = {expert_bytes // PAGE_SIZE} x 4 KiB pages)")
    print(f"Per-layer file : {layer_bytes:,} B ({layer_bytes / MIB:.2f} MiB)")
    print(f"Total output   : {total_bytes:,} B ({total_bytes / GIB:.4f} GiB)")
    print(f"Output dir     : {args.output_dir}")

    if args.verify_only:
        verify_repacked(args.output_dir, locator, layers, num_experts, expert_bytes, layout, samples=args.verify_samples)
        return

    # Check available disk space on the target filesystem
    check_path = args.output_dir if args.output_dir.exists() else args.output_dir.parent
    while not check_path.exists() and check_path != check_path.parent:
        check_path = check_path.parent
    free_bytes = shutil.disk_usage(check_path).free
    existing_complete = sum(
        layer_bytes
        for _, fn, _ in layers
        if not args.force and (args.output_dir / fn).exists() and (args.output_dir / fn).stat().st_size == layer_bytes
    )
    needed_bytes = total_bytes - existing_complete
    print(f"Disk free      : {free_bytes / GIB:.2f} GiB (need {needed_bytes / GIB:.2f} GiB)")
    if free_bytes < needed_bytes + 1 * GIB:
        print("ERROR: Insufficient free disk space (keeping at least 1 GiB headroom).", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        print("[dry-run] All source headers, layouts, alignment, and disk space checks PASSED. Nothing written.")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    written_layers = 0
    skipped_layers = 0

    for idx, (layer_key, filename, prefix) in enumerate(layers, start=1):
        out_path = args.output_dir / filename
        if not args.force and out_path.exists() and out_path.stat().st_size == layer_bytes:
            skipped_layers += 1
            print(f"[{idx:2d}/{len(layers)}] {filename:<14} (layer {layer_key:<5}) SKIP (already complete)")
            continue
        lt0 = time.perf_counter()
        repack_layer(layer_key, prefix, out_path, locator, num_experts, expert_bytes, layout)
        dt = time.perf_counter() - lt0
        written_layers += 1
        print(f"[{idx:2d}/{len(layers)}] {filename:<14} (layer {layer_key:<5}) WROTE {layer_bytes / MIB:.0f} MiB in {dt:.2f}s ({(layer_bytes / MIB) / dt:,.0f} MiB/s)")

    # Write compact offset index
    index_obj = {
        "version": 1,
        "model_dir": str(args.model_dir),
        "num_main_layers": num_main_layers,
        "num_mtp_layers": len(layers) - num_main_layers,
        "num_experts_per_layer": num_experts,
        "expert_bytes": expert_bytes,
        "page_size": PAGE_SIZE,
        "page_aligned": True,
        "quantization": {
            "gate_proj": {"bits": 4, "group_size": 64, "mode": "affine"},
            "up_proj": {"bits": 4, "group_size": 64, "mode": "affine"},
            "down_proj": {"bits": 5, "group_size": 64, "mode": "affine"},
        },
        "expert_layout": layout,
        "layers": {
            layer_key: {
                "file": filename,
                "num_experts": num_experts,
                "expert_bytes": expert_bytes,
                "file_bytes": layer_bytes,
                "source_prefix": prefix,
            }
            for layer_key, filename, prefix in layers
        },
    }
    index_tmp = args.output_dir / "index.json.tmp"
    index_path = args.output_dir / "index.json"
    index_tmp.write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")
    os.replace(index_tmp, index_path)

    total_dt = time.perf_counter() - t0
    print(f"\nDone in {total_dt:.1f}s (wrote {written_layers} layers, skipped {skipped_layers}). Index: {index_path}")

    if args.verify_samples > 0:
        verify_repacked(args.output_dir, locator, layers, num_experts, expert_bytes, layout, samples=args.verify_samples)


if __name__ == "__main__":
    main()
