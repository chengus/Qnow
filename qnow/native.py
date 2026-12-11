"""Python wrapper for Qnow's native C++ zero-copy Metal slot-bank extension (`qnow/_native.dylib`).

Auto-compiles `qnow/csrc/qnow_native.cpp` on first import (or when the C++ source is
newer than `_native.dylib`) using Apple `clang++ -O3 -std=c++20 -pthread`.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

_PKG_DIR = Path(__file__).resolve().parent
_SRC_PATH = _PKG_DIR / "csrc" / "qnow_native.cpp"
_LIB_PATH = _PKG_DIR / "_native.dylib"


class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.py_object),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


def get_mlx_buffer_ptr(arr: Any) -> int:
    """Return the raw unified-memory `MTLBuffer.contents()` pointer of an evaluated `mx.array`.

    For `mx.bfloat16` arrays (whose format isn't supported by Python's buffer protocol),
    views as `mx.uint16` which shares the exact same underlying `MTLBuffer` address.
    """
    import mlx.core as mx

    view = arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr
    buf = _PyBuffer()
    ret = ctypes.pythonapi.PyObject_GetBuffer(ctypes.py_object(view), ctypes.byref(buf), 0)
    if ret != 0 or not buf.buf:
        raise RuntimeError(f"PyObject_GetBuffer failed for mx.array (dtype={arr.dtype}, ret={ret})")
    ptr = int(buf.buf)
    ctypes.pythonapi.PyBuffer_Release(ctypes.byref(buf))
    return ptr


def _ensure_built() -> Path | None:
    if sys.platform != "darwin":
        return None
    if not _SRC_PATH.exists():
        return None
    needs_build = (not _LIB_PATH.exists()) or (
        _SRC_PATH.stat().st_mtime > _LIB_PATH.stat().st_mtime
    )
    if needs_build:
        try:
            subprocess.run(
                [
                    "clang++",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    "-std=c++20",
                    "-pthread",
                    str(_SRC_PATH),
                    "-o",
                    str(_LIB_PATH),
                ],
                check=True,
                capture_output=True,
            )
        except Exception:
            return None
    return _LIB_PATH if _LIB_PATH.exists() else None


class QnowNative:
    """Loaded `qnow/_native.dylib` bindings."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib

        lib.qnow_pool_create.argtypes = [ctypes.c_int]
        lib.qnow_pool_create.restype = ctypes.c_void_p

        lib.qnow_pool_destroy.argtypes = [ctypes.c_void_p]
        lib.qnow_pool_destroy.restype = None

        lib.qnow_preadv_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.qnow_preadv_batch.restype = ctypes.c_int

        lib.qnow_copy_blob_to_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
        ]
        lib.qnow_copy_blob_to_slot.restype = ctypes.c_int

        lib.qnow_select_victim_learned.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.qnow_select_victim_learned.restype = ctypes.c_int

    def pool_create(self, num_threads: int) -> int:
        return int(self._lib.qnow_pool_create(int(num_threads)))

    def pool_destroy(self, pool_ptr: int) -> None:
        if pool_ptr:
            self._lib.qnow_pool_destroy(ctypes.c_void_p(pool_ptr))

    def preadv_batch(
        self,
        pool_ptr: int,
        fd: int,
        base_ptrs_arr: ctypes.Array,
        tensor_bytes_arr: ctypes.Array,
        expert_bytes: int,
        expert_ids: list[int],
        slot_indices: list[int],
    ) -> None:
        m = len(expert_ids)
        if m == 0:
            return
        eids_c = (ctypes.c_int32 * m)(*expert_ids)
        slots_c = (ctypes.c_int32 * m)(*slot_indices)
        rc = self._lib.qnow_preadv_batch(
            ctypes.c_void_p(pool_ptr),
            int(fd),
            len(base_ptrs_arr),
            base_ptrs_arr,
            tensor_bytes_arr,
            int(expert_bytes),
            m,
            eids_c,
            slots_c,
        )
        if rc != 0:
            raise OSError(-rc, f"qnow_preadv_batch failed (errno={-rc}, fd={fd}, m={m})")

    def copy_blob_to_slot(
        self,
        blob_or_ptr: bytes | int,
        base_ptrs_arr: ctypes.Array,
        tensor_offsets_arr: ctypes.Array,
        tensor_bytes_arr: ctypes.Array,
        slot_idx: int,
    ) -> None:
        src = (
            ctypes.c_void_p(blob_or_ptr)
            if isinstance(blob_or_ptr, int)
            else ctypes.c_char_p(blob_or_ptr)
        )
        rc = self._lib.qnow_copy_blob_to_slot(
            src,
            len(base_ptrs_arr),
            base_ptrs_arr,
            tensor_offsets_arr,
            tensor_bytes_arr,
            int(slot_idx),
        )
        if rc != 0:
            raise OSError(-rc, f"qnow_copy_blob_to_slot failed (rc={rc})")

    def select_victim_learned(
        self,
        resident: np.ndarray,
        scores: np.ndarray,
        last_t: np.ndarray,
        p_ctx: np.ndarray | None,
        pinned_mask: np.ndarray,
        clock_val: int,
        decay_lambda: float,
        w_ctx: float,
    ) -> int:
        p_ctx_ptr = int(p_ctx.ctypes.data) if p_ctx is not None else 0
        return int(
            self._lib.qnow_select_victim_learned(
                int(resident.shape[0]),
                int(resident.ctypes.data),
                int(scores.ctypes.data),
                int(last_t.ctypes.data),
                p_ctx_ptr,
                int(pinned_mask.ctypes.data),
                int(clock_val),
                float(decay_lambda),
                float(w_ctx),
            )
        )


_NATIVE_INSTANCE: QnowNative | None = None
_NATIVE_CHECKED: bool = False


def get_native() -> QnowNative | None:
    """Return the loaded `QnowNative` singleton, compiling on first use if needed."""
    global _NATIVE_INSTANCE, _NATIVE_CHECKED
    if not _NATIVE_CHECKED:
        _NATIVE_CHECKED = True
        lib_path = _ensure_built()
        if lib_path is not None:
            try:
                _NATIVE_INSTANCE = QnowNative(ctypes.CDLL(str(lib_path)))
            except Exception:
                _NATIVE_INSTANCE = None
    return _NATIVE_INSTANCE
