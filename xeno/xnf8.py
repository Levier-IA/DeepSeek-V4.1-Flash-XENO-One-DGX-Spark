"""Python ctypes wrapper for XNF8 (XENO-FP8 lossless FP8 E4M3 + UE8M0 codec)."""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

XNF8_OK = 0
XNF8_ROW_BYTES = 264
XNF8_DEFAULT_GROUP = 64
XNF8_FLAG_CRC32C = 1


def _find_library() -> Path:
    root = Path(__file__).resolve().parent
    candidates = [
        Path(os.environ["XENO_XNF8_LIB"]) if os.environ.get("XENO_XNF8_LIB") else None,
        root / "build" / "lib" / "libxeno_fp8.so",
        root / "build" / "lib" / "libxeno_fp8.dylib",
        root / "core" / "libxeno_fp8.so",
    ]
    for p in candidates:
        if p is not None and p.is_file():
            return p
    src_c = root / "core" / "xeno_fp8.c"
    if src_c.is_file():
        out_so = root / "core" / "libxeno_fp8.so"
        cc = os.environ.get("CC", "cc")
        subprocess.run(
            [cc, "-O3", "-std=c99", "-shared", "-fPIC", f"-I{root / 'core'}",
             str(src_c), "-o", str(out_so), "-lpthread"],
            check=True,
        )
        return out_so
    raise FileNotFoundError(
        "libxeno_fp8 shared library not found; build with `cmake -B build && cmake --build build`"
    )


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_find_library()))
    lib.xnf8_max_compressed_size.argtypes = [ctypes.c_uint32]
    lib.xnf8_max_compressed_size.restype = ctypes.c_size_t
    lib.xnf8_compress_group.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32
    ]
    lib.xnf8_compress_group.restype = ctypes.c_int
    lib.xnf8_decompress_group.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.xnf8_decompress_group.restype = ctypes.c_int
    lib.xnf8_pack_engram_bin.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.xnf8_pack_engram_bin.restype = ctypes.c_int
    lib.xnf8_verify_engram_pair.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.xnf8_verify_engram_pair.restype = ctypes.c_int
    return lib


_LIB: ctypes.CDLL | None = None


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def compress_group(raw: bytes, rows: int, crc32c: bool = False) -> bytes:
    """Losslessly compress `rows * 264` bytes of FP8 E4M3 + UE8M0 Engram records."""
    if len(raw) != rows * XNF8_ROW_BYTES:
        raise ValueError(f"Expected {rows * XNF8_ROW_BYTES} bytes, got {len(raw)}")
    lib = _lib()
    cap = lib.xnf8_max_compressed_size(rows)
    dst = ctypes.create_string_buffer(cap)
    n = lib.xnf8_compress_group(raw, rows, dst, cap, XNF8_FLAG_CRC32C if crc32c else 0)
    if n < 0:
        raise RuntimeError(f"xnf8_compress_group failed: {n}")
    return dst.raw[:n]


def decompress_group(pkt: bytes, rows: int) -> bytes:
    """Decompress a single XNF8 group packet back to exact `rows * 264` bytes."""
    lib = _lib()
    out_len = rows * XNF8_ROW_BYTES
    dst = ctypes.create_string_buffer(out_len)
    rc = lib.xnf8_decompress_group(pkt, len(pkt), rows, dst, out_len)
    if rc != XNF8_OK:
        raise RuntimeError(f"xnf8_decompress_group failed: {rc}")
    return dst.raw[:out_len]


def pack_engram_bin(
    in_bin_path: str | Path,
    out_xnf8_path: str | Path,
    group_rows: int = XNF8_DEFAULT_GROUP,
    threads: int = 0,
    verify: bool = True,
) -> tuple[int, int]:
    """Pack a DSV41EN1 `.bin` Engram shard into `.xnf8`; returns `(raw_bytes, xnf8_bytes)`."""
    lib = _lib()
    raw_b = ctypes.c_uint64(0)
    out_b = ctypes.c_uint64(0)
    rc = lib.xnf8_pack_engram_bin(
        os.fsencode(in_bin_path), os.fsencode(out_xnf8_path),
        group_rows, threads, 1 if verify else 0,
        ctypes.byref(raw_b), ctypes.byref(out_b),
    )
    if rc != XNF8_OK:
        raise RuntimeError(f"xnf8_pack_engram_bin failed: {rc}")
    return int(raw_b.value), int(out_b.value)


def verify_engram_pair(in_bin_path: str | Path, xnf8_path: str | Path) -> tuple[int, int]:
    """Verify every row in `xnf8_path` matches `in_bin_path` (`memcmp == 0`)."""
    lib = _lib()
    checked = ctypes.c_uint64(0)
    bad = ctypes.c_uint64(0)
    rc = lib.xnf8_verify_engram_pair(
        os.fsencode(in_bin_path), os.fsencode(xnf8_path),
        ctypes.byref(checked), ctypes.byref(bad),
    )
    if rc != XNF8_OK:
        raise RuntimeError(f"xnf8_verify_engram_pair failed: rc={rc} bad={bad.value}")
    return int(checked.value), int(bad.value)
