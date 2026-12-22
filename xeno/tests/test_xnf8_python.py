"""Python tests for XNF8 lossless FP8 E4M3 + UE8M0 codec."""
import os
import random
import struct
from pathlib import Path

import xnf8


def _make_engram_rows(rows: int, seed: int = 42) -> bytes:
    rng = random.Random(seed)
    out = bytearray()
    for _ in range(rows):
        for _ in range(256):
            u = rng.randrange(100)
            exp4 = 7 if u < 45 else 6 if u < 70 else 5 if u < 85 else rng.randrange(16)
            sign = rng.randrange(2) << 7
            mant = rng.randrange(8)
            out.append(sign | (exp4 << 3) | mant)
        for _ in range(8):
            out.append(120 if rng.randrange(100) < 76 else 119)
    return bytes(out)


def test_xnf8_group_roundtrip_and_shrink():
    raw = _make_engram_rows(64)
    pkt = xnf8.compress_group(raw, 64, crc32c=True)
    assert len(pkt) < len(raw) * 0.85
    assert xnf8.decompress_group(pkt, 64) == raw


def test_xnf8_adversarial_random_non_expansion():
    rng = random.Random(7)
    raw = bytes(rng.randrange(256) for _ in range(64 * xnf8.XNF8_ROW_BYTES))
    pkt = xnf8.compress_group(raw, 64, crc32c=True)
    assert len(pkt) <= len(raw) + 16
    assert xnf8.decompress_group(pkt, 64) == raw


def test_xnf8_container_pack_verify(tmp_path: Path):
    rows = 150
    raw = _make_engram_rows(rows, seed=99)
    bin_path = tmp_path / "engram-l1-r0of2.bin"
    xnf8_path = tmp_path / "engram-l1-r0of2.xnf8"
    hdr = struct.pack("<6Q", 0x31344E4531565344, 1, 0, rows, rows, xnf8.XNF8_ROW_BYTES)
    bin_path.write_bytes(hdr + b"\x00" * (4096 - len(hdr)) + raw)
    raw_b, out_b = xnf8.pack_engram_bin(bin_path, xnf8_path, group_rows=64, threads=2, verify=True)
    assert raw_b == os.path.getsize(bin_path)
    assert out_b == os.path.getsize(xnf8_path)
    assert out_b < raw_b
    checked, bad = xnf8.verify_engram_pair(bin_path, xnf8_path)
    assert checked == rows and bad == 0
