"""Native 4-bit GGUF v3 exporter & C++ (`llama.cpp`) AVX2 inference runtime for IKE.

Runs any `.ike` sovereign model (or pre-quantized `.gguf` 4B/8B/MoE checkpoint) at full
C++ SIMD/AVX2 speed on older multi-core CPUs (4c/8t, 16 GB RAM) while preserving IKE's
exact controller, constitutional axioms, persistent memory, and ZAYA bridge on top.

Zero mandatory third-party dependencies for exporting & quantizing `.ike` -> `.gguf`:
- Pure-Python GGUF v3 binary writer/reader (`GGUFWriter`, `read_gguf_header`).
- Pure-Python (with automatic NumPy acceleration if present) `Q4_0` (4-bit), `Q8_0` (8-bit),
  and `F16` quantizers + optional `llama-quantize` handoff for `Q4_K_M`.
- Standard `llama.cpp` Control Vector GGUF writer (`export_control_vector_gguf`).
- Drop-in `LlamaCppRuntime` matching `FatherSonRuntime` (`ask`, `stream`, `live`) using
  `llama-cpp-python` in-process OR `llama-server` / `llama-cli` binaries.

CLI:
    python -m ancestor.gguf_backend export --ike model.ike --out model.gguf --quant q4_0
    python -m ancestor.gguf_backend inspect --gguf model.gguf
"""
from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterator
import urllib.error
import urllib.request
import zlib

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None

IKE_MAGIC = b"IKE\x00MODL"
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# GGUF metadata value type IDs (exact ggml/llama.cpp enum)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor quantization type IDs (exact ggml_type enum)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

GGML_TYPE_NAMES = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_BF16: "BF16",
}

# GPT-2 byte-to-unicode table (used by Qwen/Llama GGUF BPE tokenizers)
def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENCODER = _bytes_to_unicode()


def detect_physical_cores() -> int:
    """Estimate physical CPU cores (4 on a 4c/8t CPU) without external packages."""
    try:
        if Path("/proc/cpuinfo").is_file():
            physical_ids: set[tuple[str, str]] = set()
            phys = ""
            core = ""
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    if phys or core:
                        physical_ids.add((phys, core))
                    phys = core = ""
                elif line.startswith("physical id"):
                    phys = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":", 1)[1].strip()
            if phys or core:
                physical_ids.add((phys, core))
            if physical_ids:
                return max(1, len(physical_ids))
    except OSError:
        pass
    logical = os.cpu_count() or 2
    return max(1, logical // 2) if logical >= 4 else max(1, logical)


# ---------------------------------------------------------------------------
# Pure-Python (+ NumPy accelerated) FP16 / BF16 / Q4_0 / Q8_0 conversions
# ---------------------------------------------------------------------------

def _f32_to_f16_bytes(vals: list[float] | array) -> bytes:
    if _np is not None:
        return _np.asarray(vals, dtype=_np.float32).astype(_np.float16).tobytes()
    out = bytearray(len(vals) * 2)
    pack_into = struct.pack_into
    for i, v in enumerate(vals):
        # Clamp to FP16 finite range to prevent struct.error OverflowError
        if v > 65504.0:
            v = 65504.0
        elif v < -65504.0:
            v = -65504.0
        pack_into("<e", out, i * 2, v)
    return bytes(out)


def _raw_ike_bytes_to_f32(raw: bytes, dtype_str: str) -> array:
    """Decode raw `.ike` tensor bytes (F32, F16, BF16) into a float32 array."""
    dt = dtype_str.upper()
    if dt == "F32":
        arr = array("f")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr
    if _np is not None:
        if dt == "F16":
            f32 = _np.frombuffer(raw, dtype="<f2").astype("<f4")
            arr = array("f")
            arr.frombytes(f32.tobytes())
            return arr
        if dt == "BF16":
            u16 = _np.frombuffer(raw, dtype="<u2").astype("<u4")
            f32 = (u16 << 16).view("<f4")
            arr = array("f")
            arr.frombytes(f32.tobytes())
            return arr
    if dt == "F16":
        n = len(raw) // 2
        vals = struct.unpack(f"<{n}e", raw)
        return array("f", vals)
    if dt == "BF16":
        n = len(raw) // 2
        u16s = struct.unpack(f"<{n}H", raw)
        u32s = struct.pack(f"<{n}I", *(u << 16 for u in u16s))
        arr = array("f")
        arr.frombytes(u32s)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr
    raise ValueError(f"Unsupported .ike tensor dtype for conversion: {dtype_str}")


def _f32_to_raw_ike_bytes(vals: array | list[float], dtype_str: str) -> bytes:
    """Encode float32 values back to raw `.ike` tensor bytes (F32, F16, BF16)."""
    dt = dtype_str.upper()
    arr = vals if isinstance(vals, array) and vals.typecode == "f" else array("f", vals)
    if dt == "F32":
        if sys.byteorder != "little":
            out = array("f", arr)
            out.byteswap()
            return out.tobytes()
        return arr.tobytes()
    if dt == "F16":
        return _f32_to_f16_bytes(arr)
    if dt == "BF16":
        raw_f32 = arr.tobytes()
        if _np is not None:
            u32 = _np.frombuffer(raw_f32, dtype="<u4")
            # Round-to-nearest-even to BF16
            rounding = _np.uint32(0x7FFF) + ((u32 >> _np.uint32(16)) & _np.uint32(1))
            return ((u32 + rounding) >> _np.uint32(16)).astype("<u2").tobytes()
        n = len(arr)
        u32s = struct.unpack(f"<{n}I", raw_f32)
        u16s = [((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF for u in u32s]
        return struct.pack(f"<{n}H", *u16s)
    raise ValueError(f"Unsupported target .ike dtype: {dtype_str}")


def quantize_f32_to_q8_0(vals: array | list[float]) -> bytes:
    """Quantize float32 values (len % 32 == 0) into exact GGML `block_q8_0` bytes (34B / 32 weights)."""
    n = len(vals)
    if n % 32 != 0:
        raise ValueError(f"Q8_0 requires length divisible by 32, got {n}")
    n_blocks = n // 32
    if _np is not None:
        x = _np.asarray(vals, dtype=_np.float32).reshape(n_blocks, 32)
        amax = _np.max(_np.abs(x), axis=1)
        d = (amax / 127.0).astype(_np.float32)
        inv_d = _np.where(d != 0.0, 1.0 / d, 0.0)
        q = _np.clip(_np.rint(x * inv_d[:, None]), -127, 127).astype(_np.int8)
        d_f16 = d.astype("<f2").view(_np.uint8).reshape(n_blocks, 2)
        q_u8 = q.view(_np.uint8).reshape(n_blocks, 32)
        return _np.concatenate([d_f16, q_u8], axis=1).tobytes()

    out = bytearray(n_blocks * 34)
    pack_into = struct.pack_into
    for b in range(n_blocks):
        base = b * 32
        chunk = vals[base : base + 32]
        amax = max(abs(v) for v in chunk)
        d = amax / 127.0
        inv_d = (1.0 / d) if d > 0.0 else 0.0
        off = b * 34
        pack_into("<e", out, off, d)
        qs = [max(-127, min(127, int(round(v * inv_d)))) for v in chunk]
        pack_into("<32b", out, off + 2, *qs)
    return bytes(out)


def dequantize_q8_0(raw: bytes) -> array:
    """Dequantize GGML `block_q8_0` bytes back to float32 array."""
    if len(raw) % 34 != 0:
        raise ValueError(f"Invalid Q8_0 byte length: {len(raw)}")
    n_blocks = len(raw) // 34
    out = array("f")
    for b in range(n_blocks):
        off = b * 34
        (d,) = struct.unpack_from("<e", raw, off)
        qs = struct.unpack_from("<32b", raw, off + 2)
        out.extend(q * d for q in qs)
    return out


def quantize_f32_to_q4_0(vals: array | list[float]) -> bytes:
    """Quantize float32 values (len % 32 == 0) into exact GGML `block_q4_0` bytes (18B / 32 weights).

    Exact ggml-common.h layout:
    - 2-byte FP16 scale `d` (signed max-abs / -8.0)
    - 16 packed bytes where byte `j` (0..15) holds:
        low nibble  = quantized element `j` (range 0..15, centered at 8)
        high nibble = quantized element `j + 16`
    """
    n = len(vals)
    if n % 32 != 0:
        raise ValueError(f"Q4_0 requires length divisible by 32, got {n}")
    n_blocks = n // 32
    if _np is not None:
        x = _np.asarray(vals, dtype=_np.float32).reshape(n_blocks, 32)
        idx = _np.argmax(_np.abs(x), axis=1)
        max_signed = x[_np.arange(n_blocks), idx]
        d = (max_signed / -8.0).astype(_np.float32)
        inv_d = _np.where(d != 0.0, 1.0 / d, 0.0)
        q = _np.clip(_np.floor(x * inv_d[:, None] + 8.5).astype(_np.int32), 0, 15).astype(_np.uint8)
        packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
        d_f16 = d.astype("<f2").view(_np.uint8).reshape(n_blocks, 2)
        return _np.concatenate([d_f16, packed], axis=1).tobytes()

    out = bytearray(n_blocks * 18)
    pack_into = struct.pack_into
    for b in range(n_blocks):
        base = b * 32
        chunk = vals[base : base + 32]
        max_signed = 0.0
        amax = 0.0
        for v in chunk:
            av = abs(v)
            if av > amax:
                amax = av
                max_signed = v
        d = max_signed / -8.0
        inv_d = (1.0 / d) if d != 0.0 else 0.0
        off = b * 18
        pack_into("<e", out, off, d)
        for j in range(16):
            q0 = int(math.floor(chunk[j] * inv_d + 8.5))
            q1 = int(math.floor(chunk[j + 16] * inv_d + 8.5))
            q0 = 0 if q0 < 0 else (15 if q0 > 15 else q0)
            q1 = 0 if q1 < 0 else (15 if q1 > 15 else q1)
            out[off + 2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
    return bytes(out)


def dequantize_q4_0(raw: bytes) -> array:
    """Dequantize GGML `block_q4_0` bytes back to float32 array."""
    if len(raw) % 18 != 0:
        raise ValueError(f"Invalid Q4_0 byte length: {len(raw)}")
    n_blocks = len(raw) // 18
    out = array("f")
    for b in range(n_blocks):
        off = b * 18
        (d,) = struct.unpack_from("<e", raw, off)
        lo = [((raw[off + 2 + j] & 0x0F) - 8) * d for j in range(16)]
        hi = [(((raw[off + 2 + j] >> 4) & 0x0F) - 8) * d for j in range(16)]
        out.extend(lo)
        out.extend(hi)
    return out


# ---------------------------------------------------------------------------
# Pure-Python GGUF v3 Binary Writer & Reader
# ---------------------------------------------------------------------------

def _pack_gguf_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_gguf_value(vtype: int, value: Any) -> bytes:
    if vtype == GGUF_TYPE_UINT8:
        return struct.pack("<B", int(value))
    if vtype == GGUF_TYPE_INT8:
        return struct.pack("<b", int(value))
    if vtype == GGUF_TYPE_UINT16:
        return struct.pack("<H", int(value))
    if vtype == GGUF_TYPE_INT16:
        return struct.pack("<h", int(value))
    if vtype == GGUF_TYPE_UINT32:
        return struct.pack("<I", int(value))
    if vtype == GGUF_TYPE_INT32:
        return struct.pack("<i", int(value))
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.pack("<f", float(value))
    if vtype == GGUF_TYPE_BOOL:
        return struct.pack("<B", 1 if value else 0)
    if vtype == GGUF_TYPE_STRING:
        return _pack_gguf_string(str(value))
    if vtype == GGUF_TYPE_UINT64:
        return struct.pack("<Q", int(value))
    if vtype == GGUF_TYPE_INT64:
        return struct.pack("<q", int(value))
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.pack("<d", float(value))
    raise ValueError(f"Unsupported GGUF scalar value type: {vtype}")


class GGUFWriter:
    """Standards-compliant pure-Python GGUF v3 binary writer (32-byte aligned)."""

    def __init__(self, alignment: int = GGUF_ALIGNMENT):
        self.alignment = int(alignment)
        self._kv: list[tuple[str, int, Any, int | None]] = []
        self._tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_uint32(self, key: str, value: int) -> None:
        self._kv.append((key, GGUF_TYPE_UINT32, int(value), None))

    def add_int32(self, key: str, value: int) -> None:
        self._kv.append((key, GGUF_TYPE_INT32, int(value), None))

    def add_float32(self, key: str, value: float) -> None:
        self._kv.append((key, GGUF_TYPE_FLOAT32, float(value), None))

    def add_bool(self, key: str, value: bool) -> None:
        self._kv.append((key, GGUF_TYPE_BOOL, bool(value), None))

    def add_string(self, key: str, value: str) -> None:
        self._kv.append((key, GGUF_TYPE_STRING, str(value), None))

    def add_array(self, key: str, elem_type: int, values: list[Any]) -> None:
        self._kv.append((key, GGUF_TYPE_ARRAY, list(values), elem_type))

    def add_tensor(
        self,
        name: str,
        shape_row_major: tuple[int, ...],
        ggml_type: int,
        raw_bytes: bytes,
    ) -> None:
        """Register a tensor using PyTorch/NumPy row-major shape `(out, in)`.

        Automatically writes reversed GGML dimensions `[ne0=in, ne1=out]` per the GGUF v3 spec.
        """
        self._tensors.append((name, tuple(int(d) for d in shape_row_major), int(ggml_type), raw_bytes))

    def write(self, out_path: str | Path) -> dict[str, Any]:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        align = self.alignment

        # Compute aligned data offsets for each tensor
        offsets: list[int] = []
        cursor = 0
        for _name, _shape, _ttype, data in self._tensors:
            rem = cursor % align
            if rem:
                cursor += align - rem
            offsets.append(cursor)
            cursor += len(data)

        with dest.open("wb") as fh:
            # 1. Header: magic + version + n_tensors + n_kv
            fh.write(GGUF_MAGIC)
            fh.write(struct.pack("<IQQ", GGUF_VERSION, len(self._tensors), len(self._kv)))

            # 2. Metadata KV pairs
            for key, vtype, val, elem_type in self._kv:
                fh.write(_pack_gguf_string(key))
                fh.write(struct.pack("<I", vtype))
                if vtype == GGUF_TYPE_ARRAY:
                    assert elem_type is not None
                    fh.write(struct.pack("<IQ", elem_type, len(val)))
                    for item in val:
                        fh.write(_pack_gguf_value(elem_type, item))
                else:
                    fh.write(_pack_gguf_value(vtype, val))

            # 3. Tensor info table
            for (name, shape_rm, ttype, _data), off in zip(self._tensors, offsets):
                fh.write(_pack_gguf_string(name))
                ggml_dims = tuple(reversed(shape_rm))
                fh.write(struct.pack("<I", len(ggml_dims)))
                for d in ggml_dims:
                    fh.write(struct.pack("<Q", d))
                fh.write(struct.pack("<IQ", ttype, off))

            # 4. Pad to alignment boundary before tensor data blob
            pos = fh.tell()
            rem = pos % align
            if rem:
                fh.write(b"\x00" * (align - rem))
            data_start = fh.tell()

            # 5. Tensor payloads with per-tensor alignment padding
            for (_name, _shape, _ttype, data), off in zip(self._tensors, offsets):
                cur_rel = fh.tell() - data_start
                if off > cur_rel:
                    fh.write(b"\x00" * (off - cur_rel))
                fh.write(data)

            total_bytes = fh.tell()

        return {
            "path": str(dest),
            "version": GGUF_VERSION,
            "tensors": len(self._tensors),
            "kv_pairs": len(self._kv),
            "bytes": total_bytes,
        }


def _read_gguf_string(fh) -> str:
    (n,) = struct.unpack("<Q", fh.read(8))
    return fh.read(n).decode("utf-8", "replace")


def _read_gguf_scalar(fh, vtype: int) -> Any:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack("<B", fh.read(1))[0]
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack("<b", fh.read(1))[0]
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack("<H", fh.read(2))[0]
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack("<h", fh.read(2))[0]
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack("<I", fh.read(4))[0]
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", fh.read(4))[0]
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", fh.read(4))[0]
    if vtype == GGUF_TYPE_BOOL:
        return bool(struct.unpack("<B", fh.read(1))[0])
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_string(fh)
    if vtype == GGUF_TYPE_UINT64:
        return struct.unpack("<Q", fh.read(8))[0]
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack("<q", fh.read(8))[0]
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", fh.read(8))[0]
    raise ValueError(f"Unsupported GGUF scalar type id: {vtype}")


def read_gguf_header(gguf_path: str | Path) -> dict[str, Any]:
    """Parse a GGUF v3 file's header, metadata KV map, and tensor directory."""
    fpath = Path(gguf_path)
    with fpath.open("rb") as fh:
        magic = fh.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {fpath}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_string(fh)
            (vtype,) = struct.unpack("<I", fh.read(4))
            if vtype == GGUF_TYPE_ARRAY:
                elem_type, count = struct.unpack("<IQ", fh.read(12))
                metadata[key] = [_read_gguf_scalar(fh, elem_type) for _ in range(count)]
            else:
                metadata[key] = _read_gguf_scalar(fh, vtype)
        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(n_tensors):
            tname = _read_gguf_string(fh)
            (n_dims,) = struct.unpack("<I", fh.read(4))
            ggml_dims = [struct.unpack("<Q", fh.read(8))[0] for _ in range(n_dims)]
            ttype, offset = struct.unpack("<IQ", fh.read(12))
            tensors[tname] = {
                "ggml_dims": ggml_dims,
                "shape_row_major": list(reversed(ggml_dims)),
                "type_id": ttype,
                "type_name": GGML_TYPE_NAMES.get(ttype, str(ttype)),
                "offset": offset,
            }
        align = int(metadata.get("general.alignment", GGUF_ALIGNMENT))
        pos = fh.tell()
        rem = pos % align
        data_start = pos + (align - rem if rem else 0)
    return {
        "version": version,
        "metadata": metadata,
        "tensors": tensors,
        "data_start": data_start,
        "bytes": fpath.stat().st_size,
    }


# ---------------------------------------------------------------------------
# Pure-Python `.ike` (v1 & v2) Binary Reader / Writer Helpers
# ---------------------------------------------------------------------------

_V2_IKE_TO_CANONICAL_TOP = {
    "tok_emb": "model.embed_tokens.weight",
    "final_norm": "model.norm.weight",
    "out_head": "lm_head.weight",
}
_V2_IKE_TO_CANONICAL_LAYER = {
    "norm_a": "input_layernorm.weight",
    "norm_f": "post_attention_layernorm.weight",
    "attn.qkv.w": "self_attn.qkv_proj.weight",
    "attn.qkv.b": "self_attn.qkv_proj.bias",
    "attn.out.w": "self_attn.out_proj.weight",
    "attn.out.b": "self_attn.out_proj.bias",
    "attn.qn": "self_attn.q_norm.weight",
    "attn.kn": "self_attn.k_norm.weight",
    "ffn.gate_up": "mlp.gate_up_proj.weight",
    "ffn.down": "mlp.down_proj.weight",
}


def canonicalize_ike_key(disk_name: str) -> str:
    if disk_name in _V2_IKE_TO_CANONICAL_TOP:
        return _V2_IKE_TO_CANONICAL_TOP[disk_name]
    if disk_name.startswith("blk."):
        rest = disk_name[4:]
        idx, _, sub = rest.partition(".")
        if sub in _V2_IKE_TO_CANONICAL_LAYER:
            return f"model.layers.{idx}.{_V2_IKE_TO_CANONICAL_LAYER[sub]}"
    return disk_name


def read_ike_archive(ike_path: str | Path, *, verify_sha256: bool = True) -> dict[str, Any]:
    """Read an `.ike` v1/v2 binary archive completely without requiring PyTorch."""
    fpath = Path(ike_path)
    with fpath.open("rb") as fh:
        if fh.read(len(IKE_MAGIC)) != IKE_MAGIC:
            raise ValueError(f"Not a valid .ike binary: {fpath}")
        ver, header_len = struct.unpack("<IQ", fh.read(12))
        if ver not in (1, 2):
            raise ValueError(f"Unsupported .ike version: {ver}")
        header = json.loads(fh.read(header_len).decode("utf-8"))
        payload_base = len(IKE_MAGIC) + 12 + header_len

        if verify_sha256:
            expected = str(header.get("payload_sha256", ""))
            h = sha256()
            fh.seek(payload_base)
            while True:
                chunk = fh.read(4 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
            if expected and h.hexdigest() != expected:
                raise ValueError(f".ike SHA-256 mismatch: expected {expected}, got {h.hexdigest()}")

        tok_meta = header["tokenizer"]
        fh.seek(payload_base + int(tok_meta["offset"]))
        tok_blob = fh.read(int(tok_meta["nbytes"]))
        tok_json_bytes = zlib.decompress(tok_blob)

        tensors: dict[str, dict[str, Any]] = {}
        for disk_name, meta in header["tensors"].items():
            fh.seek(payload_base + int(meta["offset"]))
            raw = fh.read(int(meta["nbytes"]))
            tensors[disk_name] = {
                "dtype": str(meta["dtype"]),
                "shape": [int(d) for d in meta["shape"]],
                "raw": raw,
            }

    return {
        "version": ver,
        "header": header,
        "config": dict(header["config"]),
        "tok_meta": dict(tok_meta),
        "tok_blob": tok_blob,
        "tok_json_bytes": tok_json_bytes,
        "tensors": tensors,
    }


def write_ike_archive(
    out_path: str | Path,
    *,
    version: int,
    config: dict[str, Any],
    tok_meta: dict[str, Any],
    tok_blob: bytes,
    tensors: dict[str, dict[str, Any]],
    lineage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a SHA-256-verified `.ike` v1/v2 binary archive cleanly without requiring PyTorch."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fmt_name = "ike-sovereign-v2" if int(version) == 2 else "ike-sovereign-v1"

    cursor = len(tok_blob)
    payload_hasher = sha256()
    payload_hasher.update(tok_blob)
    tensor_meta: dict[str, dict[str, Any]] = {}
    ordered_raws: list[bytes] = []

    for disk_name, tinfo in tensors.items():
        raw = tinfo["raw"]
        payload_hasher.update(raw)
        tensor_meta[disk_name] = {
            "dtype": str(tinfo["dtype"]),
            "shape": [int(d) for d in tinfo["shape"]],
            "offset": cursor,
            "nbytes": len(raw),
        }
        ordered_raws.append(raw)
        cursor += len(raw)

    new_tok_meta = dict(tok_meta)
    new_tok_meta["offset"] = 0
    new_tok_meta["nbytes"] = len(tok_blob)

    header = {
        "format": fmt_name,
        "owner": "Tomey General Company, LLC",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": dict(config),
        "tokenizer": new_tok_meta,
        "tensors": tensor_meta,
        "payload_sha256": payload_hasher.hexdigest(),
        "lineage": dict(lineage or {}),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    with dest.open("wb") as fh:
        fh.write(IKE_MAGIC)
        fh.write(struct.pack("<IQ", int(version), len(header_bytes)))
        fh.write(header_bytes)
        fh.write(tok_blob)
        for raw in ordered_raws:
            fh.write(raw)
        total_bytes = fh.tell()

    return {
        "path": str(dest),
        "format": fmt_name,
        "tensors": len(tensor_meta),
        "bytes": total_bytes,
        "payload_sha256": header["payload_sha256"],
    }


def _extract_gguf_tokenizer(tok_meta: dict[str, Any], tok_json_bytes: bytes, vocab_size: int) -> dict[str, Any]:
    """Build GGUF-compatible GPT-2/Qwen BPE vocab, merges, and token types from embedded `.ike` tokenizer."""
    data = json.loads(tok_json_bytes.decode("utf-8"))
    kind = str(tok_meta.get("kind", "legacy-bpe"))

    tokens: list[str] = []
    token_types: list[int] = []
    merges: list[str] = []

    if kind == "ike-byte-bpe-v1":
        # ByteBPE: 0..255 raw bytes -> GPT-2 unicode chars, then merges, then special tokens
        expanded_strs: list[str] = [_BYTE_ENCODER[b] for b in range(256)]
        raw_merges = data.get("merges") or []
        for pair in raw_merges:
            a, b = int(pair[0]), int(pair[1])
            sa, sb = expanded_strs[a], expanded_strs[b]
            merges.append(f"{sa} {sb}")
            expanded_strs.append(sa + sb)
        tokens.extend(expanded_strs)
        token_types.extend([1] * len(expanded_strs))  # NORMAL
        specials = data.get("special_tokens") or []
        for sp in specials:
            tokens.append(str(sp))
            token_types.append(3)  # CONTROL
    else:
        # SovereignTokenizer (standard HF-style tokenizer.json payload)
        model_obj = data.get("model") or {}
        vocab_map = model_obj.get("vocab") or {}
        id_to_tok: dict[int, str] = {int(tid): str(t) for t, tid in vocab_map.items()}
        control_ids: set[int] = set()
        for added in data.get("added_tokens") or []:
            tid = int(added["id"])
            id_to_tok[tid] = str(added["content"])
            if added.get("special"):
                control_ids.add(tid)
        max_id = max(vocab_size, (max(id_to_tok) + 1) if id_to_tok else vocab_size)
        for tid in range(max_id):
            tokens.append(id_to_tok.get(tid, f"<|unused_{tid}|>"))
            token_types.append(3 if tid in control_ids else 1)
        for m in model_obj.get("merges") or []:
            if isinstance(m, (list, tuple)) and len(m) == 2:
                merges.append(f"{m[0]} {m[1]}")
            elif isinstance(m, str):
                merges.append(m)

    # Pad or trim cleanly to match model vocab_size
    while len(tokens) < vocab_size:
        tokens.append(f"<|pad_{len(tokens)}|>")
        token_types.append(3)
    if len(tokens) > vocab_size:
        tokens = tokens[:vocab_size]
        token_types = token_types[:vocab_size]

    return {
        "tokens": tokens,
        "token_types": token_types,
        "merges": merges,
    }


def _encode_tensor_for_gguf(
    name: str,
    shape: list[int],
    f32_vals: array,
    quant: str,
) -> tuple[int, bytes]:
    """Quantize a tensor cleanly for GGUF (1D norms always stay F32; 2D weights quantize)."""
    is_1d = len(shape) == 1 or "norm" in name
    q = quant.lower().strip()
    if is_1d or q == "f32":
        arr = f32_vals
        if sys.byteorder != "little":
            arr = array("f", arr)
            arr.byteswap()
        return GGML_TYPE_F32, arr.tobytes()
    if q == "f16":
        return GGML_TYPE_F16, _f32_to_f16_bytes(f32_vals)
    # 2D quantizable tensor: check inner dimension divisibility by 32
    inner_dim = int(shape[-1])
    if inner_dim % 32 != 0:
        return GGML_TYPE_F16, _f32_to_f16_bytes(f32_vals)
    if q == "q8_0":
        return GGML_TYPE_Q8_0, quantize_f32_to_q8_0(f32_vals)
    if q in ("q4_0", "q4_k_m"):
        return GGML_TYPE_Q4_0, quantize_f32_to_q4_0(f32_vals)
    raise ValueError(f"Unsupported GGUF quantization format: {quant}")


def _slice_rows(f32_vals: array, cols: int, row_start: int, row_end: int) -> array:
    return f32_vals[row_start * cols : row_end * cols]


def export_ike_to_gguf(
    ike_path: str | Path,
    out_path: str | Path,
    *,
    quant: str = "q4_0",
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Export any `.ike` v1/v2 sovereign binary directly into a valid GGUF v3 file.

    Supported `quant` modes:
    - `q4_0`   (built-in pure-Python/NumPy 4-bit block quantization; ~4x smaller than F16)
    - `q8_0`   (built-in pure-Python/NumPy 8-bit block quantization; near-lossless)
    - `f16`    (16-bit float GGUF; ideal input to `llama-quantize`)
    - `f32`    (32-bit float GGUF)
    - `q4_k_m` (exports F16 then runs `llama-quantize ... Q4_K_M` if installed, else built-in `q4_0`)
    """
    q = quant.lower().strip()
    dest = Path(out_path)
    llama_quantize = shutil.which("llama-quantize") or _find_ike_bin("llama-quantize")

    # If user requested Q4_K_M and llama-quantize binary is available, export F16 -> quantize Q4_K_M
    if q == "q4_k_m" and llama_quantize:
        with tempfile.TemporaryDirectory() as td:
            f16_tmp = Path(td) / "ike-f16.gguf"
            export_ike_to_gguf(ike_path, f16_tmp, quant="f16", verify_sha256=verify_sha256)
            dest.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                [str(llama_quantize), str(f16_tmp), str(dest), "Q4_K_M"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and dest.is_file():
                hdr = read_gguf_header(dest)
                return {
                    "path": str(dest),
                    "quant": "Q4_K_M",
                    "via": "llama-quantize",
                    "tensors": len(hdr["tensors"]),
                    "bytes": hdr["bytes"],
                }

    archive = read_ike_archive(ike_path, verify_sha256=verify_sha256)
    cfg = archive["config"]
    use_qk_norm = bool(cfg.get("use_qk_norm", True))
    arch = "qwen3" if use_qk_norm else "llama"

    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim") or (hidden // n_heads))
    vocab_size = int(cfg["vocab_size"])
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    ctx_len = int(cfg.get("max_position_embeddings", 32768))
    bos_id = int(cfg.get("bos_token_id", 0))
    eos_id = int(cfg.get("eos_token_id", 0))

    writer = GGUFWriter()
    writer.add_string("general.architecture", arch)
    writer.add_string("general.name", f"IKE Sovereign ({Path(ike_path).stem})")
    writer.add_string("general.author", "Tomey General Company, LLC")
    writer.add_uint32("general.alignment", GGUF_ALIGNMENT)

    writer.add_uint32(f"{arch}.context_length", ctx_len)
    writer.add_uint32(f"{arch}.embedding_length", hidden)
    writer.add_uint32(f"{arch}.block_count", n_layers)
    writer.add_uint32(f"{arch}.feed_forward_length", inter)
    writer.add_uint32(f"{arch}.attention.head_count", n_heads)
    writer.add_uint32(f"{arch}.attention.head_count_kv", n_kv)
    writer.add_uint32(f"{arch}.attention.key_length", head_dim)
    writer.add_uint32(f"{arch}.attention.value_length", head_dim)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", rms_eps)
    writer.add_float32(f"{arch}.rope.freq_base", rope_theta)
    writer.add_uint32(f"{arch}.vocab_size", vocab_size)

    # Embedded tokenizer metadata
    tok_info = _extract_gguf_tokenizer(archive["tok_meta"], archive["tok_json_bytes"], vocab_size)
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_string("tokenizer.ggml.pre", "qwen2")
    writer.add_array("tokenizer.ggml.tokens", GGUF_TYPE_STRING, tok_info["tokens"])
    writer.add_array("tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_info["token_types"])
    if tok_info["merges"]:
        writer.add_array("tokenizer.ggml.merges", GGUF_TYPE_STRING, tok_info["merges"])
    writer.add_uint32("tokenizer.ggml.bos_token_id", bos_id)
    writer.add_uint32("tokenizer.ggml.eos_token_id", eos_id)
    writer.add_bool("tokenizer.ggml.add_bos_token", False)

    # Canonicalize & map all tensors (unfusing v2 qkv_proj and gate_up_proj cleanly)
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    effective_quant = "q4_0" if q == "q4_k_m" else q

    def _add(gguf_name: str, shape: list[int], vals: array) -> None:
        ttype, encoded = _encode_tensor_for_gguf(gguf_name, shape, vals, effective_quant)
        writer.add_tensor(gguf_name, tuple(shape), ttype, encoded)

    for disk_name, tinfo in archive["tensors"].items():
        cname = canonicalize_ike_key(disk_name)
        shape = list(tinfo["shape"])
        vals = _raw_ike_bytes_to_f32(tinfo["raw"], tinfo["dtype"])

        if cname == "model.embed_tokens.weight":
            _add("token_embd.weight", shape, vals)
        elif cname == "model.norm.weight":
            _add("output_norm.weight", shape, vals)
        elif cname == "lm_head.weight":
            _add("output.weight", shape, vals)
        elif cname.startswith("model.layers."):
            parts = cname.split(".")
            idx = int(parts[2])
            sub = ".".join(parts[3:])
            if sub == "input_layernorm.weight":
                _add(f"blk.{idx}.attn_norm.weight", shape, vals)
            elif sub == "post_attention_layernorm.weight":
                _add(f"blk.{idx}.ffn_norm.weight", shape, vals)
            elif sub == "self_attn.qkv_proj.weight":
                cols = shape[1]
                _add(f"blk.{idx}.attn_q.weight", [q_dim, cols], _slice_rows(vals, cols, 0, q_dim))
                _add(f"blk.{idx}.attn_k.weight", [kv_dim, cols], _slice_rows(vals, cols, q_dim, q_dim + kv_dim))
                _add(f"blk.{idx}.attn_v.weight", [kv_dim, cols], _slice_rows(vals, cols, q_dim + kv_dim, q_dim + 2 * kv_dim))
            elif sub == "self_attn.qkv_proj.bias":
                _add(f"blk.{idx}.attn_q.bias", [q_dim], vals[0:q_dim])
                _add(f"blk.{idx}.attn_k.bias", [kv_dim], vals[q_dim : q_dim + kv_dim])
                _add(f"blk.{idx}.attn_v.bias", [kv_dim], vals[q_dim + kv_dim : q_dim + 2 * kv_dim])
            elif sub == "self_attn.q_proj.weight":
                _add(f"blk.{idx}.attn_q.weight", shape, vals)
            elif sub == "self_attn.k_proj.weight":
                _add(f"blk.{idx}.attn_k.weight", shape, vals)
            elif sub == "self_attn.v_proj.weight":
                _add(f"blk.{idx}.attn_v.weight", shape, vals)
            elif sub in ("self_attn.out_proj.weight", "self_attn.o_proj.weight"):
                _add(f"blk.{idx}.attn_output.weight", shape, vals)
            elif sub in ("self_attn.out_proj.bias", "self_attn.o_proj.bias"):
                _add(f"blk.{idx}.attn_output.bias", shape, vals)
            elif sub == "self_attn.q_norm.weight":
                _add(f"blk.{idx}.attn_q_norm.weight", shape, vals)
            elif sub == "self_attn.k_norm.weight":
                _add(f"blk.{idx}.attn_k_norm.weight", shape, vals)
            elif sub == "mlp.gate_up_proj.weight":
                cols = shape[1]
                half = shape[0] // 2
                _add(f"blk.{idx}.ffn_gate.weight", [half, cols], _slice_rows(vals, cols, 0, half))
                _add(f"blk.{idx}.ffn_up.weight", [half, cols], _slice_rows(vals, cols, half, 2 * half))
            elif sub == "mlp.gate_proj.weight":
                _add(f"blk.{idx}.ffn_gate.weight", shape, vals)
            elif sub == "mlp.up_proj.weight":
                _add(f"blk.{idx}.ffn_up.weight", shape, vals)
            elif sub == "mlp.down_proj.weight":
                _add(f"blk.{idx}.ffn_down.weight", shape, vals)

    info = writer.write(dest)
    info["quant"] = effective_quant.upper()
    info["via"] = "pure-python-gguf"
    info["architecture"] = arch
    return info


def export_control_vector_gguf(
    directions: dict[int, list[float] | array],
    out_path: str | Path,
    *,
    model_hint: str = "qwen3",
    name: str = "ike-steering-vector",
) -> dict[str, Any]:
    """Export per-layer activation steering vectors as a standard `llama.cpp` Control Vector GGUF."""
    writer = GGUFWriter()
    writer.add_string("general.architecture", "controlvector")
    writer.add_string("general.name", name)
    writer.add_string("controlvector.model_hint", model_hint)
    writer.add_int32("controlvector.layer_count", len(directions))
    for layer_idx in sorted(directions):
        vec = array("f", directions[layer_idx])
        if sys.byteorder != "little":
            vec.byteswap()
        writer.add_tensor(f"direction.{int(layer_idx)}", (len(vec),), GGML_TYPE_F32, vec.tobytes())
    info = writer.write(out_path)
    info["layers"] = sorted(int(k) for k in directions)
    return info


# ---------------------------------------------------------------------------
# Drop-In C++ (`llama.cpp`) Runtime Matching `FatherSonRuntime`
# ---------------------------------------------------------------------------

def _find_ike_bin(name: str) -> str | None:
    for d in (Path.home() / ".ike" / "bin", Path("/usr/local/bin"), Path("/opt/llama.cpp/build/bin")):
        cand = d / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def detect_llama_cpp_backend() -> dict[str, Any]:
    """Detect available local C++ AVX2 GGUF execution backends."""
    has_py = False
    try:
        import llama_cpp  # type: ignore  # noqa: F401
        has_py = True
    except ImportError:
        pass
    server_bin = shutil.which("llama-server") or _find_ike_bin("llama-server")
    cli_bin = shutil.which("llama-cli") or _find_ike_bin("llama-cli")
    quant_bin = shutil.which("llama-quantize") or _find_ike_bin("llama-quantize")
    preferred = (
        "llama-cpp-python" if has_py
        else ("llama-server" if server_bin else ("llama-cli" if cli_bin else "none"))
    )
    return {
        "available": preferred != "none",
        "preferred": preferred,
        "llama_cpp_python": has_py,
        "llama_server": server_bin or "",
        "llama_cli": cli_bin or "",
        "llama_quantize": quant_bin or "",
        "physical_cores": detect_physical_cores(),
    }


@dataclass
class GGUFReply:
    text: str
    tokens_generated: int
    elapsed_s: float
    tok_per_sec: float
    backend: str


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LlamaCppRuntime:
    """Drop-in C++ AVX2 GGUF runtime matching `FatherSonRuntime`'s `ask()` / `stream()` interface.

    Prioritizes:
    1. `llama-cpp-python` in-process C++ bindings (fastest startup, zero HTTP hop).
    2. `llama-server` loopback daemon (full KV prefix reuse, native control vectors).
    3. `llama-cli` one-shot subprocess fallback.
    """

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        max_seq_len: int = 4096,
        threads: int = 0,
        control_vector: str | Path | None = None,
        control_vector_scale: float = 1.0,
        mlock: bool = False,
        controller: Any = None,
        inject_runner: Callable[[str, int, float, list[str]], str] | None = None,
    ):
        self.gguf_path = Path(gguf_path).expanduser().resolve()
        self.max_seq_len = int(max_seq_len)
        self.threads = int(threads) if int(threads) > 0 else detect_physical_cores()
        self.control_vector = Path(control_vector).expanduser().resolve() if control_vector else None
        self.control_vector_scale = float(control_vector_scale)
        self.mlock = bool(mlock)
        self.controller = controller
        self._inject_runner = inject_runner
        self._llm: Any = None
        self._server_proc: subprocess.Popen | None = None
        self._server_url: str = ""
        self.backend_name: str = "injected" if inject_runner is not None else "uninitialized"

        if self._inject_runner is None:
            if not self.gguf_path.is_file():
                raise FileNotFoundError(f"GGUF model not found: {self.gguf_path}")
            self._init_backend()

    @classmethod
    def live(
        cls,
        gguf_path: str | Path,
        *,
        max_seq_len: int = 4096,
        threads: int = 0,
        control_vector: str | Path | None = None,
        control_vector_scale: float = 1.0,
        mlock: bool = False,
        home: str | Path | None = None,
    ) -> "LlamaCppRuntime":
        from .live_controller import LiveController
        controller = LiveController.startup(home=home)
        return cls(
            gguf_path,
            max_seq_len=max_seq_len,
            threads=threads,
            control_vector=control_vector,
            control_vector_scale=control_vector_scale,
            mlock=mlock,
            controller=controller,
        )

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str | Path,
        *,
        max_seq_len: int = 4096,
        threads: int = 0,
        control_vector: str | Path | None = None,
        control_vector_scale: float = 1.0,
        mlock: bool = False,
    ) -> "LlamaCppRuntime":
        return cls(
            gguf_path,
            max_seq_len=max_seq_len,
            threads=threads,
            control_vector=control_vector,
            control_vector_scale=control_vector_scale,
            mlock=mlock,
        )

    def _init_backend(self) -> None:
        info = detect_llama_cpp_backend()
        # 1. Prefer llama-cpp-python if available (unless control vector requires llama-server)
        if info["llama_cpp_python"] and self.control_vector is None:
            import llama_cpp  # type: ignore
            self._llm = llama_cpp.Llama(
                model_path=str(self.gguf_path),
                n_ctx=self.max_seq_len,
                n_threads=self.threads,
                n_threads_batch=self.threads,
                use_mlock=self.mlock,
                verbose=False,
            )
            self.backend_name = "llama-cpp-python"
            return

        # 2. Prefer llama-server daemon (fast persistent KV cache + native control vector support)
        if info["llama_server"]:
            port = _pick_free_port()
            cmd = [
                info["llama_server"],
                "-m", str(self.gguf_path),
                "--host", "127.0.0.1",
                "--port", str(port),
                "-c", str(self.max_seq_len),
                "-t", str(self.threads),
                "-tb", str(self.threads),
                "--no-webui",
            ]
            if self.mlock:
                cmd.append("--mlock")
            if self.control_vector is not None and self.control_vector.is_file():
                cmd.extend(["--control-vector-scaled", str(self.control_vector), str(self.control_vector_scale)])
            self._server_proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            self._server_url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                if self._server_proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(self._server_url + "/health", timeout=1.0) as resp:
                        if resp.status == 200:
                            self.backend_name = "llama-server"
                            return
                except Exception:
                    time.sleep(0.25)
            self.close()

        # 3. Fallback to llama-cli binary
        if info["llama_cli"]:
            self._cli_bin = info["llama_cli"]
            self.backend_name = "llama-cli"
            return

        raise RuntimeError(
            "No C++ GGUF runtime found. Install `pip install llama-cpp-python` "
            "or put `llama-server` / `llama-cli` on PATH (or ~/.ike/bin/)."
        )

    def _extract_rail_params(self, rail: Any) -> tuple[int, float, float, float, list[str]]:
        max_toks = int(getattr(rail, "max_new_tokens", 512) or 512)
        temp = float(getattr(rail, "temperature", 0.0) or 0.0)
        top_p = float(getattr(rail, "top_p", 0.90 if temp > 0 else 1.0) or 1.0)
        rep = float(getattr(rail, "repetition_penalty", 1.06) or 1.06)
        stops = list(getattr(rail, "stop_strings", ()) or ())
        return max_toks, temp, top_p, rep, stops

    def _generate_text(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        repeat_penalty: float,
        stop: list[str],
    ) -> tuple[str, int]:
        if self._inject_runner is not None:
            txt = str(self._inject_runner(prompt, max_tokens, temperature, stop) or "")
            return txt, max(1, len(txt.split()))

        if self.backend_name == "llama-cpp-python" and self._llm is not None:
            res = self._llm(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                stop=stop or None,
                echo=False,
            )
            text = str((res.get("choices") or [{}])[0].get("text") or "")
            usage = res.get("usage") or {}
            toks = int(usage.get("completion_tokens") or max(1, len(text.split())))
            return text, toks

        if self.backend_name == "llama-server" and self._server_url:
            payload = json.dumps({
                "prompt": prompt,
                "n_predict": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "repeat_penalty": repeat_penalty,
                "stop": stop,
                "cache_prompt": True,
            }).encode("utf-8")
            req = urllib.request.Request(
                self._server_url + "/completion",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300.0) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
            text = str(data.get("content") or "")
            toks = int(data.get("tokens_predicted") or max(1, len(text.split())))
            return text, toks

        if self.backend_name == "llama-cli":
            cmd = [
                self._cli_bin,
                "-m", str(self.gguf_path),
                "-c", str(self.max_seq_len),
                "-t", str(self.threads),
                "-n", str(max_tokens),
                "--temp", str(temperature),
                "--top-p", str(top_p),
                "--repeat-penalty", str(repeat_penalty),
                "--no-display-prompt",
                "-p", prompt,
            ]
            if self.control_vector is not None and self.control_vector.is_file():
                cmd.extend(["--control-vector-scaled", str(self.control_vector), str(self.control_vector_scale)])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
            text = proc.stdout or ""
            for st in stop:
                if st and st in text:
                    text = text.split(st, 1)[0]
            return text, max(1, len(text.split()))

        raise RuntimeError(f"LlamaCppRuntime backend not ready: {self.backend_name}")

    def ask(self, prompt: str, *, rail: Any = None) -> GGUFReply:
        t0 = time.perf_counter()
        max_toks, temp, top_p, rep, stops = self._extract_rail_params(rail)
        text, toks = self._generate_text(
            prompt,
            max_tokens=max_toks,
            temperature=temp,
            top_p=top_p,
            repeat_penalty=rep,
            stop=stops,
        )
        elapsed = max(1e-6, time.perf_counter() - t0)
        return GGUFReply(
            text=text,
            tokens_generated=toks,
            elapsed_s=round(elapsed, 3),
            tok_per_sec=round(toks / elapsed, 2),
            backend=self.backend_name,
        )

    def stream(
        self,
        prompt: str,
        *,
        rail: Any = None,
        cancelled: Callable[[], bool] | None = None,
        turns: Any = (),
    ) -> tuple[Iterator[str], dict[str, Any]]:
        if self.controller is not None:
            def _draft(reviewed_prompt: str) -> tuple[str, dict[str, Any]]:
                reply = self.ask(reviewed_prompt, rail=rail)
                return reply.text, {
                    "tokens_generated": reply.tokens_generated,
                    "elapsed_s": reply.elapsed_s,
                    "tok_per_sec": reply.tok_per_sec,
                    "backend": self.backend_name,
                }
            return self.controller.review(
                prompt,
                _draft,
                cancelled=cancelled or (lambda: False),
                turns=turns,
            )
        stats: dict[str, Any] = {"backend": self.backend_name, "threads": self.threads}

        def _gen() -> Iterator[str]:
            reply = self.ask(prompt, rail=rail)
            stats.update({
                "tokens_generated": reply.tokens_generated,
                "elapsed_s": reply.elapsed_s,
                "tok_per_sec": reply.tok_per_sec,
            })
            if reply.text:
                yield reply.text

        return _gen(), stats

    def close(self) -> None:
        if self._server_proc is not None:
            try:
                self._server_proc.terminate()
                self._server_proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._server_proc.kill()
                except Exception:
                    pass
            self._server_proc = None

    def __del__(self) -> None:
        self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IKE 4-bit GGUF v3 exporter & C++ AVX2 backend inspector.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export a sovereign .ike binary to GGUF v3 (Q4_0, Q8_0, F16, Q4_K_M)")
    p_exp.add_argument("--ike", required=True, help="Source .ike binary path")
    p_exp.add_argument("--out", required=True, help="Destination .gguf file path")
    p_exp.add_argument("--quant", default="q4_0", choices=["q4_0", "q8_0", "f16", "f32", "q4_k_m"])
    p_exp.add_argument("--no-verify", action="store_true", help="Skip .ike SHA-256 verification")

    p_ins = sub.add_parser("inspect", help="Inspect a GGUF file header and tensors")
    p_ins.add_argument("--gguf", required=True, help="Path to .gguf file")

    sub.add_parser("detect", help="Detect available local C++ GGUF runtimes and physical CPU cores")

    args = parser.parse_args(argv)
    if args.cmd == "export":
        info = export_ike_to_gguf(args.ike, args.out, quant=args.quant, verify_sha256=not args.no_verify)
        print(json.dumps(info, indent=2))
        return 0
    if args.cmd == "inspect":
        hdr = read_gguf_header(args.gguf)
        summary = {
            "version": hdr["version"],
            "bytes": hdr["bytes"],
            "architecture": hdr["metadata"].get("general.architecture"),
            "name": hdr["metadata"].get("general.name"),
            "tensors": len(hdr["tensors"]),
            "sample_tensors": list(hdr["tensors"].keys())[:12],
        }
        print(json.dumps(summary, indent=2))
        return 0
    if args.cmd == "detect":
        print(json.dumps(detect_llama_cpp_backend(), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
