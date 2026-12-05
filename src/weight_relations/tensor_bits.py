"""Byte-preserving helpers for the safetensors scalar SQL representation.

The supported dtypes are byte-aligned core safetensors types. Raw little-endian
scalar bytes remain authoritative; decoded numbers are inspection values only.
In particular, BF16 decoding needs no PyTorch, and no floating-point conversion
is used to preserve or reconstruct a tensor's bytes.
"""
from dataclasses import dataclass
import json
import math
from typing import BinaryIO

import numpy as np


MAX_HEADER_SIZE = 100_000_000
DTYPE_ITEMSIZE = {
    "BOOL": 1,
    "I8": 1, "U8": 1,
    "I16": 2, "U16": 2,
    "I32": 4, "U32": 4,
    "I64": 8, "U64": 8,
    "F16": 2, "BF16": 2, "F32": 4, "F64": 8,
}
_NUMPY_DTYPES = {
    "BOOL": "?",
    "I8": "i1", "U8": "u1",
    "I16": "<i2", "U16": "<u2",
    "I32": "<i4", "U32": "<u4",
    "I64": "<i8", "U64": "<u8",
    "F16": "<f2", "F32": "<f4", "F64": "<f8",
}


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int

    @property
    def n_elements(self) -> int:
        return math.prod(self.shape)

    @property
    def itemsize(self) -> int:
        return DTYPE_ITEMSIZE[self.dtype]


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate safetensors JSON key: {key!r}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-JSON constant in safetensors header: {value}")


def _header_length(prefix: bytes) -> int:
    if len(prefix) != 8:
        raise ValueError("truncated safetensors header length")
    length = int.from_bytes(prefix, "little")
    if not 0 < length <= MAX_HEADER_SIZE:
        raise ValueError("safetensors header length must be between 1 and 100 MB")
    return length


def read_header(handle: BinaryIO) -> bytes:
    """Read the 8-byte length prefix and bounded JSON header at this position.

    The returned bytes include both the prefix and original padding, allowing
    reconstruction of the original container without serializing its JSON.
    """
    prefix = handle.read(8)
    length = _header_length(prefix)
    header = handle.read(length)
    if len(header) != length:
        raise ValueError("truncated safetensors JSON header")
    return prefix + header


def parse_header(header_bytes: bytes, total_size: int) -> tuple[TensorSpec, ...]:
    """Validate a complete header against a container's total byte length.

    Specs are ordered by payload offsets, with zero-length tensors before a
    nonempty tensor at the same starting offset. Offsets are relative to the
    payload, whose complete dense coverage is checked. Scalars use shape ``()``
    and one element; any zero dimension gives an empty tensor.
    """
    if type(total_size) is not int or total_size < 0:
        raise ValueError("safetensors total size must be a nonnegative integer")
    length = _header_length(header_bytes[:8])
    if len(header_bytes) != 8 + length:
        raise ValueError("safetensors header bytes disagree with their length prefix")
    if total_size < len(header_bytes):
        raise ValueError("safetensors container is shorter than its header")
    raw = header_bytes[8:]
    if not raw.startswith(b"{"):
        raise ValueError("safetensors JSON header must begin with '{'")
    try:
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                            parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid UTF-8 JSON safetensors header") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")
    payload_size = total_size - len(header_bytes)
    tensors = []
    for name, entry in header.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or any(not isinstance(value, str) for value in entry.values()):
                raise ValueError("safetensors metadata must map strings to strings")
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"invalid safetensors tensor metadata for {name!r}")
        dtype = entry.get("dtype")
        if not isinstance(dtype, str) or dtype not in DTYPE_ITEMSIZE:
            raise ValueError(f"unsupported safetensors dtype for {name!r}: {dtype!r}; only core byte-aligned dtypes are supported")
        shape = entry.get("shape")
        if not isinstance(shape, list) or any(type(dim) is not int or not 0 <= dim <= 2**64 - 1 for dim in shape):
            raise ValueError(f"invalid safetensors tensor shape for {name!r}")
        offsets = entry.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(offset) is not int for offset in offsets)):
            raise ValueError(f"invalid safetensors data offsets for {name!r}")
        start, end = offsets
        if not 0 <= start <= end <= payload_size:
            raise ValueError(f"safetensors data offsets out of bounds for {name!r}")
        spec = TensorSpec(name, dtype, tuple(shape), start, end)
        if spec.n_elements * spec.itemsize != end - start:
            raise ValueError(f"safetensors tensor byte count does not match dtype and shape for {name!r}")
        tensors.append(spec)
    tensors.sort(key=lambda spec: (spec.data_start, spec.data_end, spec.name))
    cursor = 0
    for spec in tensors:
        if spec.data_start != cursor:
            raise ValueError("safetensors payload must have no overlaps or unindexed gaps")
        cursor = spec.data_end
    if cursor != payload_size:
        raise ValueError("safetensors payload contains unindexed trailing bytes")
    return tuple(tensors)


def numeric_values(dtype: str, raw: bytes) -> list[float | None]:
    """Decode finite inspection values; preserve nonfinite values only as bits.

    All returned numbers use Python float/SQL DOUBLE precision, so large
    integers can be rounded. NaNs and infinities become NULL (``None``).
    Export must use the original scalar bytes, never these approximations.
    """
    if dtype not in DTYPE_ITEMSIZE:
        raise ValueError(f"unsupported safetensors dtype: {dtype!r}")
    if len(raw) % DTYPE_ITEMSIZE[dtype]:
        raise ValueError("scalar bytes are not aligned to their dtype item size")
    with np.errstate(invalid="ignore"):
        if dtype == "BF16":
            bits = np.frombuffer(raw, dtype="<u2").astype("<u4") << 16
            values = bits.view("<f4").astype(np.float64)
        else:
            values = np.frombuffer(raw, dtype=_NUMPY_DTYPES[dtype]).astype(np.float64)
    return [float(value) if np.isfinite(value) else None for value in values]
