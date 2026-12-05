import io
import json
import struct

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from weight_relations.tensor_bits import (
    DTYPE_ITEMSIZE, MAX_HEADER_SIZE, numeric_values, parse_header, read_header,
)


def make_header(value, *, json_bytes=None):
    raw = json.dumps(value, separators=(",", ":")).encode() if json_bytes is None else json_bytes
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw


def tensor(dtype="F32", shape=None, start=0, end=4):
    return {"dtype": dtype, "shape": [1] if shape is None else shape,
            "data_offsets": [start, end]}


def test_library_written_header_handles_scalar_empty_and_multidimensional(tmp_path):
    checkpoint = tmp_path / "mixed.safetensors"
    values = {
        "scalar": np.array(-0., dtype="float64"),
        "empty": np.zeros((2, 0, 7), dtype="int16"),
        "cube": np.arange(24, dtype="uint32").reshape(2, 3, 4),
    }
    save_file(values, str(checkpoint), metadata={"source": "synthetic", "note": "λ"})
    with checkpoint.open("rb") as handle:
        raw = read_header(handle)
    specs = {spec.name: spec for spec in parse_header(raw, checkpoint.stat().st_size)}
    assert specs["scalar"].shape == ()
    assert specs["scalar"].n_elements == 1
    assert specs["scalar"].itemsize == 8
    assert specs["empty"].shape == (2, 0, 7)
    assert specs["empty"].n_elements == 0
    assert specs["cube"].shape == (2, 3, 4)
    assert specs["cube"].n_elements == 24
    assert numeric_values("F64", checkpoint.read_bytes()[len(raw)+specs["scalar"].data_start:len(raw)+specs["scalar"].data_end]) == [-0.]


def test_bf16_bit_patterns_need_no_torch(tmp_path):
    # Includes both signed zeros, infinities, distinct NaN payloads, and a
    # subnormal. Numeric NULLs never replace the original two-byte patterns.
    bits = [0x0000, 0x8000, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7FC1, 0x7F81, 0x0001]
    payload = struct.pack("<" + "H" * len(bits), *bits)
    raw = make_header({"weight": tensor("BF16", [len(bits)], end=len(payload))})
    path = tmp_path / "bf16.safetensors"
    path.write_bytes(raw + payload)
    spec, = parse_header(raw, path.stat().st_size)
    assert spec.dtype == "BF16" and spec.itemsize == 2
    with safe_open(str(path), framework="np") as handle:
        assert handle.get_slice("weight").get_dtype() == "BF16"
    decoded = numeric_values(spec.dtype, payload)
    assert decoded[:4] == [0., -0., 1., -1.]
    assert np.signbit(decoded[1])
    assert decoded[4:8] == [None] * 4
    assert decoded[8] == 2.**-133
    assert path.read_bytes()[len(raw):] == payload


@pytest.mark.parametrize("dtype,raw,expected", [
    ("BOOL", b"\x00\x01", [0., 1.]),
    ("I8", struct.pack("<bb", -128, 127), [-128., 127.]),
    ("U8", bytes([0, 255]), [0., 255.]),
    ("I16", struct.pack("<hh", -32768, 32767), [-32768., 32767.]),
    ("U16", struct.pack("<HH", 0, 65535), [0., 65535.]),
    ("I32", struct.pack("<ii", -2**31, 2**31-1), [float(-2**31), float(2**31-1)]),
    ("U32", struct.pack("<II", 0, 2**32-1), [0., float(2**32-1)]),
    ("I64", struct.pack("<qq", -2**63, 2**63-1), [float(-2**63), float(2**63-1)]),
    ("U64", struct.pack("<QQ", 0, 2**64-1), [0., float(2**64-1)]),
    ("F16", struct.pack("<eee", 1.5, -2., float("inf")), [1.5, -2., None]),
    ("F32", struct.pack("<fff", 1.5, float("nan"), -float("inf")), [1.5, None, None]),
    ("F64", struct.pack("<ddd", 2.**-1074, 1.5, float("nan")), [2.**-1074, 1.5, None]),
])
def test_numeric_inspection_core_dtypes(dtype, raw, expected):
    assert numeric_values(dtype, raw) == expected


@pytest.mark.parametrize("dtype", list(DTYPE_ITEMSIZE))
def test_empty_numeric_values(dtype):
    assert numeric_values(dtype, b"") == []


def test_header_order_and_padding_are_preserved_and_specs_follow_payload():
    raw = make_header({
        "last": tensor("U8", [1], 1, 2),
        "zero_at_end": tensor("F32", [0], 2, 2),
        "first": tensor("U8", [1], 0, 1),
        "zero_at_start": tensor("F32", [0], 0, 0),
        "__metadata__": {"custom": "string"},
    })
    source = io.BytesIO(raw + b"\x01\x02")
    assert read_header(source) == raw
    assert source.read() == b"\x01\x02"
    assert [s.name for s in parse_header(raw, len(raw)+2)] == ["zero_at_start", "first", "last", "zero_at_end"]


def test_empty_container_has_no_tensor_specs():
    raw = make_header({"__metadata__": {"source": "empty"}})
    assert parse_header(raw, len(raw)) == ()


@pytest.mark.parametrize("header,payload_size,match", [
    ({"x": tensor("F4", end=1)}, 1, "unsupported.*dtype"),
    ({"x": tensor("future_dtype")}, 4, "unsupported.*dtype"),
    ({"x": tensor(shape=[True])}, 4, "shape"),
    ({"x": tensor(shape=[-1])}, 4, "shape"),
    ({"x": tensor(shape=[1.0])}, 4, "shape"),
    ({"x": tensor(shape=[2**64])}, 4, "shape"),
    ({"x": {"dtype": "F32", "shape": "1", "data_offsets": [0, 4]}}, 4, "shape"),
    ({"x": tensor(shape=[2])}, 4, "byte count"),
    ({"x": tensor(start=-1, end=3)}, 4, "out of bounds"),
    ({"x": tensor(start=4, end=0)}, 4, "out of bounds"),
    ({"x": tensor(end=8)}, 4, "out of bounds"),
    ({"x": {"dtype": "F32", "shape": [1], "data_offsets": [False, 4]}}, 4, "data offsets"),
    ({"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4, 4]}}, 4, "data offsets"),
    ({"x": tensor(start=4, end=8)}, 8, "gaps"),
    ({"x": tensor(), "y": tensor()}, 4, "overlaps"),
    ({"x": tensor()}, 5, "trailing"),
    ({"__metadata__": {"count": 1}}, 0, "strings to strings"),
    ({"__metadata__": []}, 0, "strings to strings"),
    ({"x": []}, 0, "tensor metadata"),
])
def test_reject_invalid_layouts(header, payload_size, match):
    raw = make_header(header)
    with pytest.raises(ValueError, match=match):
        parse_header(raw, len(raw)+payload_size)


@pytest.mark.parametrize("raw_json,match", [
    (b'{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"x":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}', "duplicate"),
    (b'{"x":{"dtype":"F32","dtype":"F16","shape":[1],"data_offsets":[0,2]}}', "duplicate"),
    (b'{"__metadata__":{"a":"b","a":"c"}}', "duplicate"),
    (b'{"__metadata__":{"x":NaN}}', "non-JSON constant"),
    (b'{"x":', "invalid UTF-8 JSON"),
    (b'{"\xff":1}', "invalid UTF-8 JSON"),
    (b' {}', "begin"),
    (b'[]', "begin"),
])
def test_reject_invalid_json(raw_json, match):
    raw = make_header(None, json_bytes=raw_json)
    with pytest.raises(ValueError, match=match):
        parse_header(raw, len(raw)+2)


@pytest.mark.parametrize("source,match", [
    (b"", "truncated.*length"),
    (b"1234567", "truncated.*length"),
    ((0).to_bytes(8, "little"), "between 1 and 100 MB"),
    ((MAX_HEADER_SIZE+1).to_bytes(8, "little"), "between 1 and 100 MB"),
    ((10).to_bytes(8, "little") + b"{}", "truncated.*JSON"),
])
def test_read_header_rejects_invalid_lengths(source, match):
    with pytest.raises(ValueError, match=match):
        read_header(io.BytesIO(source))


def test_parse_header_checks_prefix_length_and_container_size():
    raw = make_header({})
    with pytest.raises(ValueError, match="length prefix"):
        parse_header(raw+b" ", len(raw)+1)
    with pytest.raises(ValueError, match="shorter"):
        parse_header(raw, len(raw)-1)
    for size in (-1, True, 1.5):
        with pytest.raises(ValueError, match="nonnegative integer"):
            parse_header(raw, size)


def test_numeric_decode_rejects_unknown_dtype_or_misaligned_bytes():
    with pytest.raises(ValueError, match="unsupported"):
        numeric_values("F4", b"\x00")
    with pytest.raises(ValueError, match="aligned"):
        numeric_values("F32", b"\x00\x00\x00")
