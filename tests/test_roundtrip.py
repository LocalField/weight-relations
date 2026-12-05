"""Bit-exact acceptance tests built from an independent safetensors encoder.

The oracle is each original tensor's byte payload, not equality after decoding
to floating point. In particular, NaN payloads and signed zero must survive.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import sys

import pytest
from safetensors import safe_open

from weight_relations.roundtrip import export_checkpoint, import_checkpoint
from weight_relations import roundtrip
from weight_relations.storage import connect_database


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _write_shard(path, tensors, *, metadata=None):
    """Encode the public wire format without the production parser/serializer."""
    header = {"__metadata__": metadata or {"format": "pt", "note": "synthetic β"}}
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [start, len(payload)]}
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    wire = struct.pack("<Q", len(encoded)) + encoded + payload
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wire)
    with safe_open(str(path), framework="np") as handle:
        assert set(handle.keys()) == set(tensors)
        for name, (dtype, shape, _) in tensors.items():
            assert handle.get_slice(name).get_dtype() == dtype
            assert handle.get_slice(name).get_shape() == list(shape)
    return bytes(wire)


def _mixed_tensors():
    return {
        "empty": ("F32", (2, 0, 3), b""),
        "scalar": ("F64", (), struct.pack("<Q", 0x8000000000000000)),
        "bool/cube": ("BOOL", (2, 1, 2), b"\x00\x01\x01\x00"),
        "i8": ("I8", (3,), struct.pack("<3b", -128, 0, 127)),
        "u8": ("U8", (3,), struct.pack("<3B", 0, 1, 255)),
        "i16": ("I16", (3,), struct.pack("<3h", -32768, 0, 32767)),
        "u16": ("U16", (3,), struct.pack("<3H", 0, 32768, 65535)),
        "i32": ("I32", (3,), struct.pack("<3i", -(2**31), 0, 2**31-1)),
        "u32": ("U32", (3,), struct.pack("<3I", 0, 2**31, 2**32-1)),
        "i64": ("I64", (3,), struct.pack("<3q", -(2**63), 0, 2**63-1)),
        "u64": ("U64", (3,), struct.pack("<3Q", 0, 2**63, 2**64-1)),
        "f16": ("F16", (7,), struct.pack("<7H", 0, 0x8000, 0x3C00,
                                         0x7C00, 0xFC00, 0x7E01, 1)),
        "bf16": ("BF16", (2, 4), struct.pack("<8H", 0, 0x8000, 0x3F80, 0xBF80,
                                            0x7F80, 0xFF80, 0x7FC1, 0x7F81)),
        "f32/β": ("F32", (8,), struct.pack("<8I", 0, 0x80000000, 0x3F800000,
                                           0x7F800000, 0xFF800000,
                                           0x7FC01234, 0x7FA01234, 1)),
        "f64": ("F64", (6,), struct.pack("<6Q", 0, 0x8000000000000000,
                                         0x3FF0000000000000, 0x7FF0000000000000,
                                         0x7FF8000000000001, 1)),
    }


def _checkpoint(path, tensors=None, *, sharded=False, config=True):
    path.mkdir()
    tensors = _mixed_tensors() if tensors is None else tensors
    files = {}
    if sharded:
        ordered = list(tensors.items())
        split = len(ordered) // 2
        groups = [("nested/model-00001-of-00002.safetensors", dict(ordered[:split])),
                  ("model-00002-of-00002.safetensors", dict(ordered[split:]))]
        mapping = {}
        for file_name, group in groups:
            files[file_name] = _write_shard(path / file_name, group)
            mapping.update({name: file_name for name in group})
        # Preserve formatting and Unicode exactly, rather than normalizing JSON.
        index = json.dumps({"metadata": {"total_size": sum(len(v[2]) for v in tensors.values())},
                            "weight_map": mapping}, indent=2, ensure_ascii=False).encode() + b"\n"
        (path / "model.safetensors.index.json").write_bytes(index)
        files["model.safetensors.index.json"] = index
    else:
        files["model.safetensors"] = _write_shard(path / "model.safetensors", tensors)
    if config:
        # Translation is independent of the Qwen2-only analysis pipeline.
        raw = b'{  "model_type": "qwen3", "note": "round trip", "x": [1, 2] }\n'
        (path / "config.json").write_bytes(raw)
        files["config.json"] = raw
    return tensors, files


def _assert_exported_files(output, files):
    actual = {str(path.relative_to(output)): path.read_bytes()
              for path in output.rglob("*") if path.is_file()}
    assert actual == files
    assert {name: _sha(raw) for name, raw in actual.items()} == {
        name: _sha(raw) for name, raw in files.items()}


@pytest.mark.parametrize("batch_size", [1, 3, 4096])
def test_bit_exact_mixed_dtype_roundtrip_without_original_source_or_torch(tmp_path, monkeypatch, batch_size):
    source = tmp_path / "source"
    tensors, original = _checkpoint(source)
    db = tmp_path / "checkpoint.sqlite"
    # Import/export must not require Torch just to preserve BF16 bits.
    monkeypatch.setitem(sys.modules, "torch", None)
    imported = import_checkpoint(source, db, "mixed", batch_size=batch_size)
    expected_counts = {"files": 1, "tensors": len(tensors),
                       "elements": sum(math.prod(shape) for _, shape, _ in tensors.values()),
                       "assets": 1}
    assert {key: imported[key] for key in expected_counts} == expected_counts
    assert len(imported["manifest_sha256"]) == 64
    with sqlite3.connect(db) as con:
        for name, (dtype, shape, raw) in tensors.items():
            row = con.execute("""SELECT dtype,shape_json,n_elements,itemsize,nbytes,sha256
                                FROM checkpoint_tensors WHERE model_id=? AND tensor_name=?""",
                              ("mixed", name)).fetchone()
            assert row[0] == dtype
            assert json.loads(row[1]) == list(shape)
            assert row[2] == math.prod(shape)
            assert row[4:] == (len(raw), _sha(raw))
            elements = con.execute("""SELECT element_index,value_bits FROM checkpoint_weights
                                     WHERE model_id=? AND tensor_name=? ORDER BY element_index""",
                                   ("mixed", name)).fetchall()
            assert [index for index, _ in elements] == list(range(math.prod(shape)))
            assert b"".join(bits for _, bits in elements) == raw
            assert all(len(bits) == row[3] for _, bits in elements)
        numeric = con.execute("""SELECT value FROM checkpoint_weights WHERE model_id='mixed'
                                 AND tensor_name='bf16' ORDER BY element_index""").fetchall()
        assert numeric == [(0.0,), (0.0,), (1.0,), (-1.0,), (None,), (None,), (None,), (None,)]
    # A restored checkpoint must be obtainable from SQL alone.
    source.rename(tmp_path / "source-hidden")
    before = db.read_bytes()
    output = tmp_path / "restored"
    exported = export_checkpoint(db, "mixed", output, batch_size=batch_size)
    assert {key: exported[key] for key in expected_counts} == expected_counts
    assert exported["manifest_sha256"] == imported["manifest_sha256"]
    assert db.read_bytes() == before
    _assert_exported_files(output, original)


def test_shards_metadata_header_and_core_assets_roundtrip_exactly(tmp_path):
    source = tmp_path / "source"
    tensors, original = _checkpoint(source, sharded=True)
    # Other model assets are intentionally outside the core checkpoint contract.
    (source / "tokenizer.json").write_bytes(b"not included by this milestone")
    db = tmp_path / "checkpoint.sqlite"
    imported = import_checkpoint(source, db, "sharded", batch_size=3)
    assert imported["files"] == 2
    assert imported["assets"] == 2
    output = tmp_path / "new-parent" / "restored"
    export_checkpoint(db, "sharded", output, batch_size=3)
    _assert_exported_files(output, original)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT count(*) FROM checkpoint_tensors").fetchone() == (len(tensors),)
        for file_name, header in con.execute("SELECT file_name,header_bytes FROM checkpoint_files"):
            assert original[file_name].startswith(header)
            assert len(header) == 8 + struct.unpack("<Q", header[:8])[0]


def test_empty_tensors_and_scalar_shape_do_not_require_weight_rows(tmp_path):
    tensors = {"empty-a": ("BF16", (0,), b""),
               "empty-b": ("F64", (4, 0, 2), b""),
               "scalar": ("I64", (), struct.pack("<q", -7))}
    source = tmp_path / "source"
    _, original = _checkpoint(source, tensors, config=False)
    db = tmp_path / "checkpoint.sqlite"
    summary = import_checkpoint(source, db, "empty-and-scalar", batch_size=1)
    assert summary["elements"] == 1
    assert summary["assets"] == 0
    output = tmp_path / "output"
    export_checkpoint(db, "empty-and-scalar", output, batch_size=1)
    _assert_exported_files(output, original)


def test_distinct_ids_and_analysis_tables_remain_isolated(tmp_path):
    db = tmp_path / "combined.sqlite"
    con = connect_database(db)
    try:
        con.execute("""INSERT INTO models VALUES
                       ('one','qwen2',8,4,2,2,1,'config','checkpoint','0.2.0')""")
        con.execute("INSERT INTO weight_rows VALUES ('one','q',0,'[1.25]','raw_selected_rows')")
        con.commit()
        old_models = con.execute("SELECT * FROM models").fetchall()
        old_rows = con.execute("SELECT * FROM weight_rows").fetchall()
    finally:
        con.close()
    _, first = _checkpoint(tmp_path / "first", {"x": ("U8", (2,), b"\x01\x02")})
    _, second = _checkpoint(tmp_path / "second", {"x": ("U8", (2,), b"\xFE\xFF")})
    import_checkpoint(tmp_path / "first", db, "one")
    import_checkpoint(tmp_path / "second", db, "two")
    export_checkpoint(db, "one", tmp_path / "out-one")
    export_checkpoint(db, "two", tmp_path / "out-two")
    _assert_exported_files(tmp_path / "out-one", first)
    _assert_exported_files(tmp_path / "out-two", second)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT * FROM models").fetchall() == old_models
        assert con.execute("SELECT * FROM weight_rows").fetchall() == old_rows


def test_numeric_inspection_column_does_not_replace_authoritative_bits(tmp_path):
    source = tmp_path / "source"
    _, original = _checkpoint(source)
    db = tmp_path / "checkpoint.sqlite"
    import_checkpoint(source, db, "mixed")
    with sqlite3.connect(db) as con:
        con.execute("UPDATE checkpoint_weights SET value=12345.0 WHERE model_id='mixed'")
    output = tmp_path / "restored"
    export_checkpoint(db, "mixed", output)
    _assert_exported_files(output, original)


@pytest.mark.parametrize("sql,parameters", [
    ("DELETE FROM checkpoint_weights WHERE tensor_name='f32/β' AND element_index=1", ()),
    ("UPDATE checkpoint_weights SET value_bits=? WHERE tensor_name='f32/β' AND element_index=1", (b"\x01\x00\x00\x00",)),
    ("UPDATE checkpoint_weights SET value_bits=? WHERE tensor_name='f32/β' AND element_index=1", (b"\x00",)),
    ("UPDATE checkpoint_weights SET element_index=999 WHERE tensor_name='f32/β' AND element_index=1", ()),
    ("INSERT INTO checkpoint_weights VALUES ('mixed','f32/β',999,?,0.)", (b"\x00\x00\x00\x00",)),
    ("UPDATE checkpoint_tensors SET sha256=? WHERE tensor_name='f32/β'", ("0"*64,)),
    ("UPDATE checkpoint_tensors SET shape_json='[999]' WHERE tensor_name='f32/β'", ()),
    ("DELETE FROM checkpoint_tensors WHERE tensor_name='f32/β'", ()),
    ("UPDATE checkpoint_files SET header_bytes=?", (b"invalid header",)),
    ("DELETE FROM checkpoint_files", ()),
    ("UPDATE checkpoint_assets SET contents=? WHERE file_name='config.json'", (b"changed",)),
    ("DELETE FROM checkpoint_assets", ()),
])
def test_corruption_fails_without_publishing_partial_checkpoint(tmp_path, sql, parameters):
    source = tmp_path / "source"
    _checkpoint(source)
    db = tmp_path / "checkpoint.sqlite"
    import_checkpoint(source, db, "mixed")
    with sqlite3.connect(db) as con:
        con.execute(sql, parameters)
    before = db.read_bytes()
    output = tmp_path / "restored"
    with pytest.raises(ValueError):
        export_checkpoint(db, "mixed", output, batch_size=3)
    assert not output.exists()
    assert db.read_bytes() == before


def test_duplicate_import_and_existing_output_are_not_overwritten(tmp_path):
    source = tmp_path / "source"
    _, original = _checkpoint(source)
    db = tmp_path / "checkpoint.sqlite"
    first = import_checkpoint(source, db, "mixed")
    with pytest.raises(ValueError):
        import_checkpoint(source, db, "mixed")
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_bytes(b"existing work")
    with pytest.raises((ValueError, FileExistsError)):
        export_checkpoint(db, "mixed", output)
    assert sentinel.read_bytes() == b"existing work"
    assert list(output.iterdir()) == [sentinel]
    restored = tmp_path / "new-output"
    assert export_checkpoint(db, "mixed", restored)["manifest_sha256"] == first["manifest_sha256"]
    _assert_exported_files(restored, original)


def test_bad_later_shard_leaves_no_imported_archive_rows(tmp_path):
    source = tmp_path / "source"
    _checkpoint(source, {"one": ("F32", (1,), struct.pack("<f", 1.)),
                         "two": ("F32", (1,), struct.pack("<f", 2.))}, sharded=True)
    last = source / "model-00002-of-00002.safetensors"
    last.write_bytes(last.read_bytes()[:-1])
    db = tmp_path / "checkpoint.sqlite"
    con = connect_database(db)
    con.close()
    with pytest.raises(ValueError):
        import_checkpoint(source, db, "bad", batch_size=1)
    with sqlite3.connect(db) as con:
        tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ("checkpoint_models", "checkpoint_files", "checkpoint_tensors", "checkpoint_weights", "checkpoint_assets"):
            if table in tables:
                assert con.execute(f"SELECT count(*) FROM {table} WHERE model_id='bad'").fetchone() == (0,)


def test_source_changed_after_scalar_insertion_rolls_back_the_whole_import(tmp_path, monkeypatch):
    source = tmp_path / "source"
    _checkpoint(source)
    db = tmp_path / "checkpoint.sqlite"
    original_numeric_values = roundtrip.numeric_values
    calls = 0

    def change_source_during_decode(dtype, raw):
        nonlocal calls
        calls += 1
        # The importer has already parsed the headers and started a transaction.
        # Change a later payload byte while earlier scalar batches are inserted.
        if calls == 2:
            path = source / "model.safetensors"
            before = path.stat()
            with path.open("r+b") as handle:
                handle.seek(-1, 2)
                last = handle.read(1)
                handle.seek(-1, 2)
                handle.write(bytes([last[0] ^ 1]))
            # Make the metadata change deterministic on coarse timestamp mounts.
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        return original_numeric_values(dtype, raw)

    monkeypatch.setattr(roundtrip, "numeric_values", change_source_during_decode)
    with pytest.raises(ValueError, match="changed during import"):
        import_checkpoint(source, db, "changed", batch_size=1)
    assert calls >= 2
    with sqlite3.connect(db) as con:
        for table in ("checkpoint_models", "checkpoint_files", "checkpoint_tensors", "checkpoint_weights", "checkpoint_assets"):
            assert con.execute(f"SELECT count(*) FROM {table} WHERE model_id='changed'").fetchone() == (0,)


@pytest.mark.parametrize("weight_map", [
    {"x": "../outside.safetensors"},
    {"x": "/outside.safetensors"},
    {"missing": "model.safetensors"},
    {},
])
def test_invalid_or_incomplete_shard_index_is_rejected(tmp_path, weight_map):
    source = tmp_path / "source"
    _checkpoint(source, {"x": ("U8", (1,), b"\x01")})
    _write_shard(tmp_path / "outside.safetensors", {"x": ("U8", (1,), b"\x02")})
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    with pytest.raises(ValueError):
        import_checkpoint(source, tmp_path / "invalid.sqlite", "invalid")


def test_duplicate_tensor_names_across_shards_are_rejected(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for file_name in ("first.safetensors", "second.safetensors"):
        _write_shard(source / file_name, {"duplicate": ("U8", (1,), b"\x01")})
    with pytest.raises(ValueError):
        import_checkpoint(source, tmp_path / "duplicate.sqlite", "duplicate")


def test_duplicate_json_index_keys_are_not_silently_reinterpreted(tmp_path):
    source = tmp_path / "source"
    _checkpoint(source, {"x": ("U8", (1,), b"\x01")})
    (source / "model.safetensors.index.json").write_bytes(
        b'{"weight_map":{"x":"model.safetensors","x":"model.safetensors"}}')
    with pytest.raises(ValueError):
        import_checkpoint(source, tmp_path / "duplicate-index.sqlite", "invalid")


def test_unknown_archive_does_not_create_output(tmp_path):
    source = tmp_path / "source"
    _checkpoint(source)
    db = tmp_path / "checkpoint.sqlite"
    import_checkpoint(source, db, "mixed")
    output = tmp_path / "missing"
    with pytest.raises(ValueError):
        export_checkpoint(db, "does-not-exist", output)
    assert not output.exists()


def test_duckdb_bit_exact_roundtrip_when_available(tmp_path):
    pytest.importorskip("duckdb")
    source = tmp_path / "source"
    _, original = _checkpoint(source, sharded=True)
    db = tmp_path / "checkpoint.duckdb"
    imported = import_checkpoint(source, db, "mixed", batch_size=3)
    output = tmp_path / "output"
    exported = export_checkpoint(db, "mixed", output, batch_size=3)
    assert exported["manifest_sha256"] == imported["manifest_sha256"]
    _assert_exported_files(output, original)
