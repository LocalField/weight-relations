"""Create and restore a small bit-exact SQL checkpoint without downloads.

Run: PYTHONPATH=src python examples/roundtrip_demo.py
Each invocation keeps its artifacts in a fresh outputs/roundtrip-demo/run-*.
"""
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import tempfile

import numpy as np
from safetensors.numpy import save_file

from weight_relations.roundtrip import export_checkpoint, import_checkpoint


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _tensor_hashes(directory):
    """Independent tiny-fixture parser, deliberately separate from the codec."""
    result = {}
    for path in sorted(directory.glob("*.safetensors")):
        contents = path.read_bytes()
        header_size = struct.unpack("<Q", contents[:8])[0]
        header = json.loads(contents[8:8 + header_size])
        payload = contents[8 + header_size:]
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            start, stop = tensor["data_offsets"]
            result[name] = (tensor["dtype"], tensor["shape"], _hash(payload[start:stop]))
    return result


def _file_hashes(directory):
    return {path.name: _hash(path.read_bytes())
            for path in directory.iterdir() if path.is_file()}


def _make_checkpoint(directory):
    directory.mkdir()
    arrays = {
        "dense.weight": np.arange(12, dtype="float32").reshape(3, 4) / 8,
        "special.f32": np.array([
            0x00000000, 0x80000000, 0x7FC12345, 0x7FA22222,
            0x7F800000, 0xFF800000,
        ], dtype="uint32").view("float32"),
        "scalar.i64": np.array(-(2**63), dtype="int64"),
        "empty.f16": np.empty((2, 0, 3), dtype="float16"),
        "cube.f64": np.arange(8, dtype="float64").reshape(2, 2, 2),
        "unsigned.u64": np.array([0, 2**63, 2**64 - 1], dtype="uint64"),
    }
    first_name = "model-00001-of-00002.safetensors"
    second_name = "model-00002-of-00002.safetensors"
    save_file(arrays, str(directory / first_name), metadata={"demo": "bit-exact", "unicode": "γ"})

    # NumPy has no native BF16 dtype. Write its original uint16 bit patterns
    # directly, following the safetensors format, without importing PyTorch.
    bf16_bits = np.array([
        0x3F80, 0xBF80, 0x0000, 0x8000,
        0x7FC1, 0x7F81, 0x7F80, 0xFF80,
    ], dtype="<u2").tobytes()
    header = json.dumps({
        "__metadata__": {"demo": "raw bf16"},
        "bf16.weight": {"dtype": "BF16", "shape": [2, 4],
                        "data_offsets": [0, len(bf16_bits)]},
    }, separators=(",", ":")).encode("utf-8")
    header += b" " * (-len(header) % 8)
    (directory / second_name).write_bytes(struct.pack("<Q", len(header)) + header + bf16_bits)

    # These raw bytes, including formatting, should survive the SQL form.
    (directory / "config.json").write_bytes(
        b'{\n  "model_type": "roundtrip_demo",\n  "description": "tiny fixture"\n}\n')
    index = {"metadata": {"total_size": sum(a.nbytes for a in arrays.values()) + len(bf16_bits)},
             "weight_map": {**{name: first_name for name in arrays}, "bf16.weight": second_name}}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")


def main():
    root = Path("outputs/roundtrip-demo")
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    checkpoint = run / "source"
    _make_checkpoint(checkpoint)
    expected_files = _file_hashes(checkpoint)
    expected_tensors = _tensor_hashes(checkpoint)

    database = run / "checkpoint.sqlite"
    stored = import_checkpoint(checkpoint, database, "tiny-roundtrip", batch_size=3)
    # The original pathname is now unavailable to the exporter. Keep the
    # source fixture for inspection; restoration only receives the database.
    checkpoint.rename(run / "source-after-import")
    output = run / "restored"
    restored = export_checkpoint(database, "tiny-roundtrip", output, batch_size=3)
    assert _file_hashes(output) == expected_files
    assert _tensor_hashes(output) == expected_tensors
    assert restored["manifest_sha256"] == stored["manifest_sha256"]
    with sqlite3.connect(database) as con:
        row_count = con.execute("SELECT count(*) FROM checkpoint_weights").fetchone()[0]
    print(json.dumps({
        "artifacts": str(run), "bit_exact": True,
        "files_verified": len(expected_files), "tensors_verified": len(expected_tensors),
        "scalar_rows": row_count, "manifest_sha256": stored["manifest_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
