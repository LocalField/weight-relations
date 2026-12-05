"""Bit-exact safetensors checkpoints as queryable scalar SQL rows.

Canonical values are the original little-endian bytes, never JSON floats.
The numeric column is a finite floating-point inspection cache. Exports use
only SQL data, verify hashes, and publish a new directory atomically.
"""
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3
import sys
import tempfile

from .storage import connect_database
from .tensor_bits import numeric_values, parse_header, read_header


FORMAT_VERSION = "checkpoint_sql_v1"
ASSET_NAMES = ("config.json", "model.safetensors.index.json")


def _batch_size(value):
    if type(value) is not int or value <= 0:
        raise ValueError("batch_size must be a positive integer")
    return value


def _relative_name(name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name or "\0" in name:
        raise ValueError("unsafe checkpoint file name")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError("unsafe checkpoint file name")
    return name


def _source_file(root, name):
    name = _relative_name(name)
    path = root / name
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError(f"checkpoint file is missing or outside its directory: {name}")
    return path


def _unique_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate checkpoint index key: {key}")
        result[key] = value
    return result


def _signature(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _asset(root, name):
    path = _source_file(root, name)
    with path.open("rb") as handle:
        before = _signature(os.fstat(handle.fileno()))
        content = handle.read()
        if before != _signature(os.fstat(handle.fileno())):
            raise ValueError(f"checkpoint asset changed during import: {name}")
    return content


def _discover(root):
    assets = {name: _asset(root, name) for name in ASSET_NAMES if (root / name).exists()}
    index = assets.get("model.safetensors.index.json")
    mapping = None
    if index is not None:
        try:
            document = json.loads(index, object_pairs_hook=_unique_pairs)
            mapping = document["weight_map"]
        except (KeyError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid safetensors checkpoint index") from exc
        if not isinstance(mapping, dict) or not all(isinstance(name, str) for name in mapping):
            raise ValueError("checkpoint weight_map must map tensor names to shard paths")
        names = sorted({_relative_name(name) for name in mapping.values()})
    else:
        names = sorted(path.name for path in root.glob("*.safetensors"))
    if not names:
        raise ValueError("checkpoint has no safetensors shards")
    files, tensors = [], {}
    for name in names:
        if not name.endswith(".safetensors"):
            raise ValueError("checkpoint shards must use the .safetensors suffix")
        path = _source_file(root, name)
        with path.open("rb") as handle:
            signature = _signature(os.fstat(handle.fileno()))
            header = read_header(handle)
            specs = parse_header(header, signature[2])
        for spec in specs:
            if spec.name in tensors:
                raise ValueError(f"duplicate tensor across checkpoint shards: {spec.name}")
            tensors[spec.name] = name
        files.append((name, header, specs, signature))
    if mapping is not None and mapping != tensors:
        raise ValueError("checkpoint index does not exactly match shard tensors")
    return assets, files


def _manifest(entries):
    encoded = json.dumps(sorted(entries), ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def import_checkpoint(checkpoint: str | Path, db_path: str | Path, model_id: str,
                      *, batch_size: int = 4096) -> dict:
    """Import all supported scalar bits, headers and core JSON assets.

    This is intentionally opt-in: a full large checkpoint becomes billions
    of SQL rows. Memory use is bounded by headers and a scalar batch.
    Reusing an archive ID is rejected; analysis model IDs are independent.
    """
    batch_size = _batch_size(batch_size)
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id is required")
    root = Path(checkpoint).resolve()
    if not root.is_dir():
        raise ValueError("checkpoint must be a local directory")
    assets, files = _discover(root)
    db = connect_database(db_path)
    counts = {"files": 0, "tensors": 0, "elements": 0, "assets": len(assets)}
    entries = []
    try:
        db.execute("BEGIN TRANSACTION")
        try:
            if db.execute("SELECT 1 FROM checkpoint_models WHERE model_id=?", (model_id,)).fetchone():
                raise ValueError("checkpoint model_id already exists; choose a new archive ID")
            db.execute("INSERT INTO checkpoint_models VALUES (?, ?, ?)", (model_id, FORMAT_VERSION, ""))
            for name, content in assets.items():
                digest = hashlib.sha256(content).hexdigest()
                db.execute("INSERT INTO checkpoint_assets VALUES (?, ?, ?, ?)", (model_id, name, content, digest))
                entries.append(("asset", name, digest))
            for name, header, specs, signature in files:
                file_hash = hashlib.sha256(header)
                with _source_file(root, name).open("rb") as handle:
                    if _signature(os.fstat(handle.fileno())) != signature or read_header(handle) != header:
                        raise ValueError(f"checkpoint shard changed during import: {name}")
                    for spec in sorted(specs, key=lambda s: (s.data_start, s.data_end, s.name)):
                        tensor_hash = hashlib.sha256()
                        handle.seek(len(header) + spec.data_start)
                        for start in range(0, spec.n_elements, batch_size):
                            length = min(batch_size, spec.n_elements - start)
                            raw = handle.read(length * spec.itemsize)
                            if len(raw) != length * spec.itemsize:
                                raise ValueError(f"truncated checkpoint tensor: {spec.name}")
                            tensor_hash.update(raw)
                            file_hash.update(raw)
                            values = numeric_values(spec.dtype, raw)
                            rows = [(model_id, spec.name, start + i,
                                     raw[i*spec.itemsize:(i+1)*spec.itemsize], values[i])
                                    for i in range(length)]
                            db.executemany("INSERT INTO checkpoint_weights VALUES (?, ?, ?, ?, ?)", rows)
                        db.execute("INSERT INTO checkpoint_tensors VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                   (model_id, spec.name, name, spec.dtype, json.dumps(spec.shape),
                                    spec.n_elements, spec.itemsize, spec.data_start,
                                    spec.data_end - spec.data_start, tensor_hash.hexdigest()))
                        counts["tensors"] += 1
                        counts["elements"] += spec.n_elements
                    if _signature(os.fstat(handle.fileno())) != signature:
                        raise ValueError(f"checkpoint shard changed during import: {name}")
                digest = file_hash.hexdigest()
                db.execute("INSERT INTO checkpoint_files VALUES (?, ?, ?, ?, ?)",
                           (model_id, name, header, signature[2], digest))
                entries.append(("shard", name, digest))
                counts["files"] += 1
            manifest = _manifest(entries)
            db.execute("UPDATE checkpoint_models SET manifest_sha256=? WHERE model_id=?", (manifest, model_id))
            db.execute("COMMIT")
        except Exception:
            db.execute("ROLLBACK")
            raise
    finally:
        db.close()
    return {**counts, "manifest_sha256": manifest}


def _read_only(db_path):
    path = Path(db_path).resolve()
    if path.suffix == ".duckdb":
        try:
            import duckdb
        except ImportError as exc:
            raise RuntimeError("DuckDB backend requires pip install -e '.[duckdb]'") from exc
        return duckdb.connect(str(path), read_only=True)
    if path.suffix not in (".sqlite", ".db"):
        raise ValueError("database filename must end in .sqlite, .db, or .duckdb")
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def _rows(db, sql, parameters):
    cursor = db.execute(sql, parameters)
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _blob(value, description):
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise ValueError(f"invalid stored bytes for {description}")
    return bytes(value)


def _check_tensor(row, name, spec):
    try:
        shape = json.loads(row["shape_json"])
        valid_shape = isinstance(shape, list) and all(type(dim) is int for dim in shape)
        valid = (valid_shape and tuple(shape) == spec.shape and row["file_name"] == name
                 and row["dtype"] == spec.dtype and row["n_elements"] == spec.n_elements
                 and row["itemsize"] == spec.itemsize and row["data_offset"] == spec.data_start
                 and row["nbytes"] == spec.data_end - spec.data_start)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid stored tensor metadata: {spec.name}") from exc
    if not valid:
        raise ValueError(f"stored tensor metadata disagrees with header: {spec.name}")


def _write_tensor(db, model_id, spec, target, file_hash, expected_hash, batch_size):
    cursor = db.execute("""SELECT element_index,value_bits FROM checkpoint_weights
                        WHERE model_id=? AND tensor_name=? ORDER BY element_index""", (model_id, spec.name))
    tensor_hash = hashlib.sha256()
    index = 0
    while batch := cursor.fetchmany(batch_size):
        pieces = []
        for position, value in batch:
            if type(position) is not int or position != index or index >= spec.n_elements:
                raise ValueError(f"missing, extra or invalid scalar index in tensor {spec.name}")
            raw = _blob(value, spec.name)
            if len(raw) != spec.itemsize:
                raise ValueError(f"invalid scalar byte length in tensor {spec.name}")
            pieces.append(raw)
            index += 1
        raw = b"".join(pieces)
        tensor_hash.update(raw)
        file_hash.update(raw)
        target.write(raw)
    if index != spec.n_elements:
        raise ValueError(f"missing scalar rows for tensor {spec.name}")
    if tensor_hash.hexdigest() != expected_hash:
        raise ValueError(f"tensor SHA-256 mismatch: {spec.name}")


def _publish_directory(stage, destination):
    """Atomically publish without replacing even a concurrently created dir."""
    if os.name == "nt":
        # Windows rename already refuses any existing destination.
        try:
            stage.rename(destination)
        except FileExistsError as exc:
            raise ValueError("checkpoint output already exists; choose a new directory") from exc
        return
    if sys.platform.startswith("linux"):
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        rename = getattr(libc, "renameat2", None)
        if rename is None:
            raise RuntimeError("atomic checkpoint publication requires renameat2 with RENAME_NOREPLACE")
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        # AT_FDCWD=-100, RENAME_NOREPLACE=1 (Linux fcntl.h and fs.h).
        if rename(-100, os.fsencode(stage), -100, os.fsencode(destination), 1) == 0:
            return
        code = ctypes.get_errno()
        if code in (errno.EEXIST, errno.ENOTEMPTY):
            raise ValueError("checkpoint output already exists; choose a new directory")
        raise OSError(code, os.strerror(code), str(destination))
    raise RuntimeError("atomic no-overwrite checkpoint export currently supports Linux and Windows")


def export_checkpoint(db_path: str | Path, model_id: str, output: str | Path,
                      *, batch_size: int = 4096) -> dict:
    """Restore a verified checkpoint using SQL alone, into a new directory."""
    batch_size = _batch_size(batch_size)
    destination = Path(output).absolute()
    if destination.exists() or destination.is_symlink():
        raise ValueError("checkpoint output already exists; choose a new directory")
    db = _read_only(db_path)
    try:
        db.execute("BEGIN TRANSACTION")
        models = _rows(db, "SELECT * FROM checkpoint_models WHERE model_id=?", (model_id,))
        if not models:
            raise ValueError(f"unknown checkpoint model_id: {model_id}")
        if models[0]["format_version"] != FORMAT_VERSION:
            raise ValueError("unsupported SQL checkpoint format version")
        files = _rows(db, "SELECT * FROM checkpoint_files WHERE model_id=? ORDER BY file_name", (model_id,))
        assets = _rows(db, "SELECT * FROM checkpoint_assets WHERE model_id=? ORDER BY file_name", (model_id,))
        tensors = _rows(db, "SELECT * FROM checkpoint_tensors WHERE model_id=?", (model_id,))
        if not files:
            raise ValueError("SQL checkpoint has no shard files")
        by_name = {row["tensor_name"]: row for row in tensors}
        scalar_count = db.execute("SELECT count(*) FROM checkpoint_weights WHERE model_id=?", (model_id,)).fetchone()[0]
        entries, planned, seen = [], [], set()
        for file in files:
            name = _relative_name(file["file_name"])
            if not name.endswith(".safetensors"):
                raise ValueError("stored checkpoint shard must use .safetensors suffix")
            header = _blob(file["header_bytes"], name)
            specs = parse_header(header, file["nbytes"])
            for spec in specs:
                if spec.name in seen or spec.name not in by_name:
                    raise ValueError("SQL checkpoint has missing or duplicate tensor metadata")
                _check_tensor(by_name[spec.name], name, spec)
                seen.add(spec.name)
            planned.append((file, header, specs))
            entries.append(("shard", name, file["sha256"]))
        if seen != set(by_name) or scalar_count != sum(row["n_elements"] for row in tensors):
            raise ValueError("SQL checkpoint contains missing or extra tensor/scalar rows")
        for asset in assets:
            if asset["file_name"] not in ASSET_NAMES:
                raise ValueError("unsupported checkpoint asset name")
            content = _blob(asset["contents"], asset["file_name"])
            if hashlib.sha256(content).hexdigest() != asset["sha256"]:
                raise ValueError(f"asset SHA-256 mismatch: {asset['file_name']}")
            entries.append(("asset", asset["file_name"], asset["sha256"]))
        manifest = _manifest(entries)
        if manifest != models[0]["manifest_sha256"]:
            raise ValueError("checkpoint manifest SHA-256 mismatch")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
            stage = Path(temp) / "checkpoint"
            stage.mkdir()
            for file, header, specs in planned:
                path = stage / file["file_name"]
                path.parent.mkdir(parents=True, exist_ok=True)
                file_hash = hashlib.sha256(header)
                with path.open("xb") as target:
                    target.write(header)
                    for spec in sorted(specs, key=lambda s: (s.data_start, s.data_end, s.name)):
                        _write_tensor(db, model_id, spec, target, file_hash, by_name[spec.name]["sha256"], batch_size)
                if path.stat().st_size != file["nbytes"] or file_hash.hexdigest() != file["sha256"]:
                    raise ValueError(f"shard SHA-256 mismatch: {file['file_name']}")
            for asset in assets:
                (stage / asset["file_name"]).write_bytes(asset["contents"])
            _publish_directory(stage, destination)
        return {"files": len(files), "tensors": len(tensors), "elements": scalar_count,
                "assets": len(assets), "manifest_sha256": manifest}
    finally:
        db.close()
