# Bit-exact checkpoint ↔ SQL round trip

The checkpoint store makes every scalar a queryable SQL row and preserves its
original bits. Import and export operate on local safetensors files; they do
not run the model or download weights. This is the T1 translation milestone.
The [MLP reference](sql-execution.md) and
[transformer/operator references](sql-transformer.md) separately execute
validated numeric rows. Lean formalization remains subsequent work.

## Run the synthetic example

```sh
PYTHONPATH=src python examples/roundtrip_demo.py
```

Each run creates a fresh directory under `outputs/roundtrip-demo/`. The example
builds a tiny two-shard checkpoint, imports it, moves its source directory,
and restores it using the database alone. It compares SHA-256 hashes of every
restored file and tensor payload. The fixture includes BF16, signed zero,
NaN payloads, infinities, unsigned 64-bit values, a scalar, an empty tensor,
and a tensor with three dimensions. BF16 translation needs no PyTorch.

## Import and restore

```sh
weight-relations checkpoint-import /path/to/tiny-checkpoint \
  --db outputs/checkpoint.sqlite --model-id tiny-checkpoint

# The output directory must not already exist.
weight-relations checkpoint-export \
  --db outputs/checkpoint.sqlite --model-id tiny-checkpoint \
  --out outputs/restored-checkpoint
```

Both commands accept `--batch-size N`, the number of scalar rows processed per
batch. This bounds the working batch, not the final database size. Import is
an explicit operation and includes all tensors in the selected checkpoint.
One scalar per row is suitable for small models and correctness experiments;
a 7B checkpoint would require billions of rows.

The Python API has the same behavior:

```python
from weight_relations.roundtrip import import_checkpoint, export_checkpoint

stored = import_checkpoint(checkpoint, database, "tiny", batch_size=4096)
restored = export_checkpoint(database, "tiny", output, batch_size=4096)
assert stored["manifest_sha256"] == restored["manifest_sha256"]
```

The returned report contains `files`, `tensors`, `elements`, `assets`, and
`manifest_sha256`. Import rejects an existing checkpoint ID. Export opens the
database read-only and verifies its stored metadata and hashes before
publishing the restored directory. A failed export leaves no partial output
directory. Existing output directories and files are not overwritten.
Atomic no-overwrite publication currently supports Linux (using
[`renameat2` with `RENAME_NOREPLACE`](https://man7.org/linux/man-pages/man2/rename.2.html))
and Windows. Other platforms fail explicitly rather than use an overwriting
rename. Linux behavior is covered by the local tests; Windows is untested here.

## Relational layout

All checkpoint tables are independent of the derived analysis tables. Their
`model_id` identifies a checkpoint snapshot; importing one does not require
or create Qwen2 circuit measurements.

| Table | Contents |
| --- | --- |
| `checkpoint_models` | Snapshot format version and manifest hash. |
| `checkpoint_files` | Original shard names, raw header bytes, file sizes, and file hashes. |
| `checkpoint_tensors` | Tensor names, dtypes, shapes, payload offsets, element counts, and tensor hashes. |
| `checkpoint_weights` | One row per scalar: tensor name, flat element index, original `value_bits`, and numeric `value`. |
| `checkpoint_assets` | Exact bytes and hashes of the optional config and shard index. |

`value_bits` is the authoritative value: a little-endian BLOB containing one
scalar's original bytes. `value` is a finite double-precision interpretation
for inspection and SQL arithmetic. Nonfinite values have a NULL numeric
interpretation, and large 64-bit integers can be rounded in that numeric
column. Signed zero and NaN payloads can also be lost by numeric SQL
representations. None of these changes the stored bits.

The exporter reads `value_bits`; changing only the convenience `value` column
does not change the restored checkpoint. Changing the canonical bits or
removing rows causes hash or structural verification to fail. The store is
an imported snapshot, rather than an editor that automatically recalculates
checkpoint provenance after arbitrary SQL changes.

For example, inspect scalar values and their canonical bytes with SQLite:

```sql
SELECT w.tensor_name, t.dtype, t.shape_json, w.element_index,
       w.value, hex(w.value_bits) AS little_endian_bits
FROM checkpoint_weights w
JOIN checkpoint_tensors t
  ON w.model_id=t.model_id AND w.tensor_name=t.tensor_name
WHERE w.model_id='tiny-checkpoint'
ORDER BY w.tensor_name, w.element_index
LIMIT 20;
```

Elements use C-order flat indexing. In SQLite, for a matrix with four columns,
an element at index `i` has row `CAST(i / 4 AS INTEGER)` and column `i % 4`.

The older `weight_rows` table remains a separate, selective JSON-float
measurement convenience. It does not provide this lossless representation.

## What is preserved

Supported byte-aligned dtypes are BOOL, signed and unsigned integers with
8/16/32/64 bits, F16, BF16, F32, and F64. Unsupported dtypes, including packed
sub-byte formats, are rejected. Shapes may have any rank, including scalar
`[]` and dimensions of size zero. Translation is architecture-independent;
the Qwen2 restrictions on circuit analysis do not apply here.

Raw shard headers are retained along with scalar bytes, so export preserves
each complete safetensors shard byte for byte, including dtype, tensor order,
metadata, and JSON padding. Optional `config.json` and
`model.safetensors.index.json` files are also preserved exactly. The shard
index, when present, must completely and consistently map tensor names to
their files. Safe relative shard paths are supported; absolute paths,
parent traversal, backslashes, Windows drive prefixes, and alternate-stream
names are rejected.

Tokenizer files, Python code, arbitrary auxiliary files, quantized GGUF, and
pickle checkpoints are outside this archive layout. The manifest covers the
stored shards and the config/index assets, not other files in the source
directory.

The format checks follow the upstream
[safetensors v0.7.0 specification](https://github.com/safetensors/safetensors/tree/v0.7.0#format).
Hash equality and automated tests are numerical and serialization evidence;
they do not change any Lean verification status.
