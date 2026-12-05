# v0.3 checkpoint round-trip validation — 2026-11-08

T1 is implemented in `weight_relations.roundtrip` and the
`checkpoint-import` / `checkpoint-export` commands. The checkpoint store
format is `checkpoint_sql_v1`; the existing numerical evidence schema
remains v0.2. This milestone implements serialization, not a SQL forward
pass or a Lean theorem.

## Automated checks

From the repository:

```sh
PYTHONPATH=src python -m pytest -q
```

Result: **165 passed, 5 skipped**. All five skips require the unavailable
optional DuckDB dependency. SQLite import/export and Linux atomic
publication were exercised locally. Windows publication is untested.

New checks cover all 13 supported byte-aligned dtype codes, BF16 without
Torch, distinct NaN payloads, signed zeros, infinities, 64-bit integer
extremes, scalar/empty/arbitrary-rank shapes, exact JSON metadata and
padding, and nested shard paths. Batch sizes 1, 3, and 4096 produce the
same exact restored bytes.

Integration checks also verify:

- SQL-only restoration after renaming the source directory.
- Tensor SHA-256, whole-file SHA-256, and manifest equality.
- Rollback after a source change detected after scalar rows were inserted.
- Isolation between archive IDs and existing analysis tables.
- Rejection of missing, extra, malformed, or altered canonical rows and
  inconsistent metadata, hashes, or shard indexes.
- Read-only export, including unchanged source database bytes.
- Existing output preservation and a competing empty-directory creation
  immediately before the atomic publication operation.
- Rejection of traversal, Windows drive paths, and alternate-stream names.

## Standalone synthetic demo

```sh
PYTHONPATH=src python examples/roundtrip_demo.py
```

The final run produced:

| Item | Count |
| --- | ---: |
| Safetensors shards | 2 |
| Core assets (config and index) | 2 |
| Files independently verified | 4 |
| Tensors independently verified | 7 |
| Scalar SQL rows | 38 |

The original source was moved before export. Every restored file and tensor
payload had the same SHA-256 as its source. The manifest was
`d44a7bb06d09f4a7685f321c07e78a0ca765ade87c312592459b095d4c836e5c`.

Artifacts are in the ignored directory
`outputs/roundtrip-demo/run-9revm0c4`. Repeated demo runs use fresh
directories. Original header bytes are preserved, so equivalent tensors
with different source JSON order or padding can have different manifests.

The documented SQL inspection query, matrix-coordinate example, and BF16
bit/value comparisons were also exercised against demo stores. No large
checkpoint was converted to scalar SQL rows; this acceptance check uses
small fixtures. T2 SQL execution, T3 operator views, and formalization
remain subsequent milestones.
