# v0.2 implementation validation — 2026-11-08

This records numerical checks of the F1–F4 implementation following
`52460c5`. SQL checkpoint translation (T1–T3) and Lean formalization are
still separate work. Every exported record remains
`formal_status = not_submitted_to_lean`.

## Automated checks

Run from the repository with the existing local environment:

```sh
PYTHONPATH=src python -m pytest -q
```

Result: **68 passed, 4 skipped**. All skips require the unavailable optional
DuckDB dependency. Checks include dense reference spectra, learned norm
folding with negative and zero entries, consistent orthogonal residual
coordinate changes, RoPE reconstruction and a generic-GL counterexample,
GQA, SQLite migration and rollback, provenance guards, and read-only legacy
and current evidence export. DuckDB migration and export remain unverified
locally; the repository CI installs the DuckDB extra.

The synthetic demo produced 8 circuits and 8 sector component rows for each
normalization mode. All 16 exported circuit records validated against the
v0.2 schema, and all five example SQL queries executed successfully.

## Local BF16 checkpoint

Checkpoint: a local BFS-Prover-V2-7B (qwen2) safetensors copy.
The CPU-only run used a systemd user scope with `MemoryMax=14G`,
`MemorySwapMax=0`, and one OpenBLAS/OpenMP/MKL thread. Ingest arguments:

```python
ingest(checkpoint, "outputs/validation/bfs-v02-folded.sqlite",
       "bfs-v02-folded", max_layers=2, hash_shards=False)
```

Normalization was the default `folded`. Results:

| Measurement | Result |
| --- | ---: |
| Layers | 2 |
| Catalog tensors | 339 |
| Circuits | 112 |
| RoPE sector components (cosine and sine rows) | 7,168 |
| Neuron rows | 37,888 |
| Elapsed ingest time | 8.83 seconds |
| Peak RSS | 3,012.2 MiB |

All 112 exported circuit records validated against the v0.2 JSON schema.
QK circuits have `relative_position = 0`. Layer 1, query head 0 has folded
QK effective rank `47.074919403162006` and stable rank
`2.258206880932807`, consistent with the historical review's rounded results.

Shard hashing was explicitly skipped: `checkpoint_sha256` remains null in
the database and every evidence record. This run does not establish
content-hashed checkpoint provenance. Reusing this measurement ID is
rejected; use a new model ID for a subsequent scan. Generated databases
and JSONL files remain under the ignored `outputs/` directory.
