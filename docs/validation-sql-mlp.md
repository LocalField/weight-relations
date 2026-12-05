# SQL MLP validation — 2026-11-13

Milestone 1 of the [implementation plan](implementation-plan.md) is implemented
in `weight_relations.execution.run_mlp`. This is the first T2 execution slice:
a tiny supplied-input two-layer ReLU MLP in SQLite.

## Automated acceptance

```sh
PYTHONPATH=src python -m pytest -q
```

Result: **225 passed, 5 skipped** in 1.24 seconds. The five skips require
optional DuckDB; the new SQLite execution path adds 60 passing cases.

The execution tests compare each stage with independent original NumPy arrays
for nonsquare F32/F64 matrices, all optional-bias combinations, single and
multiple input examples, and negative/zero/positive ReLU inputs. A seeded
nonbinary fixture exercises floating-point summation differences.

Additional acceptance checks establish:

- Execution works after the original checkpoint path is renamed.
- Execution and restoration leave the archive bytes unchanged, and restored
  checkpoint files are identical to their originals.
- A fresh read-only SQLite connection replays the emitted SQL and obtains
  the same stage rows, including quoted model names and nonbinary inputs.
- A concurrent WAL writer committing during working-table preparation cannot
  replace the validated values in the running transaction. A subsequent run
  observes and rejects the edited numeric cache.
- Missing/extra scalar indices, incorrect hashes or bit lengths, metadata
  inconsistencies, stale/NULL/nonfinite numeric caches, incompatible shapes,
  unsupported execution dtypes, invalid inputs, and arithmetic overflow fail
  explicitly.

## Standalone demo

```sh
PYTHONPATH=src python examples/sql_mlp_demo.py
```

Measured run: `outputs/sql-mlp-demo/run-33sfxccl`, fixture seed `20261113`.
The network has dimensions `3 -> 5 -> 2`, four input examples, mixed F32/F64
weights and nonzero biases. All comparisons use `rtol=1e-10`, `atol=1e-12`.

| Stage | Maximum absolute error | Maximum relative error away from zero |
| --- | ---: | ---: |
| First linear layer | 1.11e-16 | 3.61e-16 |
| ReLU | 1.11e-16 | 3.15e-16 |
| Second linear layer | 1.11e-16 | 3.00e-16 |

Relative errors exclude reference magnitudes at or below `1e-12`. Each
comparison passed. Checkpoint restoration reproduced both original files
exactly, and the database stayed unchanged.

The run preserves `result.json`, replayable `execution.sql`,
`intermediates.csv`, the database, the renamed source, and the restored
checkpoint. The JSON records dimensions, inputs, query/SQLite versions,
consumed tensor hashes, original file hashes, error summaries and the archive
manifest `ff250fbee2c36cada75f4079db629c7c2e9cacd511982ab98ee3753aaf3d1509`.

## Scope

Matrix multiplication, bias additions and ReLU run in SQL. Python validates
and binds data and collects outputs; NumPy is the independent oracle in the
demo and tests. The API validates the consumed tensors and their numeric
caches against canonical bits, under one read transaction. It records the
archive manifest without globally revalidating every unconsumed tensor or
asset. Replay assumes preflight validation has already succeeded.

This establishes float64 numerical agreement for tiny finite F32/F64 fixtures.
It does not establish bit-identical inference, transformer execution, or a
Lean proof. Attention without RoPE is the next milestone; plain RoPE,
a Qwen2 block, and SQL operator views follow.
