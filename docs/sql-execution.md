# Tiny MLP execution in SQLite

The first SQL execution milestone is a two-layer MLP over the existing
checkpoint scalar rows:

```text
linear1 = input @ weight1.T + bias1
relu    = max(linear1, 0)
linear2 = relu @ weight2.T + bias2
```

Weights use checkpoint shape `[output_features, input_features]`. Inputs use
`[batch, input_features]`, and each optional bias has shape `[output_features]`.
The input, batch, hidden, and output dimensions must all be positive.

## Run the standalone example

From the repository:

```sh
PYTHONPATH=src python examples/sql_mlp_demo.py
```

The example creates a small synthetic checkpoint with a `3 -> 5 -> 2` network,
four input examples, nonzero biases, and F32/F64 weights. It imports that
checkpoint, renames its original source directory, and runs using only the SQL
archive and supplied inputs. An independent NumPy calculation uses the original
fixture arrays to check each linear stage and the ReLU, with `rtol=1e-10` and
`atol=1e-12`. The example also restores the checkpoint and compares every
restored file's SHA-256 with its original hash. It checks that execution and
export leave the database bytes unchanged.

Every invocation creates a fresh ignored `outputs/sql-mlp-demo/run-*` directory:

| Artifact | Contents |
| --- | --- |
| `checkpoint.sqlite` | Imported checkpoint with scalar weight rows and original bits. |
| `execution.sql` | The inspectable SQL used for the execution. |
| `intermediates.csv` | Linear and activation values indexed by stage, input example, and feature. |
| `result.json` | Outputs, intermediate rows, inputs, query/SQLite versions, hashes, fixture seed, and stage comparison errors. |
| `restored/` | Checkpoint restored using the archive alone. |
| `source-after-import/` | Original fixture retained for independent inspection. |

The example downloads nothing and uses CPU only. It is small enough to run
alongside the ordinary unit tests.

## Python API

```python
from weight_relations.execution import run_mlp

result = run_mlp(
    "outputs/checkpoint.sqlite",
    "tiny-mlp",
    [[0.0, 1.0, -1.0]],
    weight1="mlp.fc1.weight",
    weight2="mlp.fc2.weight",
    bias1="mlp.fc1.bias",
    bias2="mlp.fc2.bias",
)

output = result["output"]
hidden = result["stages"]["relu"]
hidden_rows = result["rows"]["relu"]
```

`weight1` and `weight2` default to the names above. Biases default to `None`;
provide their names explicitly to include them. The model ID refers to a
snapshot created with `checkpoint-import`, rather than a derived analysis ID.

`stages` contains dense batch-major matrices named `linear1`, `relu`, and
`linear2`. `rows` contains the same values as inspectable
`[sample_index, feature_index, value]` rows, using zero-based coordinates.
`output` is the final `linear2` matrix. The result also identifies the archive
manifest, consumed tensor hashes, dimensions, arithmetic, query version, and
SQLite version. See `result["sql"]` for the SQL execution script.

The script can be replayed on a fresh SQLite connection to the same archive.
It creates temporary tables, emits each stage, and rolls back. It contains
the bound inputs and tensor names as SQL literals. Replay assumes the API's
preflight validation has already succeeded; it does not repeat those checks.

The archive is opened read-only. Inputs and intermediates use temporary SQL
tables. Matrix multiplication is expressed using SQL joins and grouped sums;
ReLU is a scalar SQL expression. Python validates and binds data, runs the
queries, and collects results; the NumPy oracle belongs to examples and tests.

## Numerical and storage contracts

Execution currently accepts finite F32/F64 weight tensors and finite real
inputs, using float64 arithmetic. Matrix weight tensors must have rank two,
and supplied biases rank one. Before arithmetic, execution verifies consumed
tensor hashes and scalar coverage, checks shapes and dtypes, and checks numeric
SQL values against the authoritative original scalar bits. Unsupported dtypes,
missing/extra scalars, stale or NULL numeric values, incompatible shapes, and
nonfinite inputs fail explicitly. Nonfinite intermediates or outputs, including
overflow from finite inputs, are rejected too.

Validation covers the consumed tensors and their preserved-header metadata.
The archive manifest is recorded for provenance, rather than recomputed from
every unconsumed tensor and asset. Validation and execution share a read
transaction so the weights cannot change between those operations.

`checkpoint_weights` is the execution source. Its flat indices are C-order,
so a weight matrix with `input_features` columns has
`row = element_index / input_features` (integer division) and
`column = element_index % input_features`. The separate `weight_rows` JSON
inspection table is not used for this execution path.

The original `value_bits` remain authoritative for checkpoint restoration.
Float64 SQL results are compared with the independent reference to an explicit
tolerance; different summation orders need not produce identical floating-point
bits. This numerical acceptance does not alter bit-exact import/export or any
Lean verification status.

This milestone covers a supplied-input MLP. The subsequent
[transformer/operator references](sql-transformer.md) implement attention,
plain RoPE, one Qwen2-style block and SQL views. BF16 execution, DuckDB
execution and token generation remain later work in the
[implementation plan](implementation-plan.md).
