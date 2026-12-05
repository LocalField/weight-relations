# Tiny transformer execution and operator views in SQLite

The supplied-input SQL reference now includes grouped-query attention, plain
Qwen2 RoPE, and one Qwen2-style decoder block. All neural arithmetic uses
SQLite joins, grouped reductions and scalar expressions. Python validates
the archive, binds inputs, registers scalar math, and collects results.

These references use one sequence of residual vectors shaped
`[tokens, hidden]`. The MLP reference instead treats its input rows as
independent batch examples. Attention input rows interact according to the
causal mask; they are not independent batch sequences.

## Attention, without and with RoPE

```python
from weight_relations.attention import run_attention

result = run_attention(
    "outputs/checkpoint.sqlite", "tiny-attention", residual_vectors,
    query_heads=4, kv_heads=2, head_dim=4,
    prefix="model.layers.0.self_attn.",
    q_bias="model.layers.0.self_attn.q_proj.bias",
    k_bias="model.layers.0.self_attn.k_proj.bias",
    v_bias="model.layers.0.self_attn.v_proj.bias",
)
```

Attention projects Q/K/V, maps each contiguous group of query heads to a
shared KV head, computes scores scaled by `1/sqrt(head_dim)`, applies the
causal mask and stable softmax, aggregates values, concatenates heads, and
applies the output projection. Bias names are optional explicit arguments;
`o_bias` may also be supplied. Unselected biases are omitted. The default
mask allows keys at or before the query's sequence index. `causal=False`
selects attention over all supplied tokens.

Set `rope_theta=10000.0` to add plain RoPE, optionally providing
`position_ids=[2, 4, 9, 15]`. Positions default to consecutive indices when
RoPE is enabled. The split-half coordinate pairing is `(j, j+head_dim/2)`;
Q and K rotate before the dot products. Head dimension must be even, theta
finite and greater than one, and position IDs nonnegative integers within
the supported exact range. Scaling configurations are rejected. Causal
masking follows sequence order, independently of position-ID values.

The returned stages expose Q/K/V, rotated Q/K when enabled, unmasked scores,
masked probabilities, head outputs, concatenation and output. Projection
stages are token-major flat feature matrices. Scores and probabilities use
`[query_head, query_token, key_token]`; head outputs use
`[token, query_head, channel]`. Masked probabilities are zero. See `rows`
and `row_columns` for each stage's relational coordinates.

```sh
PYTHONPATH=src python examples/sql_attention_demo.py
```

The demo checks both attention modes against independent original NumPy
arrays. Each run preserves SQL scripts, coordinate rows, comparison errors,
the archive, and exact-restoration artifacts in a new
`outputs/sql-attention-demo/run-*` directory.

## One Qwen2-style decoder block

```python
from weight_relations.decoder import run_decoder_block

result = run_decoder_block(
    "outputs/checkpoint.sqlite", "tiny-block", residual_vectors,
    layer=0, position_ids=[2, 4, 9, 15],
)
output_vectors = result["output"]
```

The block reads and hash-checks the archived `config.json`. The config
selects hidden/intermediate sizes, query and KV heads, RMSNorm epsilon,
plain RoPE theta, and the selected layer's Qwen2 tensor names. Its head
dimension is `hidden_size / num_attention_heads`. Projection biases are
included when the corresponding archived tensors exist. The sequence is:

1. Input RMSNorm and learned gamma.
2. Causal GQA attention with plain RoPE and its output projection.
3. First residual addition.
4. Post-attention RMSNorm and learned gamma.
5. `silu(gate) * up`, the down projection, and the final residual addition.

Runtime RMSNorm divides by the input-dependent
`sqrt(mean(x*x) + epsilon)` before multiplying learned gamma. This differs
from weight-analysis folding: absorbing gamma into reading matrices does
not eliminate that input-dependent divisor. The result exposes both RMS
denominators and every intermediate, together with the config hash and
attention-bias selection.

Unsupported architecture/configuration combinations fail explicitly,
including Qwen3, non-SiLU MLPs, scaled RoPE, sliding-window attention,
incompatible head grouping, invalid layer selection or epsilon, and
inconsistent tensor shapes. This is one supplied-input block; embeddings,
tokenization, logits, generation, multiple sequences and KV caching are
outside this reference.

```sh
PYTHONPATH=src python examples/sql_decoder_demo.py
```

The decoder demo uses four tokens, hidden size 16, four query heads, two KV
heads, head dimension four, and intermediate size 12. It includes mixed
F32/F64 projection weights, signed gamma vectors, projection biases and a
zero residual input. It checks every stage against the original fixture
arrays at `rtol=1e-10`, `atol=1e-12`, executes with the source pathname
unavailable, verifies the unchanged archive, and restores both original files
exactly. Artifacts live under `outputs/sql-decoder-demo/run-*`.

## Replaying the exported SQL

The scripts need only the archive and explicitly registered scalar math:

```python
from pathlib import Path
import sqlite3
from weight_relations.sql_runtime import register_math

archive = Path("outputs/checkpoint.sqlite").resolve()
with sqlite3.connect(archive.as_uri() + "?mode=ro", uri=True) as connection:
    register_math(connection)
    # Execute complete statements from result["sql"] and fetch each SELECT.
```

The portable functions are `wr_exp`, `wr_sqrt`, `wr_sin`, `wr_cos`, and
`wr_pow`. They perform scalar operations only. SQL performs all matrix
operations and reductions. Scripts create temporary tables/views, emit
stages, and roll back. Replay assumes the API's consumed-tensor validation
has already succeeded; it does not repeat those checks.

## Operator views and numerical scope

`weight_relations.operator_views.run_operator_views` exposes QK, OV, and
cosine/sine RoPE sector matrices as temporary SQL views over the archived
weights. It accepts explicit query/KV/head dimensions and a
`normalization="folded"|"unfolded"` choice. Folded views use the selected
layer's input gamma. Their bias-free, unscaled operator definitions remain
distinct from the biased attention and softmax execution above. Full sector
matrices reconstruct the positional kernel family; spectral summaries are
weaker diagnostics.

For the bias-aware execution identity, select `bias_mode="augmented"`.
The [augmented-operator contract](affine-operators.md) includes q/k/v biases
using one constant coordinate and keeps global output bias separate. The
[actual Qwen2 oracle](validation-qwen-oracle.md) independently tests the block
against native Transformers stages, with an explicit float32 tolerance and
RoPE/GQA/epsilon negative controls.

```python
from weight_relations.operator_views import run_operator_views

operators = run_operator_views(
    "outputs/checkpoint.sqlite", "tiny-block",
    query_heads=4, kv_heads=2, head_dim=4,
    normalization="folded", rope_theta=10000.0,
)
qk = operators["stages"]["qk"]          # [query_head, row, column]
cosine = operators["stages"]["cosine"]  # [query_head, plane, row, column]
```

The view API defines a plain RoPE operator family from its explicit dimensions
and theta; it does not infer or certify a checkpoint's full forward contract.
The demo compares both normalization modes with direct matrix products,
existing thin-factor spectra and nonzero-position kernel reconstruction:

```sh
PYTHONPATH=src python examples/sql_operator_demo.py
```

It preserves the query scripts and results under
`outputs/sql-operator-demo/run-*`. Validation results for all these examples
are in [the measured validation record](validation-sql-transformer.md).

Execution supports tiny finite F32/F64 fixtures with float64 arithmetic and
an explicit comparison tolerance. Selected tensor hashes, preserved-header
metadata, scalar coverage and numeric-cache consistency are checked under
one read transaction; the archived manifest is recorded for provenance.
The archive is read-only and all working relations are temporary. Invalid
values and nonfinite intermediates fail explicitly. Exact checkpoint
restoration is a separate contract from numerical execution agreement.
These results do not change Lean verification status.
