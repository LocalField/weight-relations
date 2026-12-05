# SQL transformer and operator validation — 2026-11-13

Milestones 2–5 of the [implementation plan](implementation-plan.md) are
implemented for tiny finite F32/F64 fixtures. The APIs and example commands
are documented in [SQL transformer execution](sql-transformer.md).

## Automated acceptance

```sh
PYTHONPATH=src python -m pytest -q
```

Result: **310 passed, 5 skipped** in 1.99 seconds. The five skips require
optional DuckDB. This adds 85 passing checks to the SQL MLP baseline:
42 attention checks, 23 decoder checks and 20 operator-view checks.

- Attention: independent NumPy comparisons at every projection, score,
  probability and output stage; GQA; optional biases; single/multiple tokens;
  causal and noncausal masks; future-token independence; stable softmax;
  split-half RoPE; explicit positions; zero/nonzero relative-position sector
  reconstruction; invalid inputs, shapes, numeric caches and overflow.
- Decoder: both runtime RMSNorms and their denominators, attention, residuals,
  gate/up projections, SwiGLU, down projection and final output agree with an
  independent original-array oracle. Config hashes, unsupported configurations,
  malformed values, huge numeric parameters, layer selection, input width,
  stale normalization values and norm overflow are checked explicitly.
- Operator views: full QK/OV/sector entries agree with direct products;
  spectra agree with the existing thin-factor path; sectors reconstruct
  positional kernels. Commutant and generic paired-transform fixtures
  distinguish all-position invariance from delta-zero product preservation.
  Folded/unfolded modes, GQA, invalid contracts and folding overflow are covered.
- All three APIs have fresh read-only SQL replay checks. Source-independent
  execution, unchanged archives and bit-exact restoration remain covered by
  the numerical examples and checkpoint tests.

## Standalone examples

All comparisons use `rtol=1e-10`, `atol=1e-12`; the oracle uses original fixture
arrays rather than production SQL results. Each run creates a fresh ignored
directory and preserves SQL, relational intermediate rows, inputs, hashes,
query/SQLite versions, seeds, errors and numerical conventions.

| Reference | Measured artifact directory | Maximum absolute entry/stage error |
| --- | --- | ---: |
| Attention without RoPE | `outputs/sql-attention-demo/run-7gxt1e2j` | 1.11e-16 |
| Attention with RoPE | Same run, separate mode | 1.11e-16 |
| Qwen2-style decoder | `outputs/sql-decoder-demo/run-6dum8m9y` | 4.44e-16 |
| Folded operator views | `outputs/sql-operator-demo/run-gaasm31z` | 1.11e-16 |
| Unfolded operator views | Same run, separate mode | 1.11e-16 |

The attention example uses four query heads, two KV heads and head dimension
four, including two RoPE frequency planes and nonconsecutive positions.
The decoder checks all 20 stages on four tokens with hidden size 16,
intermediate size 12, mixed F32/F64 weights, signed gamma vectors, optional
projection biases and a zero residual input.

Both execution demos rename the checkpoint source before execution, keep
the archive bytes unchanged, and restore both original files byte for byte.
The operator demo also runs from the renamed source's SQL archive alone and
leaves that archive unchanged. Its largest spectral error is `8.88e-16`;
its largest nonzero-position kernel reconstruction error is `2.22e-16`.
Each normalization mode checks 12 spectral products and eight positional
kernels.

## Contracts and remaining work

Projections, masks, softmax reductions, rotations, normalization reductions,
residuals, SwiGLU and operator products execute as SQL relations. Portable
`wr_exp`, `wr_sqrt`, `wr_sin`, `wr_cos` and `wr_pow` are scalar math functions;
they perform no matrix operations or reductions. Python handles archive/input
validation, query execution and result collection.

Execution uses one sequence of supplied residual vectors and one read-only
archive snapshot. The consumed tensors and numeric caches are validated; the
decoder additionally verifies its archived config hash. The manifest is
recorded without globally revalidating unconsumed tensors/assets. Replay
assumes preflight validation and requires explicit scalar-function registration.

Full sector matrices describe the bias-free, unscaled plain RoPE kernel
family. The biased attention/block execution has its own numerical contract;
runtime RMS normalization remains distinct from folding learned gamma into
analysis weights. These checks do not establish full-model equivalence,
bit-identical inference, or a Lean theorem.

Milestone 6 remains the separate Lean work. Embeddings, logits, generation,
multiple sequences, KV caching, BF16/DuckDB execution, quantized models and
performance work remain subsequent extensions.
