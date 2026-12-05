# SQL execution and operator roadmap

Prepared 2026-11-13 from the v0.1 review.
This is a work plan; unchecked milestones describe proposed behavior.

The goal is a neural network expressed over plain, queryable weight rows:
checkpoint translation, executable operators, and eventually mathematical
statements about those operators. Each milestone leaves a small reproducible
example and an explicit acceptance result.

## Starting point

- [x] T1: bit-exact checkpoint import/export, including original scalar bits,
  shard headers, config/index assets, and integrity hashes.
- [x] Qwen2/Qwen2.5 weight analysis with folded/unfolded RMSNorm conventions,
  GQA metadata, and plain RoPE sector diagnostics.
- [x] Baseline checked on 2026-11-13: **165 passed, 5 skipped**. The skips
  require optional DuckDB. Command:

  ```sh
  PYTHONPATH=src python -m pytest -q
  ```

Local implementation: `codex/rope-normalization` at `a7c0816`.
GitHub `main` was at `52460c5` when context was recovered. Subsequent milestones
are tracked below; checkpoint format and formal status remain separate contracts.

## Working contract

- Use CPU, SQLite, and tiny synthetic local checkpoints first. Keep fixtures
  small enough for ordinary tests; no downloads or large checkpoint conversion.
- Read weights from the existing `checkpoint_*` tables. Execution opens the
  archive read-only; inputs and intermediates use temporary tables. Reports
  and demonstrations go into separate, ignored output directories.
- `value_bits` remains authoritative for restoration. Before execution, verify
  the consumed tensors' recorded hashes, scalar coverage, shapes, and dtypes;
  validate numeric `value` against the finite value decoded from those bits.
  Reject stale numeric values, NULL/nonfinite values, and malformed inputs
  before aggregation. SQL `SUM` must not conceal missing data.
- Start execution with finite F32/F64 weights and float64 arithmetic. Exact
  checkpoint restoration and approximate execution agreement are separate
  acceptance claims. BF16 execution is a later extension of this contract.
- Require positive execution dimensions. Reject nonfinite intermediates and
  outputs explicitly, including overflow from otherwise finite inputs.
- Perform matrix products and reductions in SQL. Python may validate data,
  bind inputs, execute queries, and collect results. Scalar math functions may
  be registered when SQLite lacks them; no Python/NumPy matrix-operation UDFs.
- Compare SQL with an independent NumPy reference on fixed fixtures, at each
  intermediate as well as the output. Start with `rtol=1e-10`, `atol=1e-12`
  for bounded, well-scaled float64 examples. Record maximum absolute error
  and relative error away from zero. Diagnose a failure before changing the
  declared tolerance; any changed numerical contract must be documented.
- Every stage records the archive manifest, consumed tensor hashes, fixture
  seed and dimensions, inputs/position IDs, query version, SQLite version,
  arithmetic convention, and comparison tolerance in its result artifact.

## 1. Execution contract and two-layer MLP — first implementation slice

- [x] Define input/output row layouts and C-order flat-index to matrix-coordinate
  mapping over `checkpoint_weights`, with explicit input and tensor dimensions.
- [x] Validate the execution contract above, including incompatible shapes,
  missing/extra scalar indices, unsupported dtypes, and nonfinite inputs.
- [x] Implement `x -> W1*x+b1 -> ReLU -> W2*h+b2` with SQL
  `JOIN`, `GROUP BY`, `SUM`, and scalar expressions. Make biases optional.
- [x] Add a tiny imported checkpoint fixture, a standalone demo, and usage docs.
  Keep SQL queries and intermediate rows available for inspection.

**Acceptance:** nonsquare matrices, single and multiple input examples, optional
biases, and zero/negative/positive activation cases agree with NumPy at both
linear stages and the activation. Execution succeeds with the original
checkpoint path unavailable. The archive stays unchanged, its export remains
bit-exact, invalid data fails explicitly, and the existing suite still passes.

**Deliverable:** an API and runnable demo, focused tests, inspectable SQL, and
a short validation note. Choose CLI packaging after this API is exercised.

**Completed 2026-11-13:** see [execution usage](sql-execution.md) and
[measured validation](validation-sql-mlp.md).

## 2. Attention without RoPE

- [x] Add Q/K/V projections, configurable projection biases, GQA head mapping,
  score scaling by `1/sqrt(head_dim)`, causal masking, stable softmax,
  value aggregation, head concatenation, and output projection.
- [x] Use supplied residual vectors as input. Specify supported bias tensors;
  RMSNorm and the rest of a decoder block arrive in milestone 4.
- [x] Check SQLite scalar math availability and provide a documented scalar
  fallback where necessary. Stabilize softmax by subtracting each row's max.

**Acceptance:** SQL projections, unmasked scores, allowed attention probabilities,
head outputs, and final outputs agree with NumPy. Cover one and multiple tokens,
more query heads than KV heads, optional biases, and large finite logits.
Masked positions contribute nothing; allowed probabilities sum to one within
tolerance. Changing a future token cannot affect an earlier causal output.

**Completed 2026-11-13:** [usage and measured acceptance](validation-sql-transformer.md).

## 3. Plain Qwen2 RoPE

- [x] Rotate Q/K using the half-split pairing `(j, j + head_dim/2)`, explicit
  position IDs, and the checkpoint's plain `rope_theta` convention.
- [x] Integrate those rotations into milestone 2. Reject odd head dimensions
  and unsupported scaling configurations explicitly.
- [x] Specify the relative-position sign convention used by direct attention
  and the existing cosine/sine sector reconstruction.

**Acceptance:** rotations, attention scores, and outputs agree with NumPy at
zero and nonzero relative positions. Include unequal query/key positions and
multiple frequency planes. Bias-free, unscaled scores also agree with the
existing sector reconstruction; biased execution is tested separately.

**Completed 2026-11-13:** [usage and measured acceptance](validation-sql-transformer.md).

## 4. Compose one tiny Qwen2 decoder block

- [x] Add input and post-attention RMSNorm, residual additions, and the
  gated SwiGLU MLP (`silu(gate) * up`, followed by the down projection).
- [x] Compose these with GQA attention and RoPE using a tiny Qwen2-style
  configuration and checkpoint tensor names. Record norm epsilon explicitly.
- [x] Keep runtime RMS normalization distinct from analysis folding:
  absorbing learned gamma does not remove the input-dependent RMS divisor.

**Acceptance:** every norm, attention output, residual, gate/up activation,
MLP output, and final block output agrees with an independent NumPy reference
under the declared arithmetic convention. The block runs from SQL data alone.
This establishes a block reference, not full-model inference equivalence.

**Completed 2026-11-13:** [usage and measured acceptance](validation-sql-transformer.md).

## 5. T3: operators as SQL views

- [x] Define tiny-model QK, OV, and RoPE cosine/sine sector matrices as SQL
  views over the same archived weights, with model/layer/head/plane coordinates.
- [x] Make folded/unfolded normalization explicit and trace its gamma tensor.
  Preserve the existing bias-free, unscaled operator scope in view metadata.
- [x] Compare view entries with direct NumPy products, then connect them to
  the existing spectral diagnostics and operator IR.

**Acceptance:** every matrix entry agrees with NumPy; spectra agree with the
existing thin-factor path within a declared tolerance. Sector reconstruction
matches positional kernels. A commutant example preserves the sectors; a
generic paired transform preserves delta-zero QK while changing positional
scores. Bias-aware execution from milestones 2–4 is not relabelled as this
bilinear operator contract.

**Completed 2026-11-13:** [usage and measured acceptance](validation-sql-transformer.md).

Milestone 5 depends on milestones 1 and 3 and can be moved before milestone 4
if operator analysis becomes the priority. The default sequence completes the
decoder block first so the execution path is easy to inspect end to end.

## 6. Lean work — separate milestone

- [x] In a separate Lean project, prove the RoPE commutant target for any finite
  set of frequency planes (arbitrary even dimension), with distinct frequencies
  in `(0, pi)`, half-split coordinate pairing and explicit invertibility scope.
  Use commutation with `R(1)+R(1).transpose` to isolate planes, then characterize
  each two-dimensional block as `a*I+b*J`.
- [x] Prove an explicit witness preserving `Q^T K` while changing a positional
  kernel. Add reconstruction and sector-invariance lemmas incrementally.
- [x] Link formal results to precise operator definitions and assumptions.
- [x] State paired-factor invariance over augmented columns so the same theorem
  includes biases, keeping fixed-factor rank caveats explicit.

**Acceptance:** Lean checks each stated result without unproved placeholders.
Numerical evidence retains `not_submitted_to_lean`; a theorem does not
automatically certify a checkpoint, numerical execution, or factorization
classification beyond its hypotheses. A live adapter is
a subsequent, separately scoped task.

**Completed 2026-11-13:** [formal project](../formal/README.md), Lean 4.29.1,
mathlib `5e932f97dd25535344f80f9dd8da3aab83df0fe6`. General finite-plane
classification, exact plain-frequency hypotheses, augmented invariance and
the biased witness compile. Eight principal axiom audits use only standard
Lean foundations; no custom axioms or `sorryAx` are admitted.

## Independent acceptance and first pretrained prediction

The 2026-11-13 review inserted these gates before/after the Lean milestone:

- [x] Commit the completed SQL baseline (`6e80d66`).
- [x] Actual native Qwen2 oracle with saved genuine checkpoint, observational
  hooks and three rejected SQL semantic mutations (`41da60d`).
- [x] Bias-aware augmented operators, native/SQL score identity, gauges on
  biases and exposed offset-only `p_h(delta)`; see [affine operators](affine-operators.md).
- [x] Register the model, text corpus, predictor, primary comparison and
  shuffled-plane control before pretrained outputs (`a872978`).
- [x] Finish the general augmented Lean theorem above (`f3ce50d`).
- [x] Seal the pretrained head ranking before text inference; measure actual
  attention and report the registered result, including failures and controls.

**Completed 2026-11-13:** [registered experiment and measured result](previous-token-experiment.md).
The first-contact experiment uses a revision-pinned `Qwen/Qwen2.5-0.5B` and
the original fixed texts. It runs native float32 CPU inference and does not
convert a pretrained model into billions of scalar SQL rows or extend BF16
SQL execution. Definitions are in `prereg/previous-token-bias.md`.

## Completion and later work

Finish and validate each implementation slice before starting the next. Update
this checklist and add a validation note containing measured results, commands,
and limitations. Run focused checks while developing and the full existing
suite before considering a slice complete.

Milestones 1–5 are complete for the documented tiny fixtures; milestone 6 is
complete for the exact-real statements in the formal project. The independent
native-Qwen2 oracle, augmented operators and registered first pretrained
prediction are also complete, with their reported numerical/experimental scope.
DuckDB execution, BF16 execution,
tokenization/embeddings/logits and full-model generation, KV caching, Qwen3,
quantized GGUF, large-model row stores, and performance optimization are later
extensions. A future tiny complete Qwen2 model should build on the validated
decoder-block path rather than expanding the first slice.
