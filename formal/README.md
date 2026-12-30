# General finite-plane RoPE proofs

This isolated Lean project proves the exact-real commutant and affine gauge
statements. It does not change the status of numerical checkpoint records.

## Reproduce the offline check

From the repository root:

```sh
python3 formal/check.py
```

The checker uses installed Lean **4.35.0-rc3** and an already-built mathlib checkout,
by default the one Lake manages at `formal/.lake/packages/mathlib`. To provision it
from scratch (elan installs the pinned toolchain from `lean-toolchain`):

```sh
cd formal && lake exe cache get && lake build && cd ..
python3 formal/check.py
```

Set `MATHLIB_ROOT` and optionally `LEAN_BINARY` to use another local checkout of the
same revision.
It checks mathlib HEAD against
`c55e6e786f49471c72fbddbec5415808896aec1e` and rejects modifications to tracked
mathlib sources. It downloads nothing and writes only under `formal/.check`.
The portable Lake configuration pins the same revision for a conventional
fresh build in a separately provisioned environment.

The imported compiled dependencies are reused, not rebuilt or attested for
origin by this script. The check establishes that the new declarations compile
in that pinned cached environment. `formal/.check/provenance.json` records the
compiler, source hashes and cache scope. `AxiomAudit.lean` prints the transitive
axioms for the principal results; the checker accepts only `propext`,
`Classical.choice` and `Quot.sound`, rejecting custom axioms or `sorryAx`.

## Statements and coordinate convention

The coordinate type is `Fin 2 × ι`, with arbitrary finite plane index `ι`.
For `ι = Fin n` its size is `2*n`, without a restriction to two or four
dimensions. The first coordinate selects the first or second half of the head;
the second selects its frequency plane. Thus each pair is precisely Qwen2's
half-split pair `(j, j+n)`.

`rotation t` is `[[cos t, -sin t], [sin t, cos t]]`; `rope θ δ` is the
block-diagonal family with angle `δ * θ i` on plane `i`.
`IsPlaneScaledRotation A` says each plane block is `[[a,-b],[b,a]]` and
every cross-plane entry vanishes.

| Source | Principal checked results |
| --- | --- |
| `WeightRelations/Rope.lean` | `commute_rope_one_iff`, `commutes_all_rope_iff_of_angles`, `preserves_rope_family_iff`, `augmented_rope_kernel_invariant` |
| `WeightRelations/Augmented.lean` | `mul_augment`, `paired_conjugation_eq_iff_commute`, `paired_kernel_invariant`, `augmented_kernel_invariant` |
| `WeightRelations/Frequencies.lean` | `plainFrequency_mem_angle_range`, `plainFrequency_injective`, `plain_frequency_commutant_iff`, `plain_frequency_preserves_family_iff` |
| `WeightRelations/Witness.lean` | `witness_delta_zero`, `witness_delta_one`, `witness_augmented_delta_zero`, `witness_augmented_delta_one` |
| `WeightRelations/QKNorm.lean` | `rmsNorm_orthogonal`, `orthogonal_of_score_invariant`, `normScore_scale_invariant_of_eps_zero`, `qwen3_score_eq`, `qknorm_gauge_of_offsets_zero_one`, `gainConj_score_invariant`, `qknorm_gauge_int_iff`, `qknorm_gauge_iff`, `qknorm_gauge_sign_iff`, `qwen3_qknorm_gauge_iff`, `witness_quarter_turn_symmetric`, `witness_quarter_turn_asymmetric` |
| `WeightRelations/Residual.lean` | `sublayer_gauge`, `stack_gauge`, `logits_gauge`, `orthogonal_of_sublayer_equivariant`, `scale_not_sublayer_symmetry` |

For distinct angles in `(0, pi)`, commuting with `rope θ 1` is equivalent to
the plane form, which in turn commutes with every real offset. The proof uses
orthogonality to obtain transpose commutation, then diagonalizes
`R(1)+R(1).transpose`, whose plane value is `2*cos(theta)`. Distinct cosines
remove cross-plane entries; nonzero sine constrains each remaining 2-by-2
block. The core algebraic theorem also exposes the weaker assumptions of
injective cosine values and nonzero sines separately.

For an invertible matrix unit `A`, preservation
`A.transpose * R(delta) * inverse(A).transpose = R(delta)` for every real
offset is equivalent to the same plane form. Invertibility is carried by
the matrix unit; the centralizer theorem itself also permits singular blocks.
Real offsets include the integer offsets used by positional attention.

## Biases and the counterexample

`augment Q b` adds one constant-coordinate column indexed by `none`; original
columns use `some j`. The proofs establish that multiplying an augmented
factor transforms its bias by the same matrix. The paired transformations
`Q -> A*Q`, `K -> inverse(A).transpose*K`, with their biases transformed too,
preserve the whole augmented kernel when `A` has the plane form. Factor column
dimensions are arbitrary and no full-row-rank assumption is needed for this
forward invariance claim. No converse for a particular deficient pair is made.

The explicit invertible witness `diag(2,1)` preserves the offset-zero product
but changes the offset-one kernel. Its augmented version has one content
coordinate and a genuine nonzero bias, proving the same distinction there.

## Qwen3: per-head QK normalisation

Qwen3 normalises each head's query and key before RoPE: `x / sqrt(mean(x^2) + eps)`
over the head dimension, then a learned diagonal gain (`q_norm.weight`,
`k_norm.weight`), then RoPE (`modeling_qwen3.py`). `qwen3_score_eq` proves that
the score at query position `s` and key position `t` is
`normScore eps (qkKernel gq gk theta (t - s)) u v`, with
`qkKernel = diagonal gq * rope theta delta * diagonal gk` and `u`, `v` the
pre-normalisation head vectors. A gauge maps `u -> A u` and `v -> B v`, which is
`Wq -> A * Wq` and `Wk -> B * Wk` on the reading matrices.

- `rmsNorm_orthogonal`: orthogonal maps commute with the normalisation.
- `orthogonal_of_score_invariant` (the converse): for `eps > 0`, if `(A, B)`
  leaves every score against one invertible kernel unchanged, even when the new
  scores use a different kernel (so the gains may change too), then `A` and `B`
  are orthogonal. The proof scales the query by 1 and by 2; only the stabiliser
  separates the two, which forces the mean square to be preserved.
  `normScore_scale_invariant_of_eps_zero` shows the stabiliser is load-bearing:
  at `eps = 0` the non-orthogonal map `2 * I` preserves every score.
- `qknorm_gauge_of_offsets_zero_one`, `qknorm_gauge_int_iff`, `qknorm_gauge_iff`:
  for `eps > 0`, nonzero gains and distinct angles in `(0, pi)`, if `(A, B)`
  preserves every score at offsets 0 and 1 alone, it has the form below; and
  every pair of that form (`gainConj_score_invariant`) preserves every score at
  every real offset. So invariance at offsets 0 and 1, at all integer offsets
  (token positions) and at all real offsets are equivalent, and hold iff there are
  `a i ^ 2 + b i ^ 2 = 1` on each plane with
  `A = diag(gq)^-1 * R(a, b)^T * diag(gq)` and `B = diag(gk)^-1 * R(a, b)^T * diag(gk)`
  (`gainConj`), and `b i = 0` unless both gains are pair-symmetric on plane `i`
  (`PairSymmetric g i : g (0, i) ^ 2 = g (1, i) ^ 2`). So the plane commutant's
  continuous scaled rotations shrink to a circle on planes with pair-symmetric
  gains on both sides, and to a sign everywhere else.
- `qknorm_gauge_sign_iff`: if no plane is pair-symmetric on both sides, the
  gauge over integer offsets is exactly one sign per plane,
  `A = B = blockDiagonal (s i • 1)`.
- `qwen3_qknorm_gauge_iff`: the integer-offset classification at `base ^ (-j/n)`.
- Witnesses on one plane: with gains `(1, 1)` the quarter-turn is a symmetry;
  with query gains `(1, 2)` it is not, because it is not orthogonal.

The two-by-two core is `scaledRotation_preserves_diagonal_iff`: `R(a, b)`
preserves `diag(w0, w1)` with positive weights iff `a^2 + b^2 = 1`, with
`b = 0` unless `w0 = w1`. The proof reduces the kernel condition to the plane
commutant of `Rope.lean` by conjugating with the gains.

Scope. The statements are per head and in exact reals. In Qwen3 the gain vector
is shared by every head in a layer and `B` is shared by the query heads of a
GQA group, so a symmetry of a layer is one `(a, b)` per plane and KV group.
Passing from head vectors to reading matrices needs `Wq`, `Wk` to have full row
rank (true when `d_model >= head_dim`), which is not formalised. Offset 0 alone
already forces orthogonality; offset 1 is what puts the conjugated map in the
plane commutant (`commute_rope_one_iff`). A measured checkpoint's gains are bf16
values read as exact reals. In
Goedel-Formalizer-V2-8B (Qwen3-8B), 5 of 2,304 (layer, plane) pairs have exactly
pair-symmetric query and key gains; that count is a numerical record, not a
theorem.

## The residual-stream gauge

`Residual.lean` states the symmetry of the residual stream of a pre-norm decoder
(Qwen2, Qwen3, Llama). A sublayer reads every position through `rmsNorm` (gain
folded into the reading matrix), applies an arbitrary inner map (attention may
mix positions, the MLP does not), writes back and adds to the stream.

* `sublayer_gauge`: for orthogonal `Q`, reading through `read * Q.transpose` and
  writing through `Q * write` makes the sublayer `Q`-equivariant. The inner map is
  arbitrary, so one statement covers attention and the MLP.
* `stack_gauge`, `logits_gauge`: the same for a stack. A whole model with rotated
  embeddings and unembedding has unchanged logits. This is the computational
  invariance used by SliceGPT (Ashkboos et al. 2024).
* `orthogonal_of_sublayer_equivariant`: for `eps >= 0`, an invertible map that
  makes even `H -> H + rmsNorm H` equivariant is orthogonal. The residual gauge
  group is exactly `O(d)`.
* `scale_not_sublayer_symmetry`: a global scale `c != 1` is not a symmetry, at
  every `eps`, although at `eps = 0` every read is blind to it
  (`rmsNorm_zero_smul`). A rotation-plus-scale map between two models' streams
  uses the scale as a calibration, not a symmetry.

Scope. One `eps` for every norm, as in Qwen2/Qwen3 configs. Folding the final
gain into the unembedding unties tied embeddings unless `Q` commutes with that
gain, so `E` and `U` are untied here. The statements say nothing about two
different models; a map between them is not a gauge transformation of either.

## Exact frequencies versus floating-point data

For every `n > 0` and real base greater than one, the mathematical formula
`base ^ (-j/n)` for `j : Fin n` is positive, at most one, below pi, and
injective. This is the plain-Qwen2 formula `base ^ (-2*j/(2*n))` for head
dimension `2*n`. The general classification and invertible family theorem
are instantiated for that formula in `Frequencies.lean`.

The proofs do not certify floating-point exponentiation, checkpoint parsing,
SQL arithmetic, the native Transformers implementation, or empirical claims
about attention on text. Those retain their separately reported numerical
and experimental evidence status.
