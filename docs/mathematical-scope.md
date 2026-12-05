# Mathematical scope and boundaries (v0.2)

Let `D=hidden_size` and `r=head_dim`. Each Qwen2 query head has a weight
`Q_h ∈ R^{r×D}`. Its GQA-associated key head has `K_g ∈ R^{r×D}`.
For the output and value matrices write `O_h ∈ R^{D×r}` and
`V_g ∈ R^{r×D}`. Let `Γ=diag(input_layernorm.weight)`.
In the default `normalization='folded'` convention the effective reading
matrices are `Q̂_h=Q_h Γ`, `K̂_g=K_g Γ`, and `V̂_g=V_g Γ`.
The unfolded option uses `Q̂_h=Q_h`, `K̂_g=K_g`, and `V̂_g=V_g` instead.

We record singular values of `C_QK(0)=Q̂_hᵀ K̂_g` and `C_OV=O_h V̂_g`.
The QK row is explicitly labelled `relative_position=0`; it is one
member of a positional family, not the full attention score. The structural
rank bound is `min(D,r)`. Thin QR computes the same nonzero singular values,
modulo floating point error, without forming a dense `D×D` matrix.

Folding includes the learned RMSNorm vector, not its input-dependent RMS
denominator. These operators act on RMS-normalized residual vectors.
Likewise, `post_attention_layernorm.weight` is folded into gate/up for
MLP statistics. Norm vectors may contain negative or zero entries;
folding does not invert them. The raw tensor catalog and selected raw
weight rows continue to describe the original checkpoint.

## RoPE sectors

Only plain Qwen2 RoPE with even `r` and finite `rope_theta > 1` is
supported. Plane `j` pairs coordinates `(j,j+r/2)` at frequency
`θ_j=rope_theta^(-2j/r)`. Scaled RoPE schemes are rejected.
Let `P_j` project onto this plane and let `J_j` act there as
`[[0,-1],[1,0]]` and vanish elsewhere. Define

```
C_j = Q̂_hᵀ P_j K̂_g
S_j = Q̂_hᵀ J_j K̂_g
C_QK(Δ) = Σ_j [cos(Δ θ_j) C_j + sin(Δ θ_j) S_j]
```

Each sector has rank at most 2. `rope_sectors` stores separate
`component='cosine'|'sine'` rows with `plane_index`, `frequency`,
normalization and spectral statistics. These rows use thin factors;
dense sector matrices are not stored. The full matrices determine the
bias-free, unscaled score family. Their singular values and norms do not
determine those matrices and are not complete invariants.

## What is invariant

- QK: `Q̂_h -> A Q̂_h` and `K̂_g -> A^{-T} K̂_g` preserve every
  positional kernel for any invertible `A` commuting with all `R(Δ)`.
  For the supported distinct frequencies, this is a block-diagonal
  scaled rotation `a_j I₂+b_j J₂` on each plane, with
  `a_j²+b_j² > 0`: the group `(C^×)^(r/2)`.
  Every `C_j` and `S_j` is invariant under this group.
- Generic `GL(r)` preserves only `C_QK(0)`. It can change nonzero-position
  kernels, so it is not an all-position QK gauge.
- OV: for invertible `A ∈ GL(r)`, `O_h -> O_h A^{-1}` and
  `V̂_g -> A V̂_g` preserve `O_h V̂_g` algebraically. RoPE does not act on V.
- Grouped-query attention shares K/V within a group, so one may NOT
  arbitrarily choose a different K/V transformation for each query head.
  The QK or OV transformation must use a common `A` per shared KV group.
- Folded operators have invariant spectra under a consistent orthogonal
  residual-basis change `U`: effective reading matrices acquire `Uᵀ`
  on the right, and writing matrices acquire `U` on the left. Products
  and sectors transform as `C -> U C Uᵀ`, which preserves singular values.
  This agrees with `rms(Ux)=rms(x)`. General residual `GL(D)` does not
  preserve RMSNorm or these spectra. Unfolded measurements omit the learned
  normalization weights and therefore describe different operators.

The matrix-level condition `Aᵀ R(Δ) A^{-T}=R(Δ)` for every Δ is
equivalent to commutation. Inferring this condition from preservation
of a particular `Qᵀ R(Δ) K` family requires full-row-rank Q and K, or
universal quantification over them. Deficient factors can hide a
noncommuting transformation. Likewise, the sector matrices need
nondegeneracy hypotheses to classify factorization orbits: `(Q≠0,K=0)`
and `(Q=0,K≠0)` have identical zero sectors but are not connected by an
invertible paired gauge. None of the stored diagnostics asserts orbit
completeness.

## What is not included

- Qwen2 often has query/key/value biases; these are omitted from the
  circuit products and sectors. A full-model gauge statement would also
  have to transform these biases consistently. Attention scaling,
  softmax/masks and contextual activations are outside this measurement.
- Effective rank is defined as `exp(-sum p_i log(p_i))`, with
  `p_i = singular_value_i / sum_j singular_value_j`. Stable rank is
  `||C||_F² / ||C||_2²`. Both are zero for the zero operator.
  `rank` counts singular values above
  `rank_tolerance=max(m,n)*eps_float64*largest_singular_value` for a
  product of shape `m×n`. `structural_rank_bound=min(m,r,n)` depends only
  on factor dimensions. Numerical rank is not a checkpoint-noise-aware
  estimate, a certified mathematical rank, or a Lean proof.
- MLP per-neuron norms/cosines depend on the selected normalization and
  coordinate convention; there is no generic GL-invariance claim for them.
- Qwen3's per-head q/k RMSNorm makes its attention scores nonlinear in
  the pre-normalization projections. Its gauge is proved separately
  (`formal/WeightRelations/QKNorm.lean`): orthogonal maps only, one rotation
  per plane conjugated into each side's gain frame, and a sign unless both
  gains are pair-symmetric. Qwen3 QK measurements fold the q/k gains and
  exclude the per-head RMS denominators, which remove each head's scale; see
  [docs/qwen3-qk-norm.md](qwen3-qk-norm.md).
- This is not a procedure to interpret model semantics, extract facts,
  prove cross-checkpoint functional equivalence, or certify any model.
- JSONL observations are evidence proposals, not theorems; they must not
  directly update formal status or verdicts in a formalization harness.

## Planned upgrades

1. Further affine operator contracts and functional-equivalence certification.
   Bias-aware augmented QK/OV/sectors and numerical gauge checks are now
   implemented; see [the affine contract](affine-operators.md).
2. Cross-checkpoint matching and lineage with provenance hashes
   across repositories and independent provenance validation of derived records.
3. Certified interval/error bounds for singular values. The exact-real
   commutant classification, augmented gauge identities and noncommuting
   witness are now [checked in Lean](../formal/README.md), separately from
   floating-point evidence.

Tiny [SQL reference executions and operator views](sql-transformer.md) are now
implemented over the [bit-exact checkpoint rows](roundtrip.md). The executed
attention/block includes optional biases and runtime normalization; the
operator views retain their separate bias-free, unscaled measurement scope.

v0.1 database measurements migrate as `unfolded`, retaining their
historical `weight_only_local_product` scope and product-only gauge.
Migration does not create RoPE measurements from old spectra. New
normalization keys allow folded and unfolded results to coexist without
overwriting each other; reingest to compute the new sectors and metadata.
