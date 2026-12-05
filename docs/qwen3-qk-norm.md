# Qwen3 q/k norm: reading the gains against the proved gauge

Qwen3 normalizes each head's query and key before RoPE:
`x / sqrt(mean(x^2) + eps)` over the head dimension, then a learned gain
(`self_attn.q_norm.weight`, `self_attn.k_norm.weight`), then rotate_half RoPE
(`modeling_qwen3.py`). The Lean file `formal/WeightRelations/QKNorm.lean` proves
which maps `Q_h -> A Q_h`, `K_g -> B K_g` preserve every attention score
(`qknorm_gauge_int_iff`), given nonzero gains, distinct RoPE angles in `(0, pi)`
and `eps > 0`:

- `A` and `B` must be orthogonal (the stabiliser `eps` forces it);
- on each plane `(j, j + r/2)` they are one rotation `R`, conjugated into each
  side's gain frame: `A = diag(q)^-1 R^T diag(q)`, `B = diag(k)^-1 R^T diag(k)`;
- the rotation can be any angle (**circle**) only if `|q[j]| == |q[j + r/2]|` and
  `|k[j]| == |k[j + r/2]|`; otherwise it is the identity or a half-turn (**sign**).

Offsets 0 and 1 already determine this.

## What `ingest` records for Qwen3

- `qk_norm_planes`: one row per layer and plane, with the four gains as stored,
  the relative gaps `| |a| - |b| | / max(|a|, |b|)`, exact pair-symmetry flags, the
  gauge (`circle`, `sign`, or `outside_theorem` for a zero gain or `eps <= 0`)
  and `formal_reference = WeightRelations.qknorm_gauge_int_iff`. Gains are
  compared exactly: BF16 and float32 decode exactly into float64. The
  classification is the theorem applied to the stored values read as exact
  reals; it says nothing about rounding in a real forward pass.
- QK circuits (`scope = weight_only_qknorm_delta0`) and RoPE sectors
  (`weight_only_qknorm_rope_sector`) use `diag(q) Q_h` and `diag(k) K_g`, plus the
  input RMSNorm weights when `--normalization folded`. The gains are folded in
  both modes: without them the product is not invariant under the QK-norm gauge
  (`tests/test_qk_norm.py` shows a classified pair that changes the plain
  product). In gain-folded coordinates the gauge acts as `R^T` on both factors,
  so every Qwen2-style invariant computed there remains an invariant.
- The per-head RMS denominators are excluded, as the input RMSNorm denominator
  already was. Under QK norm they remove each head's scale, so absolute spectra
  are not logit properties; ratios within a head are.
- OV circuits are unchanged; V is not head-normalized.
- `weight-relations evidence` exports Qwen3 QK records with
  `gauge_contract = rope_qknorm_gauge_v1` (not the plain-RoPE
  `rope_qk_commutant_v2`), each carrying its layer's `qk_norm_planes`. The schema
  (`schema/evidence.schema.json`, still `0.2.0`; Qwen2 output is unchanged)
  requires that pairing for `architecture = qwen3` and rejects plane lists on
  Qwen2 or OV records. `formal_status` stays `not_submitted_to_lean`.

A layer's continuous gauge has dimension `(circle planes) × (KV heads)`: the gains
are shared by every head in a layer, and `B` is shared by the query heads of a
GQA group.

```sql
SELECT gauge, count(*) FROM qk_norm_planes WHERE model_id = ? GROUP BY gauge;

SELECT p.layer, count(*) AS circle_planes, count(*) * m.kv_heads AS continuous_dim
FROM qk_norm_planes p JOIN models m USING (model_id)
WHERE p.model_id = ? AND gauge = 'circle' GROUP BY p.layer;

SELECT sum(max(q_relative_gap, k_relative_gap) <= 0.01) AS near_circle
FROM qk_norm_planes WHERE model_id = ?;
```

## Validation

`tests/test_qk_norm.py`:

- an independent NumPy implementation of Qwen3 scores: classified pairs preserve
  them to `1e-12`, a rotation on a sign plane changes them by more than `1e-3`, and a
  Qwen2-style scaled rotation is not a Qwen3 symmetry;
- re-ingesting a gauge-transformed checkpoint reproduces every QK circuit and sector
  spectrum;
- the installed Transformers Qwen3 layer (float64 model): a circle rotation and a
  double half-turn change the attention probabilities by at most `6e-8`, and a
  rotation on a sign plane changes them by about `0.2`. `Qwen3RMSNorm` computes in
  float32 even inside a float64 model, so equality there holds to float32 rounding.

## Measured: Goedel-Formalizer-V2-8B

Qwen3-8B architecture: 36 layers, head_dim 128 (64 planes), 8 KV heads,
`rope_theta = 1e6`, `rms_norm_eps = 1e-6`, BF16. Snapshot
`fe2d362d899601abe79d7d5e95eaa7fe9883a0cb`, ingested through hard links with
`--skip-neurons`; checkpoint SHA-256 prefix `35c189cb50561bf3`; 4 min, 0.9 GB peak.

| planes (layer × plane) | circle | sign | both gaps ≤ 1% | both gaps ≤ 5% |
|---:|---:|---:|---:|---:|
| 2,304 | 5 | 2,299 | 71 | 476 |

The five circle planes are layer 0 plane 6 (frequency 0.27), layer 7 planes 49
and 51, layer 9 plane 54 and layer 23 plane 42 (frequencies 1e-4 and below), so
the exact continuous gauge has dimension 5 × 8 = 40. In BF16 the spacing near 2
is 2^-6, about 0.8% relative. Equal stored gains on these slow planes may be
rounding coincidences rather than learned symmetry; the table records the
checkpoint as stored and does not decide which.
