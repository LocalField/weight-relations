# Integration contract (v0.2; formalization adapter proposed)

The analysis module is strictly a producer of **numerical evidence**.

`weight-relations evidence --db ... --model-id ... --out ...` emits
newline-delimited JSON. Each record carries a model ID, checkpoint
config and content-derived checkpoint hashes, layer/head identifiers, matrix product definition,
assumptions, spectral statistics, evidence kind and explicit
`formal_status = not_submitted_to_lean`.
There is one record per circuit and normalization convention. QK
records attach a `rope_sectors` list indexed by `plane_index` and
`frequency`, with cosine/sine measurements for each plane. Sector
diagnostics are not separate formal claims.

The IR/evidence identifies `normalization='folded'|'unfolded'`, the
source RMSNorm tensor where folding applies, and QK's
`relative_position=0`. New scopes distinguish `weight_only_rope_delta0`
from `weight_only_ov`. A migrated v0.1 record keeps its historical
local-product scope and gauge; migration assigns `unfolded` without
inventing all-position invariance or missing sector measurements.
Consumers should retain checkpoint hashes, scope and normalization
together when comparing records. Two normalization modes are different
measurements even if they happen to yield similar spectra.
An ID with measurements and a null checkpoint hash cannot be reused
for later ingest; a new ID is required to avoid mixing unverified
sources. Existing checked IDs are rehashed on reingest even when the
caller asks to skip hashing. Raw-row materialization requires a
checked ID. Catalog-only unchecked IDs can be reused before any
measurements exist. Evidence export itself is read-only: it can emit
an unmigrated v0.1 database without changing its schema, rows, or
historical contracts, and rejects an output path aliasing that database.

Integration into a proof-tracking workflow may proceed through a separately
implemented adapter that maps records to that workflow's claim records and
registers evidence with its actual file hash, status and provenance.
Lean must remain authoritative for proofs. No consumer should promote
these records directly to a formal proof, modify verdict state, or
interpret `gauge_contract` as a verified theorem. Do not silently map
`numerical_only` into `proved`.

The [isolated formal project](../formal/README.md) now proves the general
finite-plane RoPE commutant theorem, exact plain-frequency hypotheses,
augmented-bias invariance and an explicit zero-versus-one-offset witness.
It does not automatically promote numerical evidence records or implement
a live adapter. The target and its scope are:
even head dimension, the supported distinct positive frequencies,
and invertible real `A`, prove

```
(∀ Δ, Aᵀ R(Δ) A^{-T} = R(Δ))
  ↔ A has plane blocks a_j I₂+b_j J₂ and no cross-plane entries.
```

The proof uses an arbitrary finite number of planes, half-split coordinates,
all real offsets and explicit frequency hypotheses. Its noncommuting witness
preserves offset zero and changes offset one, including an augmented bias
column. For a claim
about particular Q and K, supply full-row-rank hypotheses or keep the
claim universally quantified over Q and K. Rank-deficient factors can
hide a failure of commutation. Forward augmented invariance needs no factor
rank hypothesis; no converse for a particular deficient pair is asserted.

Further targets include sector reconstruction, invariance of each
sector under the commutant, and the nonzero singular-value identity for
the reduced QR cores. Stored spectra alone do not classify heads; even
the full sector tuple needs nondegeneracy hypotheses for classification
of factorization orbits. Quantization/noise-aware bounds and interval
certification require separate definitions.

Bit-exact checkpoint ↔ SQL translation is implemented separately from
the measurement IR; see [the checkpoint layout](roundtrip.md).
A [tiny SQL MLP reference](sql-execution.md),
[Qwen2-style block and SQL operator views](sql-transformer.md) are implemented
separately from the measurement IR. A live adapter remains
future work. The current IR records definitions and provenance; it
does not promote database rows into mathematics certified by Lean.
