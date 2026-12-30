# Weight Relations

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25583308.svg)](https://doi.org/10.5281/zenodo.25583308)

Exact symmetry groups of transformer attention and of the residual stream, proved in Lean 4, plus a CPU-only toolkit
that measures them in real Qwen checkpoints from the weights alone.

## Findings (v0.4)

| # | Result | Where | Status |
|---|---|---|---|
| 1 | The exact symmetry group of a RoPE attention score is the per-plane commutant `aI + bJ`, not GL(r). | `formal/WeightRelations/Rope.lean`: `commutes_all_rope_iff`, `preserves_rope_family_iff`; witnesses at offsets 0 and 1 (`Witness.lean`) | **Lean-proved.** The group itself was stated first by Tran et al., arXiv:2606.17830, with a function-level converse. This repository gives a machine-checked proof. |
| 2 | With q/k biases, the executed logits are an augmented bilinear form. Its bias–bias entry is a weight-only positional kernel. | `Augmented.lean`: `augmented_rope_kernel_invariant`; [affine operators](docs/affine-operators.md) | **Lean-proved**; checked against native attention scores |
| 3 | QK-norm (Qwen3) shrinks the RoPE gauge: U(1) on planes whose q and k gains are both pair-symmetric, ±1 elsewhere. With ε > 0, score invariance forces orthogonality; at ε = 0 a non-orthogonal scale is a symmetry. | `QKNorm.lean`: `qknorm_gauge_iff`, `qknorm_gauge_of_offsets_zero_one`, `orthogonal_of_score_invariant`; [Qwen3 q/k norm](docs/qwen3-qk-norm.md) | **Lean-proved.** No prior statement found. |
| 4 | The residual stream's exact symmetry group is O(d), for any inner computation. A global scale is not a symmetry. | `Residual.lean`: `sublayer_gauge`, `stack_gauge`, `logits_gauge`, `orthogonal_of_sublayer_equivariant`, `scale_not_sublayer_symmetry` | **Lean-proved.** The forward direction is SliceGPT's computational invariance (Ashkboos et al., arXiv:2401.15024). The converse and the scale witness are new here. |
| 5 | Goedel-Formalizer-V2-8B (a Qwen3): 5 of 2,304 (layer, plane) pairs have a continuous gauge; all others only ±1. | [Qwen3 q/k norm](docs/qwen3-qk-norm.md) | Measured. The 5 may be bf16 coincidences. |
| 6 | Weights predict behaviour: the bias–bias kernel ranks previous-token heads on Qwen2.5-0.5B. | [preregistration](prereg/previous-token-bias.md), [result](results/previous-token-qwen25-05b.json), [write-up](docs/previous-token-experiment.md) | Registered before inspection. Spearman 0.32; 0 of 100 shuffled-plane controls as high (median 0.096); per layer −0.84 to +0.82. Modest, and not the best weight-only predictor: Li's `D_head` (arXiv:2607.06621), which reads only W_Q and W_K, ranks these heads better on the same model (0.59 against 0.32; difference +0.27, 95% CI 0.10 to 0.43). See the [comparison](li-head-ranking/README.md). |
| 7 | Qwen4-35B-A3B (released 2026-12-04): which results carry over, which do not, and a weight-only q/k-norm scan of its full-attention layers (0 of 320 rotary planes continuous). | [Qwen4](docs/qwen4.md), [scan](results/qwen4-35b-a3b-qknorm-scan.json) | Architecture from primary sources. Partial-RoPE and gated-output statements are derived and numerically checked, not yet in Lean. |
| 8 | Qwen3.8-27B (dense, Qwen3.5 architecture): the residual O(d) gauge carries (plain pre-norm residual, unlike Qwen4); 0 of 512 rotary planes continuous; stored q and k norm gains bit-identical on 2,038 of 3,072 position-free coordinates (Qwen4: 11 of 1,920). | [Qwen3.8](docs/qwen3.8.md), [scan](results/qwen3.8-27b-qknorm-scan.json), [gain equality](results/qwen3.8-27b-qknorm-gain-equality.json) | Residual carry-over derived and checked on a tiny model built from the Transformers implementation, not proved in Lean for this architecture. Gain equality measured; its explanation is partial. |

| 9 | Which attention heads can write a statement's first binder, `∀` or `∃`, in two models that translate mathematics into Lean, predicted from the weights before any sentence was run. A head's largest possible effect on the `∀`-against-`∃` logit ranks its measured effect in both models (Spearman 0.71 and 0.68). Most of that is overall head size: random word pairs do almost as well (medians 0.71 and 0.67). Separately, both models tend to choose the quantifier the sentence mentions first: with reversed wordings only 6 of 48 pairs come out right in either model, against 48 and 43 of 48 with aligned wordings. | [preregistration and results](prereg/binder-move-capacity.md), [sentences](prereg/binder-move-sentences.json), [Goedel](results/binder-move-w1-stats-goedel.json), [StepFun](results/binder-move-w1-stats-stepfun.json) | Goedel-Formalizer-V2-8B and StepFun-Formalizer-7B. By the registered rule the prediction is specific to the binder in both, in StepFun exactly at the limit (5 of 100 random word pairs reach it). A predictor with head size removed passes in Goedel and fails in StepFun. Direct effects only: nothing here is causal, and the models answered without their usual reasoning step. |

The Lean project (`formal/`) builds on Lean 4.35.0-rc3 and Mathlib `c55e6e786f`. Its 25 audited results use only
`propext`, `Classical.choice` and `Quot.sound`, with no `sorry`. See [formal/README.md](formal/README.md).

This repository's public history starts at v0.4. Findings 6 and 9 were registered (prereg committed before the model
was inspected, or before any sentence was run) in the private development repository that precedes it. Commit ids
quoted in `docs/`, `li-head-ranking/` and `prereg/binder-move-capacity.md` refer to that repository.

Measurements never certify mathematics here. Numerical records are exported with
`formal_status = not_submitted_to_lean`; only Lean certifies a claim.

## Reproduce

```sh
python -m pip install -e '.[dev]' && pytest -q        # tests needing the duckdb or oracle extras skip without them
cd formal && lake exe cache get && lake build && cd .. && python3 formal/check.py   # proofs + axiom audit
python examples/qwen4_qknorm_scan.py --out results/qwen4-35b-a3b-qknorm-scan.json  # 10 KB of ranged reads
python examples/qwen4_qknorm_scan.py --repo Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
    --out results/qwen3.8-27b-qknorm-scan.json                                    # 16 KB; same for qknorm_gain_equality.py
```

The previous-token experiment (finding 6) needs Qwen2.5-0.5B locally; see its write-up. The binder experiment
(finding 9) needs both formalizers in `checkpoints/`, `torch`, `transformers` and `accelerate`, and a 12 GB GPU for its
two measuring steps:

```sh
export PYTHONPATH=src
python examples/binder_move_capacity_seal.py && python examples/binder_move_alignment_seal.py   # CPU, minutes each
for step in prompts check run stats; do python examples/binder_move_w1.py $step goedel; done    # then stepfun
```

## The toolkit

A small **CPU-only** subsystem for local `safetensors` checkpoints. Its Qwen2/Qwen2.5 and dense Qwen3
**weight-only analysis** indexes tensors and computes QK/OV circuit singular values using *thin QR*, rather than
building `D×D` products. It folds learned RMSNorm weights into the reading matrices by default and records the
cosine/sine sectors of RoPE. It stores measurements in **SQLite** (stdlib, tested) or **DuckDB** (optional, for
Parquet export), plus optional **queryable raw weight rows** and a JSONL evidence adapter. It also executes a
[tiny two-layer MLP](docs/sql-execution.md) and a [Qwen2-style decoder block](docs/sql-transformer.md) in SQLite,
with inspectable SQL, intermediate rows, and QK/OV/RoPE operator views checked against independent NumPy references.

The [real Qwen2 oracle](docs/validation-qwen-oracle.md) also checks the SQL block against the unchanged Transformers
implementation and rejects deliberate RoPE/GQA/epsilon mutations. The Python package does not depend on the Lean
project, a training loop, or any external service.

`weight_relations.activations` is the one part that runs a model. It records the residual stream and each head's
linear write in an unchanged Transformers Qwen2 or Qwen3 model, on CPU or GPU, and `decomposition_check` measures how
well those pieces add up to what the model computed.

## Run it

```sh
python -m pip install -e '.[dev]'
pytest -q

# No real model required: a synthetic checkpoint end-to-end demo
python examples/make_demo.py

# Execute a tiny imported MLP using SQL joins, sums, and ReLU:
PYTHONPATH=src python examples/sql_mlp_demo.py

# GQA attention without/with plain RoPE, then a tiny decoder block:
PYTHONPATH=src python examples/sql_attention_demo.py
PYTHONPATH=src python examples/sql_decoder_demo.py

# Folded/unfolded QK, OV and RoPE sector SQL views:
PYTHONPATH=src python examples/sql_operator_demo.py

# Optional actual-implementation oracle and bias-aware bridge:
python -m pip install -e '.[oracle]'
PYTHONPATH=src python examples/qwen_oracle_demo.py
PYTHONPATH=src python examples/sql_affine_demo.py

# For local Qwen2.5 fp16/fp32 safetensors:
weight-relations ingest /path/to/model --db outputs/qwen.sqlite --model-id qwen25-05b --max-layers 2

# Compare the original projection-only measurements in the same database:
weight-relations ingest /path/to/model --db outputs/qwen.sqlite --model-id qwen25-05b --max-layers 2 --normalization unfolded

# Qwen2.5 original BF16 safetensors also require optional PyTorch:
python -m pip install -e '.[bf16]'

# To use DuckDB and Parquet:
python -m pip install -e '.[duckdb]'
weight-relations ingest /path/to/model --db outputs/qwen.duckdb --model-id qwen25-05b --max-layers 2
weight-relations parquet --db outputs/qwen.duckdb --out outputs/parquet

# Materialize selected raw vector rows (opt-in; default 32 rows):
weight-relations materialize /path/to/model --db outputs/qwen.sqlite \
  --model-id qwen25-05b --tensor model.layers.0.self_attn.q_proj.weight --max-rows 64

# Read-only evidence for a later formalization adapter:
weight-relations evidence --db outputs/qwen.sqlite --model-id qwen25-05b --out outputs/evidence.jsonl
```

No checkpoint downloads are performed. Checkpoint directory must have
`config.json` and `*.safetensors` files (either one file or a
`model.safetensors.index.json` weight map). Supports Qwen2-style layer
naming and grouped-query attention, including Qwen2.5-0.5B, and dense
Qwen3 (`model_type: qwen3`; Qwen3-MoE is rejected). RoPE support requires an
even head dimension, finite `rope_theta > 1`, and plain, unscaled
frequencies; other RoPE scaling schemes are rejected. Transformers 5 configs,
which store `rope_theta` inside `rope_parameters`, are read correctly.
For Qwen3 the per-head q/k RMSNorm gains are always folded into the QK
measurements, and each layer's gains are classified plane by plane in
`qk_norm_planes` against the proved gauge: see [Qwen3 q/k norm](docs/qwen3-qk-norm.md).
Hugging Face cache snapshots are symlinks into `blobs/`, which the path check
rejects; point `ingest` at a directory of hard links or copies instead.
Weights, databases and other large outputs are gitignored. Checkpoint shard
content is SHA-256 hashed by default for provenance (streaming; no added
GPU load). Use `--skip-shard-hash` only for quick exploratory scans.
Once an ID has unchecked measurements, later ingest under that ID is
rejected; use a new model ID for a checked scan or another normalization.
For an existing checked ID, reingest always verifies the content hash,
even if `--skip-shard-hash` is supplied. A catalog-only unchecked ID
(`--max-layers 0`, no measurements) may be reused, replacing its catalog.

`--normalization folded` is the default. It requires
`input_layernorm.weight`, and `post_attention_layernorm.weight` when
neuron statistics are requested. These vectors multiply the columns of
q/k/v and gate/up respectively; the original checkpoint catalog and raw
weight rows retain the stored values. `--normalization unfolded` measures
the original projection matrices. Both modes coexist under the same
model ID because measurement keys include normalization. Reingesting a
checked ID preserves provenance and updates the requested layers for
that mode.

## Query

```sql
SELECT model_id, layer, query_head, kv_head, normalization,
       effective_rank, stable_rank
FROM circuits
WHERE kind='qk' AND normalization='folded'
ORDER BY effective_rank ASC LIMIT 10;
```

The schema contains `models`, `tensors`, `operator_pairs`, `circuits`,
`rope_sectors`, `neurons`, and `weight_rows`. The `operator_pairs` table
describes the source slices, normalization tensor, and admissible
paired-factorization gauge. New QK circuits have
`scope='weight_only_rope_delta0'` and `relative_position=0`; their spectra
measure only the zero-relative-position member of the RoPE family.
`rope_sectors` records a frequency and cosine/sine spectral diagnostics
for every plane. OV circuits have `scope='weight_only_ov'`.

The full sector matrices determine the bias-free RoPE score family;
their stored singular values and norms are diagnostics, not complete
invariants of a head. `neurons` stores SwiGLU norms/cosines in the chosen
normalization convention. `rank` remains a numerical rank with an
explicit float64 tolerance; `structural_rank_bound` is a separate
dimension-only upper bound. See `examples/queries.sql`,
`docs/mathematical-scope.md`, and `docs/integration.md` for the definitions.

Opening a v0.1 database migrates existing measurements as `unfolded`.
Historical scope and local-product gauge statements are retained; old
rows are not relabelled as measurements of the RoPE family. Reingest the
checkpoint to obtain the new operator metadata and sector measurements.

## Where it fits

The [implementation plan](docs/implementation-plan.md) tracks completed
SQL execution/operator milestones and the separate Lean work, with acceptance
checks for each stage.

1. Numerical extraction/analysis produces bounded, traceable evidence.
2. The versioned operator IR records circuit definitions, normalization
   sources, admissible symmetries and transformation contracts.
3. A future adapter may attach records to a proof-tracking
   workflow. Only Lean should certify mathematical claims; measurements
   must not be auto-promoted to verified proofs.

## Current limitations

- This is a *prototype*, not a full transformer interpreter.
- BF16 analysis needs optional CPU PyTorch.
- Bias-aware functional contracts, quantized GGUF support,
  lineage joins,
  interval-certified spectral errors and a complete Lean bridge remain future work.
- SQL execution covers a tiny ReLU MLP and one supplied-input Qwen2-style
  decoder block, including GQA attention, plain RoPE, RMSNorm and SwiGLU.
  QK/OV/sector operator views support folded/unfolded normalization. Execution
  uses finite F32/F64 weights with float64 arithmetic, one sequence at a time;
  full-model inference and token generation remain future work.
  Bit-exact checkpoint ↔ SQL translation is available through
  the separate checkpoint import/export commands; selective JSON raw rows
  remain an inspection feature.
- SQLite numerical pipeline has automated tests. DuckDB export requires
  the optional dependency and should be CI-validated before production use.

Licensed under the Apache License 2.0 ([LICENSE](LICENSE)). To cite it: [CITATION.cff](CITATION.cff),
DOI [10.5281/zenodo.25583308](https://doi.org/10.5281/zenodo.25583308) (all versions) or
[10.5281/zenodo.25583309](https://doi.org/10.5281/zenodo.25583309) (v0.4.0). How it
was made: [PROVENANCE.md](PROVENANCE.md).

Contact: Brody, [Brody01728@gmail.com](mailto:Brody01728@gmail.com), ORCID
[0009-0007-8604-5996](https://orcid.org/0009-0007-8604-5996).

Synthetic tests use no externally licensed checkpoint weights. Files in `results/` hold derived numbers and
hashes, plus the few gain values they classify, from Qwen2.5-0.5B, Qwen4-35B-A3B and Qwen3.8-27B (all Apache-2.0), and
numbers derived from Goedel-Formalizer-V2-8B and StepFun-Formalizer-7B.

### Selected raw values (SQLite JSON1 or DuckDB JSON)

```sql
-- First scalar of each materialized weight row; only selected rows exist.
SELECT tensor_name, row_index, json_extract(values_json, '$[0]') AS first_weight
FROM weight_rows ORDER BY tensor_name, row_index LIMIT 20;
```

Raw rows are opt-in because storing all scalar values relationally is usually
an expensive reshuffle, not a useful default. Each stored row is a JSON float
array so SQL engines can query elements. Original BF16 values are converted to
exactly representable float32; dtype remains in the tensor catalog. This
is *not* a byte-for-byte lossless checkpoint conversion.
Materializing raw rows requires an ingested checkpoint with a verified
content fingerprint; unchecked IDs are rejected.

## Bit-exact checkpoint translation

Import a small checkpoint as scalar SQL rows, then restore its safetensors
shards using only the database:

```sh
weight-relations checkpoint-import /path/to/tiny-checkpoint \
  --db outputs/checkpoint.sqlite --model-id tiny-checkpoint
weight-relations checkpoint-export \
  --db outputs/checkpoint.sqlite --model-id tiny-checkpoint \
  --out outputs/restored-checkpoint

# Synthetic example, including BF16 and special floating-point bit patterns:
PYTHONPATH=src python examples/roundtrip_demo.py
```

The `checkpoint_weights` table has one row per scalar, with canonical
little-endian `value_bits` and a numeric `value` for inspection. It preserves
NaN payloads, signed zero, dtypes, and shapes; BF16 translation needs no
PyTorch. Raw shard headers and optional config/index files are retained too.
Export verifies tensor, file, and manifest hashes and publishes a new output
directory without overwriting existing files. This store is separate from
derived analysis and the selective JSON `weight_rows` table.

This explicit long-format conversion is intended for small models: 7B
weights would mean billions of SQL rows. See [the layout and round-trip
contract](docs/roundtrip.md) for supported dtypes, query examples, and exact
preservation limits. The [MLP reference](docs/sql-execution.md) and
[transformer/operator references](docs/sql-transformer.md) execute validated
numeric rows under a separate numerical agreement contract.
