# Registered: which heads can write the first binder, sealed from weights before any sentence is run

Registered 2026-11-22. At registration, no attention or activation of either model has been computed on any
sentence for this study. The capacities defined below have not been computed. The tokenizer facts in §2 were
measured before writing, on the listed strings only.

*Public copy.* The registration and its addenda were committed in the private development repository before the steps
they describe were run. This copy keeps their predictions, statistics, reading rules and results as written. References
to unpublished files and work were taken out, and the sentences and prompt templates now come from this repository.
Commit ids refer to the private one.

## 0. The question

What in a frozen formalizer, a language model trained to translate mathematics into Lean, carries the choice of the
first binder, `∀` against `∃`? The second, independently trained formalizer checks that the answer is not specific to
one model. The formalizers' own choices are baseline rows, not the subject.

W0 (this seal, weights only) comes first. W1 (sentences) follows only after a separate experiment on the same sentences
has been sealed and read.

## 1. Decisions (2026-11-22)

1. Seal the weight-only predictions now and run the sentences later.
2. The sentences include reversed wordings from the start (§4, Items).
3. Score the probability of the complete move exactly as it would be written, including its spacing.

**Reading of 3.** A move is complete when it is followed by a token that begins with whitespace.
This term excludes `∀ᶠ`, `∃ᶠ` and `∃!`, which share the move's tokens and then continue.

## 2. Frozen inputs and measured token facts

| | Goedel-Formalizer-V2-8B | StepFun-Formalizer-7B |
|---|---|---|
| snapshot | `fe2d362d899601abe79d7d5e95eaa7fe9883a0cb` | `fb0dc612761fecd64ebbc489c2a3417e9ea01968` |
| architecture | qwen3: 36 layers, 32 query / 8 KV heads, head_dim 128, D 4096 | qwen2: 28 layers, 28 / 4, head_dim 128, D 3584 |
| attention extras | q/k RMSNorm, no biases | q/k/v biases, no q/k norm |
| local path | `checkpoints/goedel-formalizer-v2-8b/` (hard links) | `checkpoints/stepfun-formalizer-7b/` (hard links) |
| `tokenizer.json` sha256 prefix | `aeb13307a71acd8f` | `88145e3c3249adc2` |

The tokenizer files differ (vocabulary sizes 151,669 and 151,665), but every id below is the same in both:

- `" ∀"` → `[54700]`; `" ∃"` → `[11995, 225]`; `" ∀ x"` → `[54700, 856]`; `" ∃ x"` → `[11995, 225, 856]`.
- `" ∀ᶠ"` → `[54700, 149007]`; `" ∃ᶠ"` → `[11995, 225, 149007]`; `" ∃!"` → `[11995, 225, 0]`.
- After Lean indentation the move tokens are unchanged: `":\n  ∀ x"` → `[510, 220, 54700, 856]`.
- 60 of the 67 symbols in U+2200–22FF written with a leading space start with 11995 (space + bytes E2 88), each
  followed by one second token. The 59 second tokens other than 225 (∃) are distinct. Call that set `C`. The single
  tokens are `∀ ∈ − ∧ ≠ ≤ ≥`.

**Stop rule.** If either tokenizer gives other ids for any string above when the seal runs, stop and report.

## 3. W0: the weight-only predictor

**Notation (per model).**
- `γ_ℓ`: layer ℓ's input RMSNorm gain. `γ_f`: the final norm gain. `W_U`: `lm_head.weight`.
- `W_O,h`: the `D × 128` column block of `o_proj` for query head `h`.
- `W_V,g`: the `128 × D` row block of `v_proj` for its KV head `g`, with GQA mapping as in `spectral.gqa_kv_head`.

**The head's write map.** `M_h = W_O,h W_V,g diag(γ_ℓ)` is the linear part of what head `h` adds to the residual
stream per unit of attention-weighted normalised input. StepFun's `v` bias adds the constant `W_O,h b_v,g`, because
attention rows sum to 1. That constant is the same for every prompt at a position, so it cancels exactly in W1's
paired differences. It is excluded here.

**Capacity of head h for a vocabulary direction d:**

    c_h(d) = ‖ (γ_f ⊙ W_Uᵀ d)ᵀ M_h ‖₂

This is the largest direct change in the logit contrast `d` per unit of normalised input, before the final norm's
division (a positive scalar shared by all heads at a position).

**Registered directions:**
- position s1 (the move's first token): `d1 = e_54700 − e_11995` (`∀` against `∃`'s first token);
- position s2 (after the prefix 11995, on the `∃` candidate): `d2 = e_225 − mean_{t ∈ C} e_t` (`∃`'s completing
  byte against the other 59 completions).

**Prediction.** Per model and position, rank every head by `c_h(d_s)`. Break ties by layer, then head. The top
`ceil(0.10 · n_heads)` are the predicted heads: Goedel 116 of 1,152, StepFun 79 of 784.

**Controls, sealed with the prediction:**
- **Direction-free (the vacuity witness).** `f_h = ‖diag(γ_f) M_h‖₂`, the spectral norm, computed by thin QR
  (`spectral.thin_singular_values`). If it predicts W1 as well as `c_h(d_s)`, the binder-specific claim is
  vacuous.
- **Random directions.** `c_h(e_a − e_b)` for 100 token pairs. The pool is every id below 151,643 that decodes
  (both tokenizers, same string) to a space followed by 1–12 ASCII letters. Pairs are drawn from the sorted pool
  with `numpy.random.default_rng(20261122)`, two distinct ids per pair, and are the same for both models.

**Symmetries the predictor must respect, checked by tests on synthetic arrays before the seal:**
- residual rotations `Q ∈ O(D)` on the folded forms (`W_U diag(γ_f) ↦ ·Qᵀ`, `W_O,h ↦ Q W_O,h`,
  `W_V,g diag(γ_ℓ) ↦ ·Qᵀ`);
- the OV gauge per KV group (`W_V,g ↦ A W_V,g`, `W_O,h ↦ W_O,h A⁻¹` for each `h` in the group, `A ∈ GL(128)`);
- head relabelling.

Qwen3's q/k norm does not enter (OV only). **Vacuity witness for the invariance test:** a coordinate readout of
the same write (the index of its largest entry) must change under a random `Q` while `c_h` does not.

**Seal output.**
- `results/binder-move-capacity-seal.json`, committed before W1 exists. It holds, per model: `c_h(d1)`, `c_h(d2)`,
  `f_h`, rankings, predicted heads, the token facts, the control pairs, and the sha256 of each checkpoint, config,
  tokenizer and source file.
- The 100 × heads control capacities, which are recomputable, go to `outputs/binder-move-capacity/` (ignored).
  Their sha256 is recorded in the seal.
- CPU, float64 arithmetic from the stored BF16 weights, under a 10 GB memory cap. No forward pass and no sentence
  input.

```sh
PYTHONPATH=src python examples/binder_move_capacity_seal.py
```

## 4. W1: the test, registered now, run later

- **Items.** The held-out sentences, in aligned and in reversed wording. Development sentences are not used in the
  statistics. Both are in `prereg/binder-move-sentences.json`, which also says who wrote them and how they were checked.
  - A pair is one relation under the two quantifier orders, `∀ x, ∃ y` and `∃ y, ∀ x`.
  - Aligned (N): the sentence's first quantifier word is the statement's outer quantifier. Reversed (V): the sentence
    opens with the other one and still means the same statement, as in "There is, for every ε > 0, a δ > 0 such that …".
- **Move score (decision 3).** For each prompt `x` and candidate `m ∈ {∀, ∃}`, teacher-forced for both candidates
  on every prompt:

      log P(m | x) = Σ log P(tokens of m as written | x, earlier tokens) + log P(next token begins with whitespace | x, m)

  with `∀ = [54700]` and `∃ = [11995, 225]`.
- **Prompt.** Each model's own formalizer prompt, with the assistant text ending at the statement's `:`. The exact
  template is fixed in an addendum before W1 runs. If the move does not tokenize as in §2 in that context, stop and
  report.
- **Per-head measurement.** The direct contribution of head `h`'s output at s1 to the `d1` logit contrast, and at
  s2 (`∃` candidate) to `d2`. It passes through `γ_f` and the final norm's RMS at that position.
  `Δ_h(s) = mean over pairs of [member ∀∃ − member ∃∀]`. The ranked quantity is `|Δ_h(s)|`.
- **Inference.** One model at a time, with 8-bit weights and activations in float16 (Goedel) and float32 (StepFun).
- **Statistics, per model and position, on aligned and reversed wording separately and pooled:**
  - Spearman of `c_h(d_s)` against `|Δ_h(s)|`;
  - mean `|Δ_h(s)|` for the predicted heads against the rest;
  - the same Spearman with `f_h`;
  - the same Spearman with each of the 100 random-direction capacities, and how many are at least as high.
- **Registered reading.**
  - In a given model and position, the prediction is **binder-specific** if its Spearman exceeds `f_h`'s and at
    most 5 of the 100 random-direction Spearmans reach it.
  - The relationship **holds in two models** if that reading holds at s1 in both models on pooled items. s2 and
    the per-wording splits are reported the same way.
  - Negative or uninformative results are kept. No score, direction or control changes after W1 is seen.
- **Baseline rows, no prediction.** Each model's paired flip on move scores (both members of a pair ranked right),
  split by wording. These rows are for comparison, not claims about the formalizers.

## 5. Limits

- Capacity is an upper bound on a head's direct effect, not a measure of use.
- Only the direct path is measured. Nothing is ablated or patched, so nothing here is causal.
- Heads are not identified across models. The two models are compared only through §4's statistics.
- W0 reads the BF16 weights; W1 runs on 8-bit weights. The difference is a stated limit, not corrected.
- Heads are dependent and the item set is small. The counts are descriptive, not significance tests.

## 6. Addendum W0b: a scale-free predictor (2026-11-22; registered before any sentence run)

**Why.** After the W0 seal (`3448060`) and before W1, the sealed rankings were compared with their own controls,
from weights only:

| | Goedel | StepFun |
|---|---:|---:|
| Spearman, `c(d1)` against the 100 random-contrast capacities (median) | 0.995 | 0.986 |
| Spearman, `c(d1)` against `f_h` | 0.982 | 0.936 |
| predicted heads shared with `f_h`'s top set | 97 / 116 | 63 / 79 |
| layers containing the predicted heads | 30–35 | 18–27 |

Capacity measures head scale, not direction. W0's reading rule guards against a false positive, but it leaves
the test little room. W0 stays as sealed and is reported as registered.

**Two corrections to W0, found while writing this addendum:**
1. **`f_h` depends on where `γ_f` is written.** `f_h = ‖diag(γ_f) M_h‖₂` places the final gain on the write side.
   Folding `γ_f` into `W_U` changes no output; it leaves `c_h` unchanged but changes `f_h`.
   - The parameterization-invariant direction-free norm is `f°_h = ‖M_h‖₂`. The residual stream is measured in
     its Euclidean metric (the one RMSNorm uses), with every gain folded into its reader.
   - W0 is reported against both `f_h` (as sealed) and `f°_h`. Where they disagree, both are stated.
2. **The `v` bias does not cancel in W1's per-head measurement.** W1 divides each member's head output by that
   member's own final-norm RMS `ρ`, so `W_O,h b_v,g (1/ρ_A − 1/ρ_B)` remains. W1 therefore measures each head's
   **linear part**, its write minus the constant `W_O,h b_v,g`. This applies to W0's statistics and to W0b's. It
   replaces §3's sentence "it cancels exactly in W1's paired differences".

**Predictor.** With `r_d = γ_f ⊙ W_Uᵀ d` (the folded reader of the contrast):

    α_h(d) = c_h(d) / (‖r_d‖ · f°_h)  ∈ [0, 1]

- `α_h(d) = 1` exactly when `r_d` lies along the top left singular vector of `M_h`.
- It is invariant under residual rotations, the OV gauge per KV group, head relabelling, and the folding of `γ_f`
  and `γ_ℓ` (tested on synthetic arrays before the seal). `f_h` is the vacuity witness for the folding test: it
  changes.
- Prediction: per model and position, the top `ceil(0.10 · n_heads)` by `α_h(d_s)`, with ties broken by layer,
  then head. Controls: `α_h(e_a − e_b)` for the same 100 pairs, and `f°_h` itself.

**The W1 measurement it is tested against.**
- `o_h(x, s)` is the linear part of head `h`'s write to the residual at position `s`, and `ρ(x, s)` is the final
  norm's RMS there.
- `δ̄_h(s)` is the mean over pairs of `o_h(x_∀∃, s)/ρ(x_∀∃, s) − o_h(x_∃∀, s)/ρ(x_∃∀, s)`.
- The measured alignment is `β_h(s) = |r_{d_s}ᵀ δ̄_h(s)| / (‖r_{d_s}‖ ‖δ̄_h(s)‖)`: the cosine between the head's
  mean paired write and the contrast's reader.

**Statistics (per model and position; aligned, reversed and pooled):**
- Spearman of `α_h(d_s)` against `β_h(s)`;
- mean `β` for the predicted heads against the rest;
- Spearman of `f°_h` against `β_h(s)`, a check that scale is removed;
- the Spearman of each of the 100 `α_h(e_a − e_b)` against `β_h(s)`, and how many are at least as high.

**Reading.**
- Scale-free binder-specific in a model and position if Spearman(`α`, `β`) is greater than both 0 and
  Spearman(`f°`, `β`), and at most 5 of the 100 random-contrast `α`s reach it.
- It holds in two models if that is true at s1 for pooled items in both.
- W0's and W0b's readings are reported side by side. Neither replaces the other.

**Seal.**
- Output: `results/binder-move-alignment-seal.json`.
- The script recomputes `c_h` for every direction. If any value differs from the W0 seal or its control arrays by
  more than 1e-12 (relative), stop.
- The 100 × heads control alignments go to `outputs/binder-move-capacity/` (ignored), with their sha256 in the
  seal.

```sh
PYTHONPATH=src python examples/binder_move_alignment_seal.py
```

## 7. State on 2026-11-22, after the W0b seal (no sentence has been run)

**Seals.**
- W0 `3448060`: `results/binder-move-capacity-seal.json`, sha256 `b3f1b491…c95f5d`.
- W0b `070a656`: `results/binder-move-alignment-seal.json`, sha256 `f0f449da…b9ac38`.
- Both were checked from a separate process against the explicit `D × D` products in torch, with relative error
  ≤ 2.4e-15.

**Weight-level description of the W0b predictor** (computed after its seal; describes the predictor, not a result):

| | Goedel | StepFun |
|---|---:|---:|
| Spearman, W0 `f_h` against `f°_h` (correction 1 changes little) | 0.996 | 0.987 |
| Spearman, `α(d1)` against `f°_h` (scale removed) | 0.058 | −0.081 |
| predicted heads shared with W0's capacity set | 15 / 116 | 14 / 79 |
| layers containing the predicted heads | 0–34 | 0–27 |
| median `α(d1)`; median random-contrast `α` | 0.097; 0.096 | 0.104; 0.105 |
| Spearman, `α(d1)` against the 100 random-contrast `α`s (median, range) | 0.850 (0.740–0.880) | 0.834 (0.732–0.850) |
| predicted heads shared with a random-contrast `α`'s top set (median; chance ≈ 12 and 8) | 56 / 116 | 42 / 79 |
| heads where `α(d1)` exceeds all 100 random `α`s (exchangeable chance ≈ 11.4 and 7.8) | 22 | 12 |

- **Scale is gone, but a second shared factor remains.** A head that aligns with one vocabulary contrast tends to
  align with any of them. This is a property of the head: how much of its write lies where the unembedding reads.
- §6's reading rule compares against exactly these 100 random-contrast `α`s, so a binder-specific reading has to
  beat that factor. No further normalisation is registered. Using the controls as a normaliser would remove them
  as controls.

**Owed before W1:** an addendum, docs only, with each model's prompt template, ending at the statement's `:`; a check that
the moves tokenize as in §2; the hook points for each head's linear write and for `ρ`; a check of the per-head
decomposition against a tiny random Qwen2 and Qwen3 from `transformers`.

## 8. Addendum W1 (2026-11-29; registered before any sentence run)

This fixes what §4 left to an addendum and changes §4's precision. Nothing in W0, W0b or §4's statistics and reading
changes.

**8.1 Prompts.** Both model cards' prompts, verbatim, with the theorem name `step2_statement` and the required header
`import Mathlib` alone. `user_text` in `examples/binder_move_w1.py` writes them.
- **Rendering:** Goedel: its chat template. StepFun: the card's system line, the chat template, and the `<think>`
  prefix, with exactly one beginning-of-sequence token.
- **Assistant text, forced, ending at the statement's `:`:**
  - Goedel: `` <think>\n\n</think>\n\n```lean4\nimport Mathlib\n\ntheorem step2_statement : ``
  - StepFun: `` \n\n</think>\n\n```Lean4\nimport Mathlib\n\ntheorem step2_statement : `` (after the template's
    `<think>`; the fence spelling follows each card)
- **The empty think block is a choice, and a limit.** Both models normally reason before writing Lean. An empty block
  puts the binder decision at the statement's `:`, where the heads are measured. It also takes the models off their
  usual reasoning-first path. Letting each model reason first was rejected: its reasoning could already contain the
  formula, so the move could be copied rather than decided at `s1`.
- **Items:** the held-out N and V sentences (96 + 96; 48 + 48 pairs).

**8.2 Tokenization in context, a stop rule (extends §2's).** For every prompt and both candidates, the tokens after the
forced assistant text must be exactly `[54700]` (`" ∀"`) or `[11995, 225]` (`" ∃"`). The text before the move must
tokenize identically for the two candidates (no merge across the `:`). Any other outcome is a stop, reported with the
offending item.

**8.3 Precision (replaces §4's "8-bit weights and activation dtypes …").**
- **Change:** both models in **bfloat16** weights and activations. Eager attention, with the harness's hooks
  (`src/weight_relations/activations.py`, `246fa73`). Layers that do not fit in 11 GiB of VRAM are held in host RAM
  (accelerate `device_map` with `max_memory`).
- **Why:** under LLM.int8, Σ_h o_h differs from the model's own int8 `o_proj` output by up to 2.5e-2 relative (Qwen2.5-0.5B,
  2026-11-28), because of activation quantization. No run is made with a stated 2.5% gap.
- **Hard check before W1 (bf16):** the harness's decomposition check (Σ heads + constants against `o_proj`, and logits
  against `W_U(γ ⊙ x / ρ)`), on Qwen2.5-0.5B and on layers 0 and the last layer of each formalizer, on the first 8
  development prompts.
  - **Prediction:** relative error ≤ 1e-2 (bf16 unit roundoff 3.9e-3, summed over the heads).
  - Above 1e-2 is a stop, reported. There is no fallback to 8-bit.
- **Consequence:** §5's limit "W0 reads the BF16 weights; W1 runs on 8-bit weights" no longer applies. Both read bf16.

**8.4 Run conditions.** One model at a time, with a 14 GB memory limit on the process. Goedel is about 16.4 GB in bf16,
so about 6 GB of it sits in host RAM.

## 9. W1 results (2026-11-30)

Run as registered in §4, §6 and §8: bf16, both models, held-out N 96 + V 96, one model at a time. Code `5badf6b`; records `results/binder-move-w1-{check,run,stats}-{goedel,stepfun}.json` (`cb306b7`, `5b793e3`,
`89317f2`, `4177e55`).

**Gates.**
- §8.2: no stop in either model. StepFun's single BOS is prepended explicitly: under transformers 5.9 its tokenizer
  adds none despite `add_bos_token`.
- §8.3, all decided cells ≤ 1e-2:

  | | heads | logits |
  |---|---:|---:|
  | Qwen2.5-0.5B (all layers) | 3.7e-3 | 3.6e-3 |
  | Goedel (layers 0, 35) | 2.3e-3 | 2.4e-3 |
  | StepFun (layers 0, 27) | 3.6e-3 | 3.7e-3 |

  Over all layers, the host-offloaded ones included, the heads error is ≤ 3.6e-3.
- The readers rebuilt from the stored weights equal the W0b seal's (relative drift ≤ 2.2e-16).

**Readings at s1** (Spearman; "≥" = random contrasts out of 100 that reach it):

| | W0: c vs \|Δ\| | f | f° | random median | ≥ | W0b: α vs β | f° | random median | ≥ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Goedel N | 0.747 | 0.717 | 0.722 | 0.742 | 1 | 0.133 | 0.093 | 0.063 | 0 |
| Goedel V | 0.679 | 0.648 | 0.656 | 0.673 | 2 | 0.133 | 0.091 | 0.051 | 0 |
| **Goedel pooled** | **0.713** | 0.682 | 0.690 | 0.706 | **0** | **0.108** | 0.064 | 0.032 | **0** |
| StepFun N | 0.655 | 0.591 | 0.606 | 0.646 | 2 | 0.102 | 0.085 | 0.034 | 0 |
| StepFun V | 0.659 | 0.595 | 0.615 | 0.651 | 5 | 0.082 | 0.057 | 0.018 | 0 |
| **StepFun pooled** | **0.678** | 0.629 | 0.649 | 0.672 | **5** | **0.013** | 0.042 | −0.050 | **0** |

**Registered readings.**
- **W0 (§4): holds in two models.** Pooled s1 is binder-specific in Goedel (0/100) and in StepFun, where 5/100 is
  exactly the limit. The readings against `f_h` and `f°_h` agree in every cell.
  - The margin over the random-contrast median is small (0.007 and 0.006). As §6 found from weights, capacity is
    mostly head scale.
- **W0b (§6): does not hold in two models.**
  - Goedel pooled s1: scale-free binder-specific.
  - StepFun pooled s1: not (0.013 < f° 0.042), although its N and V cells each pass.
- **s2, both readings:** W0 fails in both models (20–75/100 reach it). W0b holds in every Goedel cell and fails in
  every StepFun cell.
- **Baseline rows (paired flip on the models' own move scores):** Goedel N 48/48, V 6/48; StepFun N 43/48, V 6/48.

**Descriptive, not registered (computed after the readings).** At s1 the per-head paired contribution Δ_h has
opposite signs in the two wordings: the Pearson correlation of Δ_N against Δ_V over all heads is −0.69 (Goedel) and −0.45
(StepFun).
- The ∀∃ member of an aligned (N) pair opens with a universal phrase. The ∀∃ member of a reversed (V) pair opens with
  an existential one.
- So the heads' paired writes follow which quantifier the wording states first, and pooling N with V cancels part of
  each head's signal. That is how StepFun's W0b fails pooled while passing in N and V.
- The baseline rows say the same at the output: with reversed wordings both models choose the first-stated
  quantifier (6/48).
- This is a description of these items, under §8.1's empty think block, and it is not a registered claim.

**Limits added.** §5 stands; heads are dependent and the item set is small, so the counts are descriptive. The
empty think block (§8.1) puts the decision at `:` and takes both models off their reasoning-first path.
