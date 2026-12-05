# Registered first-contact experiment: content-independent previous-token bias

Registered 2026-11-13 before pretrained weights, head rankings or text attention
outputs were inspected. This experiment follows the real-implementation oracle,
augmented-operator and general commutant work. It is an exploratory test on one
model and a small fixed corpus, rather than a language-model benchmark.

## Frozen choices

- Model: the base `Qwen/Qwen2.5-0.5B` checkpoint, resolved to an immutable Hub
  revision before downloading. Record that revision, config and weight-file
  SHA-256 hashes, tokenizer hashes, installed Transformers/Torch versions,
  source hashes, device and arithmetic dtype. No remote model code is enabled.
- Data: the eight original passages in `prereg/previous-token-texts.json`.
  Record their file hash. Tokenize each independently without adding special
  tokens, and retain its first 128 tokens. A passage shorter than 128 tokens is
  reported as an exclusion, not replaced or extended after attention is seen.
- Inference: CPU, evaluation mode, eager attention, no cache or generation,
  float32 computation from the stored pretrained weights. One passage is
  processed at a time; no scalar-SQL conversion of the pretrained model.
- Model/data eligibility is fixed before hooks run: Qwen2 architecture, plain
  split-half RoPE and usable q/k biases. If the selected model violates this
  scope, stop and report the mismatch. Missing q/k bias means an exact zero
  vector; a flat bias-only predictor is an uninformative result, not a reason
  to select another model, score or corpus.

## Predictor, fixed before text inference

For query head h and its shared KV head, use the last/last entries of its
augmented cosine/sine sector matrices, equivalently the original bias vectors:

    p_h(delta) = b_qh^T R(delta) b_kg
               = sum_j [a_hj cos(delta theta_j) + s_hj sin(delta theta_j)].

The sign is `delta = key_position - query_position`. The common positive
attention scaling `1/sqrt(head_dim)` can be reported but does not affect this
within-model ranking. This is an additive pre-softmax component; the remaining
content and cross terms can dominate it.

Evaluate offsets `{-32, ..., -1}`. The previous-token peak margin is

    margin_h = p_h(-1) - max(p_h(delta) for delta in {-32, ..., -2}).

Rank all layer/query-head pairs by descending margin, breaking ties by layer
then head. The top `ceil(0.10 * number_of_heads)` are the predicted
previous-token heads. Also report how many heads have a nonnegative margin.
Save coefficients, curves, margins, ranking, selected heads and hashes in a
prediction seal **before** any corpus attention forward pass. No parameter
fitting or new score is permitted after that seal.

## Observations and comparison

Capture actual Transformers eager attention probabilities with hooks. For each
head, average `attention[query, query-1]` over query indices 32 through 127 and
over all eligible passages with equal weight per passage. The softmax includes
all available causal keys, including self. Do not renormalize over the 32
offsets used to define the predictor.

Primary descriptive measures:

1. Spearman rank correlation (average ranks for ties) between margin and mean
   previous-token attention mass across all heads.
2. Mean previous-token mass in the predicted top decile versus the remaining
   heads, and their difference.

Report per-layer results as secondary descriptions. No significance threshold
determines success. Heads within a layer/model and tokens within a passage are
dependent; these numbers do not establish a population claim or causality.
If either vector is constant, report correlation as undefined, with its reason.

## Control

Before inference, generate 100 controls with NumPy generator seed `20261113`.
For each control and each head, permute the paired `(a_hj, s_hj)` plane
coefficients together against the fixed frequency list, then recompute the
same margin. Preserve coefficient pairs and plane count. Apply every control
ranking to the same observed attention masses; no extra forward pass is used.
Report the control correlations, their median/range, and the fraction at least
as large as the observed correlation. This is a descriptive shuffled-plane
control, not a calibrated independent-head hypothesis test.

## Completion record

Keep a source-controlled report with the revision, hashes, measured results,
eligibility/exclusions, precision limits and negative outcomes. Ignored local
artifacts retain the full prediction seal, token IDs, head measurements and
controls. A failed or uninformative prediction remains the result. This work
does not expand SQL execution to BF16 or certify a model with Lean.
