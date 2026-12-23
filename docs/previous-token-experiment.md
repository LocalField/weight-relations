# First pretrained test: previous-token bias

The protocol and original eight passages were committed as `a872978` before
pretrained weights or attention outputs were inspected. The full frozen
definitions are in [the preregistration](../prereg/previous-token-bias.md).

The selected base model is `Qwen/Qwen2.5-0.5B`, downloaded directly from
Hugging Face at immutable revision
`060db6499f32faf8b98477b0a26969ef7d8b9987`. Seven model/tokenizer/config
files total **999,586,188 bytes**. Their SHA-256 hashes are recorded in the
ignored checkpoint directory's `source-revision.json`; the experiment checks
them before loading. No downloaded Python model code is enabled.

## Predictor

For each query head, the q/k bias vectors determine the augmented sector's
bias–bias entry:

    p_h(delta) = bq_h^T R(delta) bk_g.

Evaluate offsets -32 through -1. Rank heads by the margin between `p_h(-1)`
and the largest value at offsets -32 through -2. The top ten percent, with
fixed layer/head tie breaking, are the predicted previous-token heads.
Save the coefficients, margins, curves, selected heads, 100 paired-plane
shuffle controls and token IDs in a hashed prediction seal before any corpus
forward pass.

Observe actual native eager-attention probabilities with module hooks. For
each head, average previous-token mass over query indices 32 through 127 in
each 128-token passage and then equally across eligible passages. Report
Spearman correlation, top-decile versus remaining mass, and the registered
shuffled-plane control. An uninformative or negative result is retained.

This is an additive content-independent pre-softmax term, not a guarantee of
attention preference. Content/cross terms, masks and softmax may dominate.
The corpus is small and the heads are dependent; this is descriptive first
contact with one pretrained model, not a population or causal claim.

## Run boundaries

```sh
# Explicit network operation, separate from the experiment:
HF_HUB_DISABLE_XET=1 python examples/download_previous_token_model.py

# Local computation, using only the pinned checkpoint already on disk:
PYTHONPATH=src python examples/previous_token_experiment.py
```

The second command sets Hugging Face/Transformers offline mode and uses
`local_files_only=True`. Inputs, token IDs, weights, hooks, prediction seals
and results stay on the execution machine. It does not call a hosted
inference service.

Computation is CPU float32, evaluation mode, no generation or KV cache, and
one passage at a time. Two Torch threads are used. The original stored
pretrained dtype does not extend SQL execution to BF16: no large checkpoint
is converted into scalar SQL rows. Numerical and Lean proof contracts remain
separate.

The experiment creates a fresh ignored `outputs/previous-token/run-*` directory.
It prints the prediction-seal path/hash before the first model forward, reports
passage progress, and retains `prediction-seal.json` and `result.json`.
Those artifacts record versions/source hashes, provenance, eligibility and
exclusions, every head observation, controls and the registered summary.

## Measured result — 2026-11-13

The general Lean stage passed and was committed as `f3ce50d` before this run.
The experiment then completed offline in
`outputs/previous-token/run-lbvljjeo` on all eight registered passages, with
no exclusions. There are 336 heads and 768 observed query positions per head.
The saved prediction seal precedes every corpus forward and retains SHA-256
`384e48f2e343066841c8d8d9d7f31684c9a10ae59756328b10ef708b9e648315`.

| Registered measure | Result |
| --- | ---: |
| Spearman correlation: margin versus previous-token mass | 0.3199237 |
| Predicted heads (top decile, rounded up) | 34 |
| Mean previous-token attention, predicted heads | 24.8509% |
| Mean previous-token attention, remaining heads | 5.6235% |
| Difference | 19.2273 percentage points |
| Heads with nonnegative previous-token peak margin | 107 of 336 |
| Median shuffled-plane control correlation | 0.0955741 |
| Shuffled correlation range | -0.0202476 to 0.2265196 |
| Controls at least as correlated as the registered predictor | 0 of 100 |

The registered predictor is associated with higher previous-token attention
on this corpus, and exceeds the 100 shuffled-plane controls. The `0 of 100`
control count is descriptive, not a zero p-value or an independent-head
significance test. Per-layer correlations are heterogeneous: for example,
layer 11 has correlation about -0.837, while layer 22 is about 0.815. The
all-head association is not a claim that every layer follows the predictor.

The [source-controlled result](../results/previous-token-qwen25-05b.json)
contains model/file hashes, source/corpus/protocol hashes, every head's margin
and measured mass, selected heads, all control correlations and per-layer
results. Ignored artifacts preserve the complete coefficients, curves,
control margins, token IDs and passage-level observations. The run used two
CPU threads and a 14 GiB process address-space limit. No hosted inference,
token generation or large-model SQL conversion was involved.

**Later comparison (2026-12-05).** Li's weight-only score `D_head` (arXiv:2607.06621) ranks previous-token
heads better than this predictor on the same model and detector: 0.585 against 0.320, difference +0.265
(95% CI 0.100 to 0.433). The result above stands as registered, but it is not the best weight-only
predictor of these heads. See [the comparison](../li-head-ranking/README.md).

An independent artifact audit reproduced the ranking, selected heads,
equal-passage means, primary statistics, tokenization and all 100 controls.
It verified seven model files and decoded all 48 q/k bias tensors directly
from the original safetensors payloads. Model, source, corpus, protocol and
seal hashes match. Raw attention tensors were not retained; the 96-query
reduction is checked through its hashed hook source, while saved passage
means and aggregate statistics are recomputed independently.
