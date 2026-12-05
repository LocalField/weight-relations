# Bias-aware Qwen2 operators

`run_operator_views(..., bias_mode="augmented")` joins the operator-view and
executed-attention contracts by adding one constant coordinate. The default
`bias_mode="none"` retains the existing bias-free shapes and semantics.

For a residual vector x, define `z = x / sqrt(mean(x*x) + epsilon)`. In folded
mode the reading factors are

    Qtilde = [Q diag(gamma) | bq]
    Ktilde = [K diag(gamma) | bk]
    Vtilde = [V diag(gamma) | bv].

They act on `[z, 1]`. Unfolded factors omit gamma and act on `[gamma*z, 1]`.
The q/k/v biases are included exactly once, after the learned normalization
weights. A missing bias tensor contributes exact zero; present bias tensors
receive the same hash, shape and numeric-cache checks as weights.

## Shapes and execution identity

For residual dimension D and head dimension r:

| Stage | Per-query-head shape |
| --- | --- |
| `qk` | `(D+1) x (D+1)` |
| `cosine`, `sine` | `(r/2) x (D+1) x (D+1)` |
| `ov` | `D x (D+1)` |
| `bias_cosine`, `bias_sine` | `r/2` |

The complete augmented sectors reconstruct the pre-softmax score:

    score(m,n) = [z_m,1]^T sum_j(
        cos((n-m)*theta_j) C_j + sin((n-m)*theta_j) S_j
    ) [z_n,1] / sqrt(r).

Use the unfolded input convention instead when selecting unfolded operators.
These are the unmasked scores; the causal mask and softmax remain separate
execution stages. The augmented OV matrices reconstruct attention outputs
using the observed attention probabilities and the same augmented inputs.
The global output-projection bias is returned as `output_bias` and added once
after summing heads; it is not duplicated in every head's OV matrix.

The affine path has query version `sql_affine_operator_views_v1`, IR label
`operator_ir_affine_v1` and affine-specific scope strings. It does not relabel
stored legacy bias-free measurements or silently change the evidence adapter.

## Bias-only offset term

The last/last entries of each C/S sector give `a_hj` and `s_hj`. They define

    p_h(delta) = sum_j [a_hj cos(delta theta_j) + s_hj sin(delta theta_j)]
               = bq_h^T R(delta) bk_g.

This is the content-independent additive logit component before attention's
`1/sqrt(r)` scale. It is not a guarantee of attention preference: content,
cross terms, masking and softmax can dominate. The registered experiment in
`prereg/previous-token-bias.md` tests a prediction based on it.

```python
from weight_relations.operator_views import run_operator_views

operators = run_operator_views(
    "checkpoint.sqlite", "tiny-real-affine",
    query_heads=4, kv_heads=2, head_dim=4,
    normalization="folded", bias_mode="augmented",
    offsets=list(range(-32, 0)),
)
curves = operators["stages"]["position_bias"]
```

Offsets are explicit signed integers in the supported exact range. The result
records their order, the constant-coordinate index, normalization input
convention, bias tensor names, scopes and output-bias application rule.

## Gauge and validation

The same head-space transformation acts on complete augmented factors:
`Qtilde -> A Qtilde`, `Ktilde -> A^(-T) Ktilde`. Thus q/k biases transform
with their projection rows, with a common A for each shared GQA group. Under
the plain RoPE commutant this preserves every sector and positional kernel.
For OV use `Vtilde -> A Vtilde`, `O -> O A^(-1)`; global output bias is unchanged.

Fifteen affine acceptance cases and twenty legacy operator cases pass. The
real-Qwen2 affine demo checks both normalization conventions against SQL and
the unchanged native layer:

```sh
PYTHONPATH=src python -m pytest -q tests/test_affine_operators.py tests/test_operator_views.py
PYTHONPATH=src python examples/sql_affine_demo.py
```

Measured artifact: `outputs/sql-affine-demo/run-6m9wx578`.

| Comparison | Maximum absolute error |
| --- | ---: |
| Augmented sectors versus SQL scaled scores | 6.66e-16 |
| Augmented sectors versus real Qwen2 scores | 3.23e-7 |
| Augmented OV versus SQL attention output | 1.67e-16 |
| Omit-bias negative control versus real scores | 0.3822 (rejected) |

The native comparison uses the [declared real-oracle tolerance](validation-qwen-oracle.md),
`rtol=2e-5`, `atol=2e-6`; SQL comparisons retain `1e-10`, `1e-12`.
Tests also cover biases in gauge transformations, the delta-zero/generic-gauge
counterexample, absent biases, malformed bias metadata, offsets, and SQL replay.
The source pathname is unavailable during execution; archive bytes are
unchanged and restoration is bit-exact. Numerical records remain
`not_submitted_to_lean`.
