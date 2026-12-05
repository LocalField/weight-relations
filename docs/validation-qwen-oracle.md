# Actual Qwen2 implementation oracle — 2026-11-13

The earlier `4.44e-16` result compared SQL with handwritten NumPy equations.
That established agreement with the specified equations; it did not establish
agreement with a separately maintained Qwen2 implementation. This acceptance
test addresses that gap using the installed Hugging Face implementation.

## Method and fixed contract

`qwen_oracle.make_tiny_qwen` constructs a genuine random `Qwen2ForCausalLM`:
one layer, hidden size 16, four query heads, two KV heads, head dimension four,
intermediate size 12, nonzero q/k/v biases, signed/nonunit norm weights, and
epsilon `1e-4`. One residual row is near zero to make epsilon placement
observable. The original native config and exact model state are saved to
safetensors and imported into SQL; the original source pathname is then renamed.

`capture_layer` observes the actual eager Qwen2 layer using module hooks and
wrappers that call and return the original functions. It records native
normalization, projection, rotation, matmul, softmax, MLP and residual values.
It does not supply an alternative Qwen2 forward implementation.

The declared comparison tolerance is `rtol=2e-5`, `atol=2e-6`, chosen before
the acceptance run. SQL uses float64; the unmodified upstream computation uses
CPU float32, including explicitly float32 normalization, rotary phases and
softmax. Agreement is numerical, not bit equality. No upstream arithmetic is
replaced to obtain a tighter result.

The test also exposed an input-contract detail: Transformers 5.9 can infer
packed-sequence boundaries from nonconsecutive position IDs when no validity
mask is given. The oracle supplies the real API an explicit all-valid 2D mask,
declaring the same one-sequence causal contract as SQL. Implicit packed-input
inference is outside the SQL reference's scope.

## Measured result

- Actual versions: Transformers **5.9.0**, Torch **2.10.0+cu128**, CPU execution.
- **20 observed stages** agree, maximum absolute error **3.2233e-7**.
- Flipped SQL RoPE sign: final-output comparison fails, as required.
- Incorrect SQL GQA grouping: final-output comparison fails, as required.
- Epsilon moved outside SQL square root: final-output comparison fails.
- All mutations intervene only in the SQL query path. The upstream reference
  is unchanged, and the test asserts that each intervention actually occurs.
- Archive bytes are unchanged. The genuine saved `rope_parameters` config is
  hash checked, preserved, and interpreted without stripping or rewriting it.

The eight oracle/config checks passed, including equality with an uninstrumented
full-model forward captured by a simple layer hook. Persistent artifacts are in
`outputs/qwen-oracle/run-5_g85ap_/`, including native source hash, inputs,
positions, actual mask, archive hashes, every stage error, mutations and SQL.
The source is [Transformers v5.9.0 Qwen2](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/qwen2/modeling_qwen2.py);
the [official Qwen2 documentation](https://huggingface.co/docs/transformers/v5.9.0/en/model_doc/qwen2)
describes the model surface. The local source hash identifies the code actually
executed, independently of a moving documentation branch.

## Reproduction

```sh
python -m pip install -e '.[dev,oracle]'
PYTHONPATH=src python -m pytest -q tests/test_qwen_oracle.py
PYTHONPATH=src python examples/qwen_oracle_demo.py
```

The dedicated CI job installs CPU Torch and runs these checks; the light
package path does not require Transformers. No pretrained download is needed.
In this workspace, native `model.save_pretrained` imports an unrelated installed
DeepSpeed stack requiring CUDA build prerequisites. The fixture saves the
genuine `config.save_pretrained` output and `safetensors.torch.save_model`
state instead; serialization choice does not alter the model's forward.

This validates one explicit tiny real-Qwen2 input/arithmetic contract. It does
not certify every configuration, mixed-precision runtime, or a pretrained
model's behaviour, and does not change any Lean verification status.
