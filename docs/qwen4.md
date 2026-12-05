# Qwen4-35B-A3B: what the proved gauge results say, and what they don't

Qwen released Qwen4-35B-A3B, the first open-weight Qwen4 model, on 2026-12-04, under Apache-2.0. This note records
its attention and residual architecture from primary sources and checks it against this repository's theorems. It
also reports one weight-only measurement: the q/k-norm gains of the ten full-attention layers.

Every statement is tagged:
- **proved**: a Lean theorem in `formal/`;
- **derived**: a short argument written here, not yet in Lean;
- **measured**: from the scan below.

## Sources

| What | Where |
|---|---|
| Weights, config, card | Hub `Qwen/Qwen4-35B-A3B` at revision `849378c8db0d4537b7c6731738147378729d8920` (created 2026-12-03 02:45 UTC). `config.json` sha256 `14f1a743…`. Safetensors parameters: 56,823,261,808 BF16. |
| Model card | Same revision. Per the card: "35B with 3B activated, plus 20B n-gram embedding and 2B MTP". Layout: "10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))". |
| Implementation | Transformers `main` at `cff9901bbf` (2026-12-04): `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` (`Qwen4MoeTextAttention`, `Qwen4MoeTextRMSNorm`, `Qwen4MoeTextGatedResidual`, `Qwen4MoeTextGatedDeltaNet`, `apply_rotary_pos_emb`). The config asks for Transformers 5.26.0.dev0. This repository pins 5.9.0, which has no `qwen4_moe`. |

## Architecture, as it bears on our results

**Full attention (10 of 40 layers, every fourth).**
- 16 query heads and 2 KV heads (GQA groups of 8). Head dim 256. No q/k/v/o biases (`attention_bias: false`).
- **QK-norm:** an RMS norm over the full head (256), applied before RoPE. The gain is `1 + w` (`output * (1.0 +
  weight)`), computed in float32.
- **Partial RoPE:** only the first 64 dims rotate (`partial_rotary_factor: 0.25`), in `rotate_half` pairs
  (j, j + 32). The other 192 dims carry no position. θ = 1e7. For text tokens the interleaved multimodal sections
  coincide, so plane j rotates by θ_j · position, with θ_j = 1e7^(−j/32).
- **Output gate:** `attn_output * sigmoid(gate)`, elementwise per head channel, between attention and `o_proj`. The
  gate comes from extra rows of `q_proj`.
- **Sparse attention:** a separate indexer (its own projections and norms) picks the keys each query may attend to.
  It reads the hidden states, not q or k.

**Linear attention (30 of 40 layers): Gated DeltaNet.**
- No RoPE.
- q and k pass a depthwise causal convolution, then L2 normalisation (no gain).
- The output goes through a gated RMS norm.

**Residual: "gated residual" (hyper-connections).**
- Four residual branches of width 2048.
- Each sublayer reads `mean_b(σ(U·silu(D·n(h)/4))_b ⊙ n(h)_b)`. Here `n` is an RMS norm per branch, and the sigmoid
  weights are input-dependent and per channel.
- It writes `h_b + 2σ(c_b·n(h)/4) · out` into each branch.

**Other parts:**
- MoE: 256 routed experts, top-8, plus 1 shared expert.
- n-gram embeddings (bigrams/trigrams, at layer 2).
- A per-layer embedding at layer 2.
- 1 MTP layer.
- A vision encoder.

## What carries over

| Result here | Qwen4 | Status |
|---|---|---|
| RoPE commutant (`commutes_all_rope_iff`, claim 1) | Applies to the 64 rotary dims of each full-attention head only. The theorems need every coordinate in a rotation plane with distinct angles in (0, π). The 192 position-free dims have angle 0, so partial RoPE is **outside the proved statement**. For partial RoPE the commutant is (⊕ planes aI + bJ) ⊕ GL(192): the rotary angles are distinct and nonzero, so nothing mixes the two blocks. | rotary block: proved shape, not proved for this layout. Full statement: **derived** |
| QK-norm gauge (`qknorm_gauge_iff`, claim 3) | Qwen4 has QK-norm, with gains `1 + w`. On the rotary planes the Qwen3 criterion applies once the theorem is extended to partial RoPE: U(1) where both the q and the k gains are pair-symmetric in absolute value, ±1 otherwise. | criterion: proved for full RoPE; extension **derived** |
| — (new) | Position-free block, with orthogonal A, B forced as in `orthogonal_of_score_invariant`: AᵀGB = G with G = diag(g_q ⊙ g_k), so A commutes with G² and B = G⁻¹AG. The gauge is the product of the orthogonal groups of the coordinate sets sharing the same \|g_q,i · g_k,i\|. Distinct products give ±1 per coordinate. | **derived** |
| Bias–bias positional kernel (claim 2), previous-token predictor (claim 5) | No q/k biases, so the kernel is zero and the predictor is undefined, as for Qwen3. | — |
| Residual O(d) gauge (`stack_gauge`, claim 7) | **Does not carry.** The sublayer read multiplies each channel by an input-dependent sigmoid weight, so an orthogonal map of the 2048 channels does not commute with it. The read is also no longer "RMS norm then linear". The exact residual group of a hyper-connected stack is open here. | **derived** (does not carry) |
| OV circuits (`O_h V_g` spectra) | The sigmoid gate sits between V and O. The head writes `O_h · diag(σ(gate(x))) · V_g`, so the static product `O_h V_g` is no longer the head's map. The V-side gauge shrinks from GL(256) to monomial matrices: a permutation, with the gate rows permuted alike, times a diagonal. | **derived** |
| Linear-attention layers | None of our theorems covers Gated DeltaNet. Its q/k gauge must preserve unit-norm vectors and commute with a per-channel convolution, so it is at most monomial. | new chapter, not started |
| MoE | Expert permutation and per-expert SwiGLU gauges: the deferred MoE chapter (as for Qwen3-MoE). | not started |

**Reader.** `checkpoints.py` accepts `model_type` `qwen2` and `qwen3` only, and rejects `qwen4_moe` with an error.
No Qwen4 checkpoint can be misread as Qwen2/3.

## Measurement: q/k-norm gains of the full-attention layers

`examples/qwen4_qknorm_scan.py` reads, at the pinned revision, the safetensors header of the shards that hold
`self_attn.q_norm.weight` and `self_attn.k_norm.weight` for layers 3, 7, …, 39. It then fetches only those tensors
by HTTP byte range: 20 tensors, 10 KB, each SHA-256 hashed in the output. The gains are `1 + w` in float32, as the
model applies them. Output: `results/qwen4-35b-a3b-qknorm-scan.json`.

| Layer | rotary planes: circle / sign | within 1% / 5% of symmetric | position-free: distinct \|g_q g_k\| of 192 | continuous dim (position-free) |
|---:|---:|---:|---:|---:|
| 3 | 0 / 32 | 1 / 6 | 92 | 221 |
| 7 | 0 / 32 | 1 / 9 | 60 | 349 |
| 11 | 0 / 32 | 1 / 10 | 70 | 334 |
| 15 | 0 / 32 | 0 / 8 | 99 | 189 |
| 19 | 0 / 32 | 2 / 6 | 121 | 130 |
| 23 | 0 / 32 | 0 / 5 | 128 | 102 |
| 27 | 0 / 32 | 0 / 5 | 123 | 109 |
| 31 | 0 / 32 | 0 / 3 | 133 | 85 |
| 35 | 0 / 32 | 0 / 1 | 127 | 95 |
| 39 | 0 / 32 | 1 / 3 | 150 | 54 |
| **all** | **0 / 320** | **6 / 56** | | **1,668** |

**Reading (measured):**
- **Rotary planes.** No rotary plane of any full-attention layer is a circle plane. Under the extended criterion,
  every rotary plane admits only ±1. Goedel-Formalizer-V2-8B (Qwen3) had 5 of 2,304 (`docs/qwen3-qk-norm.md`).
- **Position-free block.** Exact ties in \|g_q g_k\| are common, but they are a **bf16 artifact**, not learned
  structure.
  - In layer 7 every position-free q gain weight lies in [0.348, 0.416]. bf16 has about 35 values there, and the 192
    coordinates take only 31 distinct q weights and 33 distinct k weights. No weight is exactly 0.
  - The large continuous gauge (1,668 dimensions over ten layers) is therefore exact for the checkpoint **as stored**.
  - With unquantised gains it would generically collapse to ±1 per coordinate.
- **Not shown here.** This measures only the q/k score gauge of the full-attention layers. It says nothing about the
  linear-attention layers, the residual stream, the gate, or the experts.

## What a Qwen4 chapter would need (not started)

1. **Lean:** extend the RoPE commutant and `qknorm_gauge_iff` to partial RoPE (a rotary block plus a position-free
   block), including the position-free product criterion above. This is the cheapest step: it reuses the existing
   block lemmas.
2. **Lean:** the gated-output OV gauge (monomial).
3. **Theory:** the residual group of hyper-connections. Is the channel group monomial, and how do the four branches
   mix?
4. **Theory:** the Gated DeltaNet q/k gauge, including the depthwise convolution.
5. **Reader:** `qwen4_moe` support for the full-attention layers only, with partial-RoPE sectors. It must refuse the
   linear-attention layers rather than misread them.
