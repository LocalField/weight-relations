# Qwen3.8-27B: what the proved gauge results say, and what they don't

Qwen3.8-27B is a dense 27B model released on 2026-08-05 under Apache-2.0. It is built on the Qwen3.5 architecture.
Its full-attention layers have the same q/k layout as Qwen4-35B-A3B, so most of [docs/qwen4.md](qwen4.md) applies
unchanged. This note records what differs and two weight-only measurements.

Tags are as in the Qwen4 note (**proved**, **derived**, **measured**), plus **checked**: derived here, then checked
numerically on a tiny random model built from the Transformers implementation itself
(`tests/test_qwen38_derived.py`).

## Sources

| What | Where |
|---|---|
| Weights, config, card | Hub `Qwen/Qwen3.8-27B` at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (last modified 2026-11-07 04:42 UTC). `config.json` sha256 `191e0af2…`. Safetensors parameters: 27,781,427,952 BF16. `model_type` `qwen3_5`. |
| Model card | Same revision: "Built on the architectural foundation of Qwen3.5". Layout: "16 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN))". It is a native vision-language model, and its MTP was "trained with multiple steps". |
| Implementation | Transformers 5.9.0 (this repository's pin; the config was written by 5.8.0.dev0): `models/qwen3_5/modeling_qwen3_5.py`. It covers `Qwen3_5RMSNorm` (737–751; weights initialised to zero, 741 and 836), the attention output gate (715), the DeltaNet gated norm (187–202), and `Qwen3_5DecoderLayer` (757; residual adds at 802 and 808). `main` at `08641c5b43` (2026-12-04) has the same attention gate. |

## How it differs from Qwen4-35B-A3B

| | Qwen4-35B-A3B | Qwen3.8-27B |
|---|---|---|
| Layers | 40: 30 Gated DeltaNet + 10 full attention | 64: 48 Gated DeltaNet + 16 full attention (every fourth) |
| Full-attention heads | 16 q / 2 KV, head dim 256 | 24 q / 4 KV, head dim 256 |
| q/k norm, RoPE | Gain `1 + w` in float32; first 64 of 256 dims rotary; θ = 1e7 | Same |
| Attention output gate | `sigmoid`, from extra `q_proj` rows | Same |
| Sparse-attention indexer | Yes | No |
| FFN | MoE: 256 experts, top-8, plus 1 shared | Dense SwiGLU, width 17,408 |
| **Residual** | Gated residual (hyper-connections), 4 branches | **Plain pre-norm**: `h + f(RMSNorm(h))` |
| Other | n-gram and per-layer embeddings, MTP, vision | MTP (1 layer; Transformers does not load it), vision; untied embeddings |

The config's `output_gate_type: "swish"` is not read by the `qwen3_5` code. In the `qwen4` code the same key sets the
activation of the DeltaNet gated norm. `qwen3_5` hard-codes SiLU there (line 200), and SiLU is swish, so the two agree.

## What carries over

| Result here | Qwen3.8-27B | Status |
|---|---|---|
| RoPE commutant (claim 1), QK-norm gauge (claim 3), position-free block | Same layout as Qwen4, so [docs/qwen4.md](qwen4.md) applies as written. Partial RoPE is outside the proved statements. | as there: **derived** extension |
| Bias–bias kernel, previous-token predictor (claims 2, 5) | No q/k biases: undefined, as for Qwen3 and Qwen4. | — |
| **Residual O(d) gauge** (`stack_gauge`, `logits_gauge`, claim 7) | **Carries.** Every sublayer reads the residual stream the same way: DeltaNet, gated attention and MLP alike. Each reads through `Qwen3_5RMSNorm` and bias-free linear maps, and adds a bias-free linear write. Fold each `1 + w` gain into the maps that read it, and this is `Sublayer` in `Residual.lean`, with everything between the readers and the writer as `inner`. The final norm and the untied `lm_head` are `logits_gauge`. | **checked** (below), not proved in Lean for this architecture |
| OV circuits | The attention output gate is Qwen4's, so the V-side gauge is monomial (derived in docs/qwen4.md). | **derived** |
| Gated DeltaNet layers | Not covered by any result here. | not started |

**Residual check.** The test uses a tiny random `qwen3_5` model: 3 DeltaNet layers, 1 full-attention layer, d = 48,
float64 weights, and nonzero residual-norm gains. Folding the gains and then applying a random orthogonal Q changes
the logits by at most 5.6e-8; the norms compute in float32. The logit scale is 0.54. Three vacuity witnesses change
the logits by 0.25–0.29: the same Q without folding the gains, 2I, and I + 0.3·N(0,1). The vision merger and the
MTP layer also write to or read from this stream, and would have to take Q too. That is not checked here.

Qwen4 fails this shape: its read is input-gated per channel. So the correspondence separates the two models and is
not vacuous.

**Reader.** `checkpoints.py` rejects `model_type` `qwen3_5`, as it rejects `qwen4_moe`.

## Measurement: q/k-norm gains of the 16 full-attention layers

Two scripts read only `self_attn.q_norm.weight` and `self_attn.k_norm.weight` (32 tensors, 16 KB) by HTTP range at
the pinned revision:
- `examples/qwen4_qknorm_scan.py --repo Qwen/Qwen3.8-27B --revision 37561816…` writes
  `results/qwen3.8-27b-qknorm-scan.json`.
- `examples/qknorm_gain_equality.py` (same arguments) writes `results/qwen3.8-27b-qknorm-gain-equality.json`. The
  Qwen4 counterpart is `results/qwen4-35b-a3b-qknorm-gain-equality.json`.

The gains are `1 + w` in float32.

| Layer | rotary planes: circle / sign | within 1% / 5% | q = k bit-identical: rotary / position-free | position-free: distinct q weights / bf16 values in range | distinct \|g_q g_k\| of 192 | continuous dim (position-free) |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0 / 32 | 0 / 3 | 0 / 174 | 55 / 255 | 66 | 411 |
| 7 | 0 / 32 | 0 / 3 | 1 / 181 | 45 / 216 | 52 | 642 |
| 11 | 0 / 32 | 1 / 5 | 2 / 175 | 41 / 183 | 51 | 684 |
| 15 | 0 / 32 | 1 / 4 | 1 / 183 | 48 / 85 | 55 | 558 |
| 19 | 0 / 32 | 0 / 5 | 0 / 175 | 42 / 103 | 55 | 730 |
| 23 | 0 / 32 | 0 / 4 | 0 / 173 | 55 / 206 | 70 | 632 |
| 27 | 0 / 32 | 1 / 3 | 1 / 178 | 46 / 103 | 55 | 675 |
| 31 | 0 / 32 | 0 / 3 | 0 / 153 | 45 / 98 | 67 | 380 |
| 35 | 0 / 32 | 0 / 4 | 0 / 103 | 52 / 126 | 84 | 232 |
| 39 | 0 / 32 | 0 / 1 | 1 / 123 | 37 / 138 | 64 | 335 |
| 43 | 0 / 32 | 0 / 5 | 0 / 97 | 48 / 156 | 88 | 239 |
| 47 | 0 / 32 | 0 / 5 | 0 / 73 | 60 / 168 | 106 | 158 |
| 51 | 0 / 32 | 0 / 1 | 1 / 31 | 75 / 202 | 124 | 97 |
| 55 | 0 / 32 | 0 / 0 | 0 / 54 | 85 / 176 | 137 | 75 |
| 59 | 0 / 32 | 0 / 1 | 0 / 108 | 80 / 268 | 111 | 137 |
| 63 | 0 / 32 | 0 / 2 | 1 / 57 | 82 / 404 | 138 | 81 |
| **all** | **0 / 512** | **3 / 49** | **8 / 2,038** | | | **6,066** |

**Reading:**
- **Rotary planes (measured).** None of the 512 rotary planes is a circle plane, so under the extended criterion every
  one admits only ±1. Qwen4: 0 of 320.
- **q and k gains are equal on most position-free coordinates (measured).** 2,038 of the 3,072 position-free
  coordinates have bit-identical stored q and k weights, against 8 of 1,024 rotary coordinates. The equality is
  174–183 of 192 in layers 3–27 and falls to 31–123 in layers 35–63. Qwen4: 11 of 1,920 position-free and 10 of 640
  rotary.
- **A partial explanation (derived; incomplete).** On a position-free coordinate the score depends on the two gains
  only through their product g_q,i · g_k,i. So the gradients with respect to w_q,i and w_k,i are equal whenever the
  gains are. Transformers initialises both at w = 0, though Qwen's own training init is not public. An optimizer
  that treats coordinates alike then keeps them equal. On a rotary coordinate, RoPE pairs q's coordinate j with k's
  j and j + 32, at angle-dependent weights, so the gradients differ from the first step. This predicts both
  Qwen3.8 halves. It does **not** explain Qwen4, whose position-free gains are not equal, nor the decay with depth.
  Both are open.
- **Position-free gauge (measured; exact only as stored).** Where g_q = g_k the product is g², so ties in the product
  reduce to ties among the stored weights. The layers use 37–85 distinct weights on 192 coordinates, although
  85–404 bf16 values lie in their ranges. So, unlike Qwen4's layer 7, the number of available bf16 values does not
  force the ties; the weights cluster. A bf16 tie means agreement to 8 significant bits. The continuous dimension
  (6,066 over 16 layers) is exact for the checkpoint as stored; a bf16 checkpoint cannot say whether unquantised
  gains would tie.
- **Not shown here.** The DeltaNet layers, the gates, MTP and vision.

## Next (not started)

1. **Reader:** `qwen3_5` support for the full-attention layers only, with partial-RoPE sectors and refusal of the
   DeltaNet layers. This shares code with Qwen4's item 5.
2. **Equality across the family:** is the set of equal coordinates inherited from earlier models of the same
   architecture? That is a lineage question. It belongs in a registered lineage comparison and is not run here.
3. **Why Qwen4 differs:** its init or training must break the product symmetry. Not investigated.
