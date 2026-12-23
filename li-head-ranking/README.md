# Li (2026) head ranking on Qwen2.5-0.5B: an outside check on finding 6

**Finding 6** of the [main README](../README.md) (`results/previous-token-qwen25-05b.json`): the bias–bias
positional kernel's margin ranks previous-token heads in Qwen2.5-0.5B, Spearman **0.32**. That's
against finding 6's own detector: 8 original passages, queries 32..127, attention to i−1.

**Li Hengyu, arXiv:2607.06621:** a weight-only score, `D_head` = Σ|Im λ| / Σ|λ| over the
eigenvalues of M = W_Q W_Kᵀ, flags previous-token heads in 7 models. None is Qwen (its own
limitation vii). Code: `HengyuLi-Ozaki-lab/qk-spectral-fingerprint` @ `e183d43`.

This plan, the driver and the random-weight stand-in were committed **before** the real-weight run, in the private
development repository that precedes this one. The commit ids below refer to that repository.

**Naming.** The driver, its output files and the readout names say "claim 5" for what is finding 6 here. The driver is
kept byte for byte, so that its sha256 still equals the `driver_sha256` recorded in both `summary.json` files.

## Files

- `li_qwen_local.py`: the driver. It calls Li's own functions wherever Li has one; see its
  docstring. (The `run_li_qwen.py` mentioned there is a separate implementation that was not used here.)
- `kernel_claim5_margin.csv`: finding 6's per-head margin (336 heads), copied from the results JSON.
- `out_standin/`: the random-weight stand-in, run with this driver (see Witnesses).
- `out_qwen/`: the real run (`heads.csv`, `summary.json`). In both `summary.json` files the checkpoint
  directory was shortened to a relative path for release; nothing else was changed.
- Not tracked: `.venv/` (torch 2.15 CPU, transformers 5.26, transformer-lens 3.9.0) and the clone of
  Li's repo.

## Setup

```bash
git clone https://github.com/HengyuLi-Ozaki-lab/qk-spectral-fingerprint.git && git -C qk-spectral-fingerprint checkout e183d43
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python "transformer-lens<4" pandas pyarrow scipy matplotlib
OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1 systemd-run --user --scope -p MemoryMax=14G \
  .venv/bin/python li_qwen_local.py --out out_qwen --threads 8
```

Weights come from `../checkpoints/previous-token-qwen25-05b`, the revision finding 6 used
(`060db649…`). The driver checks the safetensors sha256 against the one finding 6 recorded, and
runs offline: TransformerLens's config lookup is redirected to that checkpoint. A run takes about
5 minutes, and peak memory is 8.6 GiB (13.6 GiB without the early stop; see Witnesses).

## Readouts (fixed before the real run)

All are Spearman ρ over 336 heads. CIs: 95%, 10,000 bootstrap resamples over the **48 KV groups**
(layer × KV head). 7 query heads share each KV head, so those heads are not independent.

| # | Readout | What it answers |
|---|---|---|
| R1 | ρ(D_head, prev_Li) | Does Li's weight-only ranking transfer to Qwen2? |
| R2 | ρ(margin, prev_Li) | Finding 6's kernel re-scored on Li's detector: is 0.32 specific to finding 6's detector? |
| R3 | ρ(margin, prev_c5) through TransformerLens | Must reproduce **0.3199**: a consistency check, not new evidence |
| R4 | ρ(D_head, prev_c5) | Li's score on finding 6's detector |
| R5 | ρ(D_head, margin) | Do the two scores pick the same heads? |
| R6 | ρ(prev_Li, prev_c5) | Do the two detectors agree? |
| R7 | ρ(D_head, prev_X) − ρ(margin, prev_X), X ∈ {Li, c5} | The like-for-like comparison: same heads, same detector, paired bootstrap |
| — | ρ(dir_frac, prev_Li); median D_head vs its null | Li's own comparators |

**How they will be read:**
- **The comparison with Li's numbers is head-level to head-level.** Li's per-model head-level
  ρ(D_head, prev), recomputed from Li's cached tables: Pythia-410m +0.621, Pythia-1.4B +0.599,
  Llama-3-8B +0.381, GPT-Neo-1.3B +0.411, GPT-2 +0.288, OPT-1.3B +0.284, BLOOM-1b1 +0.254.
  Llama-3-8B is the closest architecture (RoPE, RMSNorm, GQA). Li's model-level permutation
  p = 0.029 is a different statistic and is not compared with 0.32.
- **"One score beats the other" is said only if R7's CI excludes 0,** and only for this one model
  and detector. Otherwise: "not distinguishable here".
- **R5 near 0 is expected, not a finding.** Li's M leaves out the QK biases, and the kernel is built
  only from biases, so on Qwen2 the two scores read disjoint terms of the attention score. A large
  R5 would itself need explaining.
- **Every readout is descriptive:** one model, one seed per detector. Nothing here is causal or a
  population claim.

## Witnesses

- **Score reconstruction** (Li's `rope.validate`, RoPE'd scores with biases, 5 heads) and the i=j
  diagonal match (`p4_rope.diagonal_logit_match`): ≤ 1e-3 is Li's tolerance.
- **Fast path:** the low-rank D_head path matches the full-matrix `dir_frac` on head (0,0).
- **Finding 6's detector through TransformerLens:** compared head by head with the stored
  HF-eager values (real run only). This checks that TL loads Qwen2 correctly, biases, RoPE
  base 1e6 and the GQA map included.
- **Stand-in** (`--standin`: seeded random W, zero biases, same shapes): ρ(D_head, prev_Li) =
  −0.025 [−0.145, +0.097], median D_head 0.612 vs null 0.612, reconstruction ≤ 2.4e-5, fast path
  3e-16.
- **Early stop:** Li's detector runs each forward pass only through the last block, which skips the
  3.9 GB of vocabulary logits. Checked on the stand-in: every per-head column (D_head, dir_frac,
  null, prev/dup/ind, finding-6 detector) and every ρ was bit-for-bit identical to a full run (max
  |diff| 0). Peak memory fell from 13.6 to 8.6 GiB. The first run at an 8 GiB cap was killed
  there.
- **Paired difference (R7):** checked on the stand-in table. A score against itself gives 0 with
  CI [0, 0]; against its negation, exactly 2ρ with twice the single CI.

## Result (2026-12-05, `out_qwen/`, commit `473c999`)

**Witnesses passed.** The checkpoint sha256 equals finding 6's recorded hash. TransformerLens
re-measures finding 6's detector to 1.6e-7 of the stored HF-eager values. R3 reproduces finding 6
(+0.320). Score reconstruction ≤ 4.7e-5 and diagonal 1.9e-4, inside Li's tolerance.

| # | Readout | ρ | 95% CI (KV groups) |
|---|---|---|---|
| R1 | D_head ~ prev_Li | **+0.522** | [+0.385, +0.641] |
| R2 | margin ~ prev_Li | +0.303 | [+0.169, +0.425] |
| R3 | margin ~ prev_c5 (finding 6 reproduced) | +0.320 | [+0.178, +0.446] |
| R4 | D_head ~ prev_c5 | +0.585 | [+0.477, +0.680] |
| R5 | D_head ~ margin | +0.196 | [+0.061, +0.326] |
| R6 | prev_Li ~ prev_c5 | +0.904 | [+0.866, +0.931] |
| R7 | D_head − margin, on prev_Li | **+0.218** | [+0.032, +0.400] |
| R7 | D_head − margin, on prev_c5 | **+0.265** | [+0.100, +0.433] |
| — | dir_frac ~ prev_Li | +0.392 | [+0.236, +0.541] |
| — | median D_head vs its null | 0.443 vs 0.602 | |

**Read by the rules fixed above:**
- **R1: Li's ranking transfers to Qwen2.** +0.52 sits between Li's Llama-3-8B (+0.38) and the two
  Pythias (+0.60, +0.62).
- **R2/R3: finding 6 holds as stated and doesn't depend on its detector.** The kernel gives +0.30
  on Li's detector and +0.32 on its own; the detectors agree at +0.90 (R6).
- **R7: on this model, D_head ranks previous-token heads better than finding 6's kernel,** on both
  detectors (both CIs exclude 0). So finding 6 can't be presented as the best weight-only predictor
  of previous-token heads. Li's score, which reads only W_Q and W_K, does better here.
- **R5 is small but nonzero (+0.20).** The two scores read disjoint terms (W versus biases), so this
  is a weak association between heads, not the same quantity measured twice. Whether the kernel adds
  information beyond D_head (a partial or joint model) was **not** among the fixed readouts. It would
  need its own registration before it is run.
- **One model, one seed per detector, descriptive.**

## Known limits

1. Li's M leaves out the biases, and the kernel is only biases (see R5).
2. The detectors differ: Li's is BOS (here `<|endoftext|>`, 151643) + 64 random tokens repeated
   twice, 200 sequences, seed 0. Finding 6's is natural text. Both are reported (R1–R4, R6).
3. GQA: handled by the KV-group bootstrap.
4. Li draws random tokens from all 151,936 embedding rows, including 271 untrained padding ids.
   This is Li's convention, kept as is.
5. TransformerLens 4.x dropped `HookedTransformer`; this uses 3.9.0.
