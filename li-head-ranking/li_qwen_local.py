"""Li (2026) QK spectral-fingerprint head ranking on Qwen2.5-0.5B: an outside check on claim 5.

Claim 5 (results/previous-token-qwen25-05b.json): the bias-bias positional kernel's margin ranks
previous-token heads, Spearman 0.32 against claim 5's own detector (8 passages, queries 32..127).

This driver was written on this machine from Li's source. Duet's run_li_qwen.py was not available
here, and this is an independent implementation of the same check. Wherever Li has a function, it
calls Li's own code (qk-spectral-fingerprint @ e183d43):
  D_head, dir_frac  metrics.kspace_spectrum on p4_rope.thin_svd(W_Q, W_K)   (M = W_Q W_K^T, no biases)
  null              metrics.null_distribution (random orthonormal frame, Li's seed rule)
  prev (Li)         observables.taxonomy_scores(n_seq=200, seq_len=64, seed=0): BOS + r + r, attn to i-1
  witnesses         rope.validate (full RoPE'd score with biases), p4_rope.diagonal_logit_match

Extra witnesses, not in Li:
  claim-5 detector  re-measured through TransformerLens and compared head by head with the stored
                    HF-eager values. This checks that TL loads Qwen2 correctly (biases, RoPE base, GQA).
  stand-in          --standin: random W (seeded), zero biases, same shapes => rho(D_head, prev) ~ 0
                    and median D_head ~ its null.

CIs: bootstrap over KV groups (layer, head // 7). 7 query heads share each KV head, so heads in a
group are not independent.

    python li_qwen_local.py --out out_qwen            # real weights (local checkpoint, offline)
    python li_qwen_local.py --standin --out out_standin
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
WR = HERE.parent
CKPT = WR / "checkpoints" / "previous-token-qwen25-05b"
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
KEY = "qwen2.5-0.5b"
BOOT_SEED = 20261204


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rho(a, b) -> float:
    return float(spearmanr(a, b).statistic)


def kv_group_ci(a, b, groups, reps=10000, seed=BOOT_SEED):
    a, b, groups = np.asarray(a), np.asarray(b), np.asarray(groups)
    labels = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in labels]
    rng = np.random.default_rng(seed)
    vals = np.empty(reps)
    for r in range(reps):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(labels), len(labels))])
        vals[r] = rho(a[idx], b[idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return dict(rho=rho(a, b), ci95=[float(lo), float(hi)], groups=int(len(labels)), reps=reps)


def kv_group_diff_ci(x1, x2, y, groups, reps=10000, seed=BOOT_SEED):
    """rho(x1, y) - rho(x2, y) on the same heads, with both terms computed on the same resample."""
    x1, x2, y, groups = map(np.asarray, (x1, x2, y, groups))
    labels = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in labels]
    rng = np.random.default_rng(seed)
    vals = np.empty(reps)
    for r in range(reps):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(labels), len(labels))])
        vals[r] = rho(x1[idx], y[idx]) - rho(x2[idx], y[idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return dict(rho=rho(x1, y) - rho(x2, y), ci95=[float(lo), float(hi)], groups=int(len(labels)), reps=reps)


def load_model(standin: bool, seed: int):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    import transformer_lens.loading_from_pretrained as TLL
    from transformer_lens import HookedTransformer

    class _LocalConfig:  # TL fetches the config from the Hub by name; send this one name to the checkpoint
        @staticmethod
        def from_pretrained(name, *a, **k):
            return AutoConfig.from_pretrained(str(CKPT) if name == MODEL_NAME else name, *a, **k)

    TLL.AutoConfig = _LocalConfig
    tok = AutoTokenizer.from_pretrained(CKPT, local_files_only=True)
    hf = AutoModelForCausalLM.from_pretrained(CKPT, local_files_only=True, dtype=torch.float32,
                                              attn_implementation="eager").eval()
    # Li's extract.load_model settings for an RMSNorm model: fold_ln, no centering.
    model = HookedTransformer.from_pretrained(MODEL_NAME, hf_model=hf, tokenizer=tok, fold_ln=True,
                                              center_writing_weights=False, center_unembed=False,
                                              device="cpu", dtype=torch.float32)
    del hf
    model.eval()
    if standin:
        torch.manual_seed(seed)
        model.init_weights()  # gaussian W_* at cfg.initializer_range
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.split(".")[-1].startswith("b_"):
                    p.zero_()
    return model, tok


def claim5_detector(model, tok, passages):
    """Claim 5's measurement, through TL: first 128 tokens, no BOS, queries 32..127, attention to i-1."""
    L, H = model.cfg.n_layers, model.cfg.n_heads
    q = torch.arange(32, 128)
    per = []
    for text in passages:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) < 128:
            continue
        toks = torch.tensor([ids[:128]])
        with torch.no_grad():
            _, cache = model.run_with_cache(toks, names_filter=lambda n: n.endswith("hook_pattern"))
        per.append(np.array([[cache[f"blocks.{l}.attn.hook_pattern"][0, h, q, q - 1].double().mean().item()
                              for h in range(H)] for l in range(L)]))
    return np.mean(per, axis=0), len(per)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--li-src", default=str(HERE / "qk-spectral-fingerprint" / "src"))
    ap.add_argument("--kernel-csv", default=str(HERE / "kernel_claim5_margin.csv"))
    ap.add_argument("--claim5-json", default=str(WR / "results" / "previous-token-qwen25-05b.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--standin", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--null-reps", type=int, default=100)
    ap.add_argument("--boot-reps", type=int, default=10000)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    driver_sha = sha(Path(__file__))  # at startup: the code that runs, not whatever is on disk at the end
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sys.path.insert(0, a.li_src)
    import config as C  # Li's
    C.MODELS[KEY] = dict(tl_name=MODEL_NAME, norm="RMS", rope=True)
    import extract, metrics, observables, p4_rope, rope  # Li's
    observables.DEV = p4_rope.DEV = rope.DEV = "cpu"

    model, tok = load_model(a.standin, a.seed)
    cfg = model.cfg
    L, H, d = cfg.n_layers, cfg.n_heads, cfg.d_model
    rep = H // cfg.n_key_value_heads
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    log(f"model loaded (standin={a.standin}) L={L} H={H} kv={cfg.n_key_value_heads} d={d} "
        f"base={cfg.rotary_base} rotary_dim={cfg.rotary_dim}")

    # ---- witnesses (Li's): RoPE'd score reconstruction with biases, and the i=j diagonal
    rd, npair, theta = rope.rope_params(cfg)
    recon = {f"{l}.{h}": rope.validate(model, None, npair, theta, l, h)
             for l, h in [(0, 0), (0, H - 1), (L // 2, H // 2), (L - 1, rep), (L - 1, H - 1)]}
    fac = extract.get_factors(model, KEY)
    diag = p4_rope.diagonal_logit_match(model, fac)
    log(f"score reconstruction max|d| {max(recon.values()):.2e}; diagonal match {diag:.2e}")

    # ---- D_head / dir_frac per head (Li's fast path), validated against the full M on head (0,0)
    M00 = extract.M_eff(fac, 0, 0, None)
    full_df0 = float(np.linalg.norm(0.5 * (M00 - M00.T)) / np.linalg.norm(M00))
    rows = []
    for l in range(L):
        for h in range(H):
            Uk, Sk, Vk = p4_rope.thin_svd(fac["Wq"][l, h], fac["Wk"][l, h])
            spec = metrics.kspace_spectrum(Sk, Vk.T @ Uk)
            nd = metrics.null_distribution(Sk, d, a.null_reps, np.random.default_rng(C.SEED + 1000 * l + h), None)
            rows.append(dict(layer=l, head=h, kv_group=l * cfg.n_key_value_heads + h // rep, rank=len(Sk),
                             D_head=spec["D_head"], dir_frac=spec["dir_frac"],
                             D_head_null_mean=float(nd["D_head"].mean()),
                             D_head_null_median=float(np.median(nd["D_head"]))))
    df = pd.DataFrame(rows)
    fast_df0 = float(df.loc[(df["layer"] == 0) & (df["head"] == 0), "dir_frac"].iloc[0])
    log(f"spectral metrics done; fast-path dir_frac check |d|={abs(fast_df0 - full_df0):.1e}")

    # ---- Li's previous-token detector (and dup/ind, same pass)
    # Li's detector reads only attention patterns. Stopping after the last block skips the unembed
    # (50 x 129 x 151936 fp32 logits = 3.9 GB); the patterns are the same tensors either way.
    _rwc = model.run_with_cache
    model.run_with_cache = lambda *x, **k: _rwc(*x, stop_at_layer=L, **k)
    try:
        tax = observables.taxonomy_scores(model, n_seq=200, seq_len=64, batch_size=50, seed=0)
    finally:
        del model.run_with_cache
    for k in ("prev", "dup", "ind"):
        df[f"{k}_li"] = [tax[k][r.layer, r.head] for r in df.itertuples()]
    log("Li taxonomy done")

    # ---- claim 5's detector through TL, plus claim 5's kernel scores
    passages = json.loads((WR / "prereg" / "previous-token-texts.json").read_text())
    c5, n_pass = claim5_detector(model, tok, passages)
    df["prev_c5_tl"] = [c5[r.layer, r.head] for r in df.itertuples()]
    kern = pd.read_csv(a.kernel_csv).rename(columns={"score": "margin"})
    df = df.merge(kern, on=["layer", "head"], how="left", validate="one_to_one")
    c5json = json.load(open(a.claim5_json))
    stored = pd.DataFrame(c5json["heads"])[["layer", "head", "previous_token_mass"]]
    df = df.merge(stored.rename(columns={"previous_token_mass": "prev_c5_stored"}), on=["layer", "head"],
                  how="left", validate="one_to_one")
    log(f"claim-5 detector re-measured on {n_pass} passages")
    df.to_csv(out / "heads.csv", index=False)

    # ---- readouts
    g = df.kv_group.values
    ci = lambda x, y: kv_group_ci(df[x].values, df[y].values, g, a.boot_reps)
    res = {
        "D_head~prev_li (Li's test on Qwen)": ci("D_head", "prev_li"),
        "dir_frac~prev_li (Li's F3 comparator)": ci("dir_frac", "prev_li"),
        "D_head~prev_c5 (Li's score, claim 5's detector)": ci("D_head", "prev_c5_tl"),
        "prev_li~prev_c5 (detector agreement)": ci("prev_li", "prev_c5_tl"),
    }
    if not a.standin:  # the kernel is computed from the real biases; it means nothing on random weights
        res.update({
            "margin~prev_c5 (claim 5, reproduced through TL)": ci("margin", "prev_c5_tl"),
            "margin~prev_li (claim 5's kernel on Li's detector)": ci("margin", "prev_li"),
            "D_head~margin (do the two scores rank alike)": ci("D_head", "margin"),
            "DIFF rho(D_head,prev_li) - rho(margin,prev_li)": kv_group_diff_ci(
                df.D_head, df.margin, df.prev_li, g, a.boot_reps),
            "DIFF rho(D_head,prev_c5) - rho(margin,prev_c5)": kv_group_diff_ci(
                df.D_head, df.margin, df.prev_c5_tl, g, a.boot_reps),
        })
    li7 = {}
    import glob
    for f in sorted(glob.glob(str(Path(a.li_src).parent / "results" / "cache" / "*_head_full.parquet"))):
        if "_ckpt_" not in f:
            t = pd.read_parquet(f)
            li7[Path(f).name.replace("_head_full.parquet", "")] = dict(n=len(t), rho=rho(t.D_head, t.prev))
    li_git = subprocess.run(["git", "-C", a.li_src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    summary = dict(
        model=MODEL_NAME, standin=a.standin, seed=a.seed, heads=len(df),
        checkpoint=dict(dir=str(CKPT), source_revision=json.load(open(CKPT / "source-revision.json")),
                        safetensors_sha256=sha(CKPT / "model.safetensors"),
                        claim5_recorded_sha256=c5json["model"]["files"]["model.safetensors"]["sha256"]),
        li_commit=li_git, driver_sha256=driver_sha,
        versions=dict(python=platform.python_version(), torch=torch.__version__,
                      transformers=__import__("transformers").__version__,
                      transformer_lens=__import__("importlib.metadata").metadata.version("transformer-lens")),
        witnesses=dict(
            score_reconstruction_max_abs=recon, diagonal_logit_match_max_abs=diag,
            fastpath_dir_frac_abs_diff=abs(fast_df0 - full_df0),
            claim5_detector_tl_vs_stored_max_abs=(None if a.standin else
                                                  float(np.abs(df.prev_c5_tl - df.prev_c5_stored).max())),
            claim5_passages=n_pass),
        D_head_median=float(df.D_head.median()), D_head_null_median=float(df.D_head_null_median.median()),
        readouts=res, li_seven_models_D_head_prev=li7,
        notes=["Li's M = W_Q W_K^T excludes the QK biases; the claim-5 kernel is built only from biases.",
               "Li's random tokens are drawn from d_vocab = 151936, which includes 271 untrained padding ids.",
               "BOS for Li's detector is <|endoftext|> (151643); Qwen2.5 has no separate BOS."],
        seconds=round(time.time() - t0, 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    log("done")
    for k, v in res.items():
        print(f"  {k:52s} rho={v['rho']:+.3f}  95% CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    print(f"  median D_head {summary['D_head_median']:.3f} vs null {summary['D_head_null_median']:.3f}")
    print("  witnesses:", json.dumps(summary["witnesses"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
