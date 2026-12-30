"""W1 of `prereg/binder-move-capacity.md`: §4 (test), §6 (W0b), §8 (addendum: prompts, tokenization, bf16).

    PYTHONPATH=src python examples/binder_move_w1.py prompts MODEL    # §8.1-8.2, CPU: prompts + tokenization stop rule
    PYTHONPATH=src python examples/binder_move_w1.py check   MODEL    # §8.3 hard check, bf16 (MODEL also qwen25-05b)
    PYTHONPATH=src python examples/binder_move_w1.py run     MODEL    # the measurement on the held-out N and V items
    PYTHONPATH=src python examples/binder_move_w1.py stats   MODEL    # §4 and §6 statistics against the W0 / W0b seals

MODEL is goedel or stepfun. The GPU steps take one model at a time: 12 GB of GPU memory, and up to 14 GB of host memory
for the layers that do not fit. The weights are read from `checkpoints/`, the tokenizers from the Hugging Face cache at
the registered revisions. `stats` also needs the control arrays that the two seal scripts write to `outputs/`.

**Measurement, factored.** Head h's linear write at position s is `o_h = W_O,h z̃_h` with `z̃_h = z_h − b_v,g(h)`
(the harness's `head_writes`). `run` stores `z̃_h(x, s)/ρ(x, s)` for every layer and head at s1 and s2. `stats` forms
`δ̄_h(s) = W_O,h · mean over pairs [z̃_h/ρ (∀∃ member) − z̃_h/ρ (∃∀ member)]`, which equals the registered mean of
`o_h/ρ` differences because `W_O,h` is linear, and from it
- §4: `Δ_h(s) = r_dᵀ δ̄_h(s)` (the direct contribution to the d_s logit contrast), ranked by `|Δ_h(s)|`;
- §6: `β_h(s) = |r_dᵀ δ̄_h(s)| / (‖r_d‖ ‖δ̄_h(s)‖)`,
with `r_d = γ_f ⊙ W_Uᵀ d` in float64 from the stored weights. `‖r_d‖` must equal the W0b seal's reader norms.

**Pairs.** In each wording group (N, V) a pair is (pair id, k): the ∀∃ and ∃∀ items of one template instance in
the same wording slot k ∈ {1, 2}; 24 pair ids × 2 = 48 pairs per group, as §8.1 counts. Δ and β depend only on the
mean difference, which does not depend on the matching; the paired-flip baseline row does.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HUB = Path.home() / ".cache/huggingface/hub"
ITEMS = ROOT / "prereg/binder-move-sentences.json"
ITEMS_SHA = "0732e910d8d157bf15d8ab4294cf164cb72cd7b699f83dafcbdcdc18604ec382"
# sha256 over all prompts of the recorded runs; `prompts` stops if it builds anything else
PROMPTS_SHA = {"goedel": "29662cbd86f601a7c324be2855706eaf62ed6b65ff3f5b2ebb36cd3bfd395007",
               "stepfun": "5c8006e8f90e79f0e881f4ab9c3a9f3bf56e1638cbed42453fe496155dff48a4"}
THEOREM_NAME = "step2_statement"
OUT = ROOT / "outputs/binder-move-w1"
RES = ROOT / "results"
W0_SEAL = RES / "binder-move-capacity-seal.json"
W0B_SEAL = RES / "binder-move-alignment-seal.json"

FORALL, EXISTS = [54700], [11995, 225]
TOL_CHECK = 1e-2          # §8.3
GPU_WEIGHT_GIB = 8.5      # weights kept on the GPU; the rest of the 11 GiB holds activations

MODELS = {
    "goedel": {
        "key": "goedel-formalizer-v2-8b",
        "snapshot": HUB / "models--Goedel-LM--Goedel-Formalizer-V2-8B/snapshots/fe2d362d899601abe79d7d5e95eaa7fe9883a0cb",
        "tokenizer_sha": "aeb13307a71acd8f",
        "forced": "<think>\n\n</think>\n\n```lean4\nimport Mathlib\n\ntheorem step2_statement :",
    },
    "stepfun": {
        "key": "stepfun-formalizer-7b",
        "snapshot": HUB / "models--stepfun-ai--StepFun-Formalizer-7B/snapshots/fb0dc612761fecd64ebbc489c2a3417e9ea01968",
        "tokenizer_sha": "88145e3c3249adc2",
        "forced": "\n\n</think>\n\n```Lean4\nimport Mathlib\n\ntheorem step2_statement :",
    },
}
QWEN05 = ROOT / "checkpoints/previous-token-qwen25-05b"


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def weights_dir(model):
    return ROOT / "checkpoints" / MODELS[model]["key"]


# ------------------------------------------------------------------ items and prompts (§8.1)

def load_items():
    if sha_file(ITEMS) != ITEMS_SHA:
        raise SystemExit(f"{ITEMS}: sha256 differs from the registered one")
    return json.loads(ITEMS.read_text(encoding="utf-8"))


def heldout(items):
    return items["heldout"]


def development(items):
    return items["development"]


def tokenizer(model):
    from transformers import AutoTokenizer
    snap = MODELS[model]["snapshot"]
    if sha_file(snap / "tokenizer.json")[:16] != MODELS[model]["tokenizer_sha"]:
        raise SystemExit(f"{model}: tokenizer.json differs from the registered one")
    return AutoTokenizer.from_pretrained(snap)


def user_text(model, text):
    """The model card's own prompt, with the required header `import Mathlib` alone (§8.1)."""
    if model == "goedel":
        return ("Please autoformalize the following natural language problem statement in Lean 4. "
                f"Use the following theorem name: {THEOREM_NAME}\n"
                "The natural language statement is: \n"
                f"{text.strip()}\n\nYour code should start with:\n```lean4\nimport Mathlib\n```\n"
                "Think before you provide the lean statement.")
    return ("Please autoformalize the following problem in Lean 4 with a header. "
            f"Use the following theorem names: {THEOREM_NAME}.\n\n"
            f"{text.strip()}\n\nYour code should start with:\n```Lean4\nimport Mathlib\n\n```\n")


def render(model, user, tok):
    """The model card's chat format, with the registered snapshot's tokenizer."""
    if model == "stepfun":
        chat = [{"role": "system", "content": "You are an expert in mathematics and Lean 4."},
                {"role": "user", "content": user}]
        p = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) + "<think>"
        return p.removeprefix(tok.bos_token)
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


def encode(tok, s, model):
    """Token ids. StepFun gets exactly one BOS (§8.1's single-BOS rule): `render` strips the template's copy, and
    under transformers 5.9 this tokenizer adds none itself despite `add_bos_token` (measured)."""
    ids = tok(s, add_special_tokens=False)["input_ids"]
    return [tok.bos_token_id] + ids if model == "stepfun" else ids


def build(model, rows, tok):
    """Prompt ids for each item, with the §8.2 stop rule. Returns (records, stops)."""
    forced = MODELS[model]["forced"]
    out, stops = [], []
    for r in rows:
        text = render(model, user_text(model, r["text"]), tok) + forced
        P = encode(tok, text, model)
        A, E = encode(tok, text + " ∀", model), encode(tok, text + " ∃", model)
        ok = A == P + FORALL and E == P + EXISTS
        bos = [i for i, t in enumerate(P) if t == tok.bos_token_id] if tok.bos_token_id is not None else []
        ok_bos = (bos == [0]) if model == "stepfun" else (bos == [])
        if not (ok and ok_bos):
            stops.append({"name": r["name"], "group": r["group"], "k": r["k"], "tail_A": A[len(P) - 2:],
                          "tail_E": E[len(P) - 2:], "bos_positions": bos})
        out.append({"name": r["name"], "group": r["group"], "k": r["k"], "pair": r["pair"], "label": r["label"],
                    "template": r["template"], "ids": P, "prompt_sha256": sha_text(text)})
    return out, stops


def cmd_prompts(model):
    items = load_items()
    tok = tokenizer(model)
    held, stops_h = build(model, heldout(items), tok)
    dev, stops_d = build(model, development(items), tok)
    rep = {"model": model, "heldout": len(held), "development": len(dev), "stops": stops_h + stops_d,
           "prompt_tokens": {"min": min(len(x["ids"]) for x in held), "max": max(len(x["ids"]) for x in held)},
           "items_sha256": ITEMS_SHA, "prompts_sha256": sha_text(json.dumps([x["prompt_sha256"] for x in held]))}
    if rep["prompts_sha256"] != PROMPTS_SHA[model]:
        raise SystemExit(f"{model}: the prompts differ from those of the recorded run")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"prompts-{model}.json").write_text(json.dumps({"report": rep, "heldout": held, "development": dev}) + "\n")
    print(json.dumps(rep, indent=1))
    if stops_h or stops_d:
        print("STOP (§8.2): the move does not tokenize as registered in context", file=sys.stderr)
        return 3
    return 0


def load_prompts(model):
    d = json.loads((OUT / f"prompts-{model}.json").read_text())
    if d["report"]["stops"]:
        raise SystemExit("§8.2 stop recorded for this model")
    return d


# ------------------------------------------------------------------ model loading

def offload_layers(path, gib=GPU_WEIGHT_GIB):
    """The middle decoder layers that do not fit in `gib` of GPU memory next to the embeddings, the head,
    and layers 0 and L−1 (which stay on the GPU: §8.3 checks them)."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from accelerate import init_empty_weights
    with init_empty_weights():
        meta = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path))
    nbytes = lambda m: sum(p.numel() for p in m.parameters()) * 2     # bf16
    L = len(meta.model.layers)
    per_layer = nbytes(meta.model.layers[0])
    fixed = nbytes(meta) - L * per_layer
    room = int((gib * 2**30 - fixed) // per_layer)
    n_off = max(0, L - room)
    if n_off > L - 2:
        raise SystemExit("not enough GPU room for layers 0 and L−1")
    return list(range(L - 1 - n_off, L - 1))


def load_model(model):
    from weight_relations import activations as act
    path = weights_dir(model)
    off = offload_layers(path)
    t0 = time.time()
    m = act.load(path, compute="bf16", offload_layers=off)
    return m, off, round(time.time() - t0, 1)


# ------------------------------------------------------------------ §8.3 hard check

def cmd_check(model):
    import torch
    from weight_relations import activations as act
    if model == "qwen25-05b":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(QWEN05)
        items = development(load_items())
        texts = [render("goedel", user_text("goedel", r["text"]), tokenizer("goedel")) + MODELS["goedel"]["forced"]
                 for r in items]
        ids_list = [encode(tok, t, "goedel") + tok(" ∃", add_special_tokens=False)["input_ids"] for t in texts]
        m = act.load(QWEN05, compute="bf16")
        off, decide_layers = [], None
    else:
        d = load_prompts(model)
        ids_list = [x["ids"] + EXISTS for x in d["development"]]
        m, off, _ = load_model(model)
        L = m.config.num_hidden_layers
        decide_layers = [0, L - 1]
    rows = []
    for ids in ids_list:
        pos = [len(ids) - 3, len(ids) - 2, len(ids) - 1]    # s1, s2 and the token after the move
        dec = act.decomposition_check(m, ids, pos, layers=decide_layers)
        every = act.decomposition_check(m, ids, pos) if decide_layers is not None else dec
        rows.append({"tokens": len(ids), "decided_layers": dec, "all_layers": every})
    worst = {k: max(r["decided_layers"][k] for r in rows) for k in rows[0]["decided_layers"]}
    worst_all = {k: max(r["all_layers"][k] for r in rows) for k in rows[0]["all_layers"]}
    passed = worst["heads"] <= TOL_CHECK and worst["logits"] <= TOL_CHECK
    rep = {"model": model, "registration": "prereg/binder-move-capacity.md §8.3", "dtype": "bf16",
           "prompts": len(ids_list), "decided_layers": "all" if decide_layers is None else decide_layers,
           "offloaded_layers": off, "tolerance": TOL_CHECK, "decided_on": ["heads", "logits"],
           "worst_decided": worst, "worst_all_layers": worst_all, "pass": passed, "rows": rows,
           "cuda_peak_bytes": torch.cuda.max_memory_allocated(),
           "sources_sha256": {f: sha_file(ROOT / f) for f in ("src/weight_relations/activations.py",
                                                               "examples/binder_move_w1.py")}}
    RES.mkdir(exist_ok=True)
    (RES / f"binder-move-w1-check-{model}.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))
    if not passed:
        print("STOP (§8.3): decomposition error above 1e-2", file=sys.stderr)
        return 3
    return 0


# ------------------------------------------------------------------ the measurement

def whitespace_ids(tok):
    from weight_relations import activations as act
    return act.whitespace_start_ids(tok)


def cmd_run(model):
    import torch
    from weight_relations import activations as act
    chk = json.loads((RES / f"binder-move-w1-check-{model}.json").read_text())
    if not chk["pass"]:
        raise SystemExit("§8.3 check did not pass")
    d = load_prompts(model)
    held = d["heldout"]
    tok = tokenizer(model)
    ws = torch.as_tensor(whitespace_ids(tok), dtype=torch.long)
    m, off, load_s = load_model(model)
    layers = m.model.layers
    L, H = m.config.num_hidden_layers, m.config.num_attention_heads
    kv = m.config.num_key_value_heads
    dh = layers[0].self_attn.head_dim
    group = torch.arange(H) // (H // kv)
    bias = []
    for layer in layers:
        bv = act.value_bias(layer.self_attn)
        bias.append(None if bv is None else bv.float().cpu()[group])     # H × dh
    Z = np.zeros((len(held), L, 2, H, dh), dtype=np.float32)
    rho = np.zeros((len(held), 2), dtype=np.float64)
    scores = []
    t0 = time.time()
    for n, x in enumerate(held):
        P = x["ids"]
        s1, s2 = len(P) - 1, len(P)
        idsE = torch.as_tensor(P + EXISTS).view(1, -1).to(m.device)
        with torch.no_grad(), act.capture(m, [s1, s2], heads=True, residual=True) as st:
            outE = m(input_ids=idsE, use_cache=False)
        lpE = torch.log_softmax(outE.logits[0, [s1, s2, s2 + 1]].float(), -1).cpu()
        r = act.final_rms(m, torch.stack(st["resid"])[-1])                 # (2,)
        for i in range(L):
            z = st["z"][i].view(2, H, dh)
            if bias[i] is not None:
                z = z - bias[i]
            Z[n, i] = (z / r.view(2, 1, 1)).numpy()
        rho[n] = r.double().numpy()
        idsA = torch.as_tensor(P + FORALL).view(1, -1).to(m.device)
        with torch.no_grad():
            outA = m(input_ids=idsA, use_cache=False)
        lpA = torch.log_softmax(outA.logits[0, [s1, s1 + 1]].float(), -1).cpu()
        score_A = float(lpA[0, FORALL[0]] + torch.logsumexp(lpA[1, ws], 0))
        score_E = float(lpE[0, EXISTS[0]] + lpE[1, EXISTS[1]] + torch.logsumexp(lpE[2, ws], 0))
        scores.append({"name": x["name"], "group": x["group"], "k": x["k"], "pair": x["pair"], "label": x["label"],
                       "template": x["template"], "logp_forall": score_A, "logp_exists": score_E,
                       "s1_logit_gap_between_passes": float((lpA[0] - lpE[0]).abs().max())})
        if n % 16 == 0:
            print(f"{n}/{len(held)} {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / f"{model}-raw.npz"
    np.savez(raw, Z=Z, rho=rho, names=np.array([f"{x['name']}|{x['group']}|{x['k']}" for x in held]))
    rep = {"model": model, "registration": "prereg/binder-move-capacity.md §4, §6, §8", "dtype": "bf16",
           "items": len(held), "offloaded_layers": off, "load_seconds": load_s,
           "run_seconds": round(time.time() - t0, 1), "cuda_peak_bytes": torch.cuda.max_memory_allocated(),
           "raw_file": str(raw.relative_to(ROOT)), "raw_sha256": sha_file(raw),
           "prompts_sha256": d["report"]["prompts_sha256"], "items_sha256": ITEMS_SHA,
           "check_sha256": sha_file(RES / f"binder-move-w1-check-{model}.json"),
           "sources_sha256": {f: sha_file(ROOT / f) for f in ("src/weight_relations/activations.py",
                                                               "examples/binder_move_w1.py",
                                                               "prereg/binder-move-capacity.md")},
           "scores": scores}
    (RES / f"binder-move-w1-run-{model}.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "scores"}, indent=1))
    return 0


# ------------------------------------------------------------------ statistics (§4, §6)

def rankdata(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(1, len(a) + 1)
    vals, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(vals))
    np.add.at(sums, inv, r)
    return (sums / cnt)[inv]


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra @ rb) / math.sqrt((ra @ ra) * (rb @ rb)))


def readers(path, facts, dtype=np.float64):
    """r_d = γ_f ⊙ W_Uᵀ d for d1 and d2, from the stored weights."""
    from weight_relations import activations as act
    gam = act.checkpoint_tensor(path, "model.norm.weight").double().numpy()
    ids = sorted(set(FORALL + EXISTS + facts["completions_C"]))
    import torch
    W = act.checkpoint_tensor(path, "lm_head.weight")
    rows = {i: W[i].double().numpy() for i in ids}
    d1 = rows[54700] - rows[11995]
    d2 = rows[225] - np.mean([rows[t] for t in facts["completions_C"]], axis=0)
    return gam * d1, gam * d2


def cmd_stats(model):
    from weight_relations import activations as act
    run = json.loads((RES / f"binder-move-w1-run-{model}.json").read_text())
    raw = ROOT / run["raw_file"]
    if sha_file(raw) != run["raw_sha256"]:
        raise SystemExit("raw file differs from the run record")
    w0, w0b = json.loads(W0_SEAL.read_text()), json.loads(W0B_SEAL.read_text())
    key = MODELS[model]["key"]
    s0, sb = w0["models"][key], w0b["models"][key]
    if sha_file(W0_SEAL) != w0b["w0_seal_sha256"]:
        raise SystemExit("W0 seal differs from the one W0b recorded")
    caps = np.load(ROOT / s0["control_capacities_file"])
    if sha_file(ROOT / s0["control_capacities_file"]) != s0["control_capacities_sha256"]:
        raise SystemExit("control capacities differ from the seal")
    alis = np.load(ROOT / sb["control_alignments_file"])
    if sha_file(ROOT / sb["control_alignments_file"]) != sb["control_alignments_sha256"]:
        raise SystemExit("control alignments differ from the seal")
    path = weights_dir(model)
    r1, r2 = readers(path, w0["token_facts"])
    norms = {"d1": float(np.linalg.norm(r1)), "d2": float(np.linalg.norm(r2))}
    drift = max(abs(norms[k] / sb["reader_norms"][k] - 1) for k in norms)
    if drift > 1e-9:
        raise SystemExit(f"reader norms differ from the W0b seal: {norms} vs {sb['reader_norms']}")
    Z = np.load(raw)["Z"]                                      # items × L × 2 × H × dh
    sc = run["scores"]
    n_items, L, _, H, dh = Z.shape
    # pairs: (group, pair, k), ∀∃ member minus ∃∀ member
    idx = {(x["group"], x["pair"], x["k"], x["label"]): i for i, x in enumerate(sc)}
    pairs = {g: sorted({(x["pair"], x["k"]) for x in sc if x["group"] == g}) for g in ("N", "V")}
    for g in pairs:
        if len(pairs[g]) != 48:
            raise SystemExit(f"{g}: {len(pairs[g])} pairs, not 48")
    def mean_diff(groups):
        ia = [idx[(g, p, k, "AE")] for g in groups for p, k in pairs[g]]
        ie = [idx[(g, p, k, "EA")] for g in groups for p, k in pairs[g]]
        return Z[ia].astype(np.float64).mean(0) - Z[ie].astype(np.float64).mean(0)     # L × 2 × H × dh
    splits = {"N": mean_diff(["N"]), "V": mean_diff(["V"]), "pooled": mean_diff(["N", "V"])}
    # Δ and β per split, position, head
    meas = {sp: {"Delta": np.zeros((2, L, H)), "beta": np.zeros((2, L, H))} for sp in splits}
    for l in range(L):
        Wo = act.checkpoint_tensor(path, f"model.layers.{l}.self_attn.o_proj.weight").double().numpy()   # D × H·dh
        Wo = Wo.reshape(Wo.shape[0], H, dh)
        for s, r in ((0, r1), (1, r2)):
            u = np.einsum("d,dhk->hk", r, Wo)                  # W_O,hᵀ r_d
            for sp, md in splits.items():
                m_ = md[l, s]                                  # H × dh
                delta = np.einsum("hk,hk->h", u, m_)
                full = np.einsum("dhk,hk->hd", Wo, m_)         # δ̄_h, H × D
                meas[sp]["Delta"][s, l] = delta
                meas[sp]["beta"][s, l] = np.abs(delta) / (np.linalg.norm(r) * np.linalg.norm(full, axis=1))
    out = {}
    pos_names = ("s1", "s2")
    for sp in splits:
        for s, d in ((0, "d1"), (1, "d2")):
            absD = np.abs(meas[sp]["Delta"][s]).ravel()
            beta = meas[sp]["beta"][s].ravel()
            c = np.array(s0[d]["values"]).ravel()
            f = np.array(s0["direction_free"]["values"]).ravel()
            alpha = np.array(sb[f"alpha_{d}"]["values"]).ravel()
            fo = np.array(sb["operator_norm"]["values"]).ravel()
            pred0 = np.zeros((L, H), bool)
            for l, h in s0[d]["predicted"]:
                pred0[l, h] = True
            predb = np.zeros((L, H), bool)
            for l, h in sb[f"alpha_{d}"]["predicted"]:
                predb[l, h] = True
            rho_c = spearman(c, absD)
            rho_f = spearman(f, absD)
            rho_fo0 = spearman(fo, absD)          # §6 correction 1: W0 is reported against f°_h too
            rand0 = [spearman(caps[j].ravel(), absD) for j in range(caps.shape[0])]
            n0 = int(sum(x >= rho_c for x in rand0))
            rho_a = spearman(alpha, beta)
            rho_fo = spearman(fo, beta)
            randb = [spearman(alis[j].ravel(), beta) for j in range(alis.shape[0])]
            nb = int(sum(x >= rho_a for x in randb))
            out[f"{sp}/{pos_names[s]}"] = {
                "W0": {"spearman_c_absDelta": rho_c, "spearman_f_absDelta": rho_f, "spearman_fo_absDelta": rho_fo0,
                       "random_spearmans_at_least": n0, "random_spearman_median": float(np.median(rand0)),
                       "mean_absDelta_predicted": float(absD[pred0.ravel()].mean()),
                       "mean_absDelta_rest": float(absD[~pred0.ravel()].mean()),
                       "binder_specific": bool(rho_c > rho_f and n0 <= 5),
                       "binder_specific_against_fo": bool(rho_c > rho_fo0 and n0 <= 5)},
                "W0b": {"spearman_alpha_beta": rho_a, "spearman_fo_beta": rho_fo,
                        "random_spearmans_at_least": nb, "random_spearman_median": float(np.median(randb)),
                        "mean_beta_predicted": float(beta[predb.ravel()].mean()),
                        "mean_beta_rest": float(beta[~predb.ravel()].mean()),
                        "scale_free_binder_specific": bool(rho_a > 0 and rho_a > rho_fo and nb <= 5)},
            }
    # baseline rows: paired flip on move scores, by wording
    flip = {}
    for g in ("N", "V"):
        right = 0
        for p, k in pairs[g]:
            a, e = sc[idx[(g, p, k, "AE")]], sc[idx[(g, p, k, "EA")]]
            right += (a["logp_forall"] > a["logp_exists"]) and (e["logp_exists"] > e["logp_forall"])
        flip[g] = f"{right}/{len(pairs[g])}"
    rep = {"model": model, "registration": "prereg/binder-move-capacity.md §4 (W0 reading), §6 (W0b reading)",
           "reader_norms": norms, "reader_norm_relative_drift_vs_seal": drift,
           "readings_at_s1_pooled": {"W0_binder_specific": out["pooled/s1"]["W0"]["binder_specific"],
                                     "W0b_scale_free_binder_specific": out["pooled/s1"]["W0b"]["scale_free_binder_specific"]},
           "statistics": out, "baseline_paired_flip": flip,
           "run_sha256": sha_file(RES / f"binder-move-w1-run-{model}.json"),
           "sources_sha256": {f: sha_file(ROOT / f) for f in ("examples/binder_move_w1.py",
                                                               "src/weight_relations/activations.py")}}
    np.savez(OUT / f"{model}-measures.npz", **{f"{sp}_{q}": meas[sp][q] for sp in meas for q in meas[sp]})
    (RES / f"binder-move-w1-stats-{model}.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "statistics"}, indent=1))
    for k, v in out.items():
        print(k, "W0", {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v["W0"].items()})
        print(k, "W0b", {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v["W0b"].items()})
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prompts", "check", "run", "stats"))
    ap.add_argument("model", choices=("goedel", "stepfun", "qwen25-05b"))
    a = ap.parse_args()
    if a.model == "qwen25-05b" and a.cmd != "check":
        raise SystemExit("qwen25-05b is for the §8.3 check only")
    return {"prompts": cmd_prompts, "check": cmd_check, "run": cmd_run, "stats": cmd_stats}[a.cmd](a.model)


if __name__ == "__main__":
    sys.exit(main())
