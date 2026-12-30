"""Weight-only direct-logit capacities for the first binder move.

Definitions are frozen in ``prereg/binder-move-capacity.md`` (W0). No forward
pass and no sentence input: only weight tensors and a fixed list of strings
whose token ids are checked against the registration.

For query head h with KV head g, the linear part of its write map is
``M_h = W_O,h W_V,g diag(gamma_layer)`` and its capacity for a vocabulary
contrast d is ``c_h(d) = ||(gamma_f * W_U^T d)^T M_h||_2``. With
``u_h = r^T W_O,h`` and the KV group's Gram matrix ``G_g = W~_V,g W~_V,g^T``
this is ``sqrt(u_h^T G_g u_h)``, so no D x D product is formed.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .spectral import gqa_kv_head, thin_singular_values

FORALL = 54700          # " ∀"
PREFIX = 11995          # " " + bytes E2 88: first token of " ∃" and of 59 other U+22xx symbols
EXISTS_TAIL = 225       # byte 0x83, completes " ∃" after PREFIX
REGULAR_VOCAB = 151643  # ids below this are ordinary BPE tokens in both tokenizers
CONTROL_SEED = 20261122
N_CONTROLS = 100

EXPECTED_IDS = {
    " ∀": [54700],
    " ∃": [11995, 225],
    " ∀ x": [54700, 856],
    " ∃ x": [11995, 225, 856],
    " ∀ᶠ": [54700, 149007],
    " ∃ᶠ": [11995, 225, 149007],
    " ∃!": [11995, 225, 0],
    ":\n  ∀ x": [510, 220, 54700, 856],
}
_CONTROL_WORD = re.compile(r" [A-Za-z]{1,12}")


@dataclass(frozen=True)
class TokenFacts:
    completions: tuple[int, ...]   # C: second tokens of the 59 non-∃ symbols sharing PREFIX
    prefix_symbols: str            # the 60 symbols whose " "+symbol starts with PREFIX
    single_symbols: str            # symbols whose " "+symbol is one token


def check_token_facts(tokenizers) -> TokenFacts:
    """Verify the registered ids in every tokenizer and derive C; raise on any mismatch."""
    for tok in tokenizers:
        for text, ids in EXPECTED_IDS.items():
            got = tok.encode(text, add_special_tokens=False).ids
            if got != ids:
                raise ValueError(f"token facts differ from registration: {text!r} -> {got}, expected {ids}")
    first = tokenizers[0]
    prefix_syms, singles, completions = [], [], {}
    for cp in range(0x2200, 0x2300):
        ch = chr(cp)
        ids = first.encode(" " + ch, add_special_tokens=False).ids
        for tok in tokenizers[1:]:
            if tok.encode(" " + ch, add_special_tokens=False).ids != ids:
                raise ValueError(f"tokenizers disagree on {ch!r}")
        if ids[0] == PREFIX:
            if len(ids) != 2:
                raise ValueError(f"{ch!r} continues PREFIX with {len(ids) - 1} tokens; registration assumes one")
            prefix_syms.append(ch)
            completions[ch] = ids[1]
        elif len(ids) == 1:
            singles.append(ch)
    if completions.get("∃") != EXISTS_TAIL:
        raise ValueError("∃ does not complete PREFIX with the registered tail")
    c = sorted(v for k, v in completions.items() if k != "∃")
    if len(prefix_syms) != 60 or len(c) != 59 or len(set(c)) != 59 or EXISTS_TAIL in c:
        raise ValueError("completion set C differs from registration (60 prefix symbols, 59 distinct others)")
    return TokenFacts(tuple(c), "".join(prefix_syms), "".join(singles))


def control_pool(tokenizers) -> list[int]:
    """Ids below REGULAR_VOCAB decoding, identically in every tokenizer, to a space + 1-12 ASCII letters."""
    pool = []
    for i in range(REGULAR_VOCAB):
        texts = {tok.decode([i]) for tok in tokenizers}
        if len(texts) == 1 and _CONTROL_WORD.fullmatch(texts.pop()):
            pool.append(i)
    return pool


def control_pairs(pool, n: int = N_CONTROLS, seed: int = CONTROL_SEED) -> list[tuple[int, int]]:
    """Registered draw: from the sorted pool, two distinct ids per pair, numpy default_rng(seed)."""
    ordered = sorted(pool)
    rng = np.random.default_rng(seed)
    pairs = []
    for _ in range(n):
        a, b = rng.choice(len(ordered), size=2, replace=False)
        pairs.append((int(ordered[a]), int(ordered[b])))
    return pairs


def contrast_matrix(ids: list[int], contrasts: list[dict[int, float]]) -> np.ndarray:
    """Rows = contrasts as coefficient vectors over the given vocabulary rows."""
    pos = {t: k for k, t in enumerate(ids)}
    out = np.zeros((len(contrasts), len(ids)))
    for r, coeffs in enumerate(contrasts):
        for t, w in coeffs.items():
            out[r, pos[t]] += w
    return out


def registered_contrasts(facts: TokenFacts, pairs) -> tuple[list[int], list[dict[int, float]]]:
    """d1, d2, then the control contrasts e_a - e_b, as coefficients over a sorted id list."""
    d1 = {FORALL: 1.0, PREFIX: -1.0}
    d2 = {EXISTS_TAIL: 1.0}
    for t in facts.completions:
        d2[t] = d2.get(t, 0.0) - 1.0 / len(facts.completions)
    controls = [{a: 1.0, b: -1.0} for a, b in pairs]
    contrasts = [d1, d2] + controls
    ids = sorted({t for c in contrasts for t in c})
    return ids, contrasts


def residual_directions(unembed_rows: np.ndarray, final_gain: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """r = gamma_f * (W_U^T d) for each contrast row of `coeffs` (rows of W_U given for its ids)."""
    w = np.asarray(unembed_rows, dtype=np.float64) * np.asarray(final_gain, dtype=np.float64)[None, :]
    return np.asarray(coeffs, dtype=np.float64) @ w


def head_capacities(directions: np.ndarray, o_proj: np.ndarray, v_proj_folded: np.ndarray,
                    num_heads: int, num_kv_heads: int, head_dim: int) -> np.ndarray:
    """c[k, h] = ||directions[k]^T W_O,h W~_V,g||_2 for one layer.

    o_proj: (D, num_heads*head_dim) as stored; v_proj_folded: (num_kv_heads*head_dim, D),
    already multiplied column-wise by the layer's input RMSNorm gain.
    """
    r = np.asarray(directions, dtype=np.float64)
    o = np.asarray(o_proj, dtype=np.float64)
    v = np.asarray(v_proj_folded, dtype=np.float64)
    u = (r @ o).reshape(r.shape[0], num_heads, head_dim)
    out = np.empty((r.shape[0], num_heads))
    grams = [v[g * head_dim:(g + 1) * head_dim] @ v[g * head_dim:(g + 1) * head_dim].T
             for g in range(num_kv_heads)]
    for h in range(num_heads):
        g = gqa_kv_head(h, num_heads, num_kv_heads)
        uh = u[:, h, :]
        out[:, h] = np.sqrt(np.maximum(np.einsum("ki,ij,kj->k", uh, grams[g], uh), 0.0))
    return out


def free_capacities(final_gain: np.ndarray, o_proj: np.ndarray, v_proj_folded: np.ndarray,
                    num_heads: int, num_kv_heads: int, head_dim: int) -> np.ndarray:
    """f_h = ||diag(gamma_f) W_O,h W~_V,g||_2 (spectral norm, thin QR), the direction-free control."""
    o = np.asarray(o_proj, dtype=np.float64) * np.asarray(final_gain, dtype=np.float64)[:, None]
    v = np.asarray(v_proj_folded, dtype=np.float64)
    out = np.empty(num_heads)
    for h in range(num_heads):
        g = gqa_kv_head(h, num_heads, num_kv_heads)
        s = thin_singular_values(o[:, h * head_dim:(h + 1) * head_dim], v[g * head_dim:(g + 1) * head_dim])
        out[h] = float(s[0]) if s.size else 0.0
    return out


def operator_norms(o_proj: np.ndarray, v_proj_folded: np.ndarray,
                   num_heads: int, num_kv_heads: int, head_dim: int) -> np.ndarray:
    """f°_h = ||W_O,h W~_V,g||_2 in the residual's Euclidean metric (addendum W0b).

    Unlike W0's f_h, no final gain sits on the write side, so folding gamma_f
    into W_U leaves it unchanged.
    """
    d = np.asarray(o_proj).shape[0]
    return free_capacities(np.ones(d), o_proj, v_proj_folded, num_heads, num_kv_heads, head_dim)


def alignments(capacities: np.ndarray, direction_norms: np.ndarray, op_norms: np.ndarray) -> np.ndarray:
    """alpha[k, h] = c[k, h] / (||r_k|| f°_h), in [0, 1] up to rounding (addendum W0b)."""
    caps = np.asarray(capacities, dtype=np.float64)
    return caps / (np.asarray(direction_norms, dtype=np.float64)[:, None]
                   * np.asarray(op_norms, dtype=np.float64)[None, :])


def rank_heads(values: np.ndarray) -> list[tuple[int, int]]:
    """(layer, head) in descending value, ties broken by layer then head. values: (layers, heads)."""
    layers, heads = values.shape
    keys = [(-float(values[l, h]), l, h) for l in range(layers) for h in range(heads)]
    return [(l, h) for _, l, h in sorted(keys)]


def predicted_heads(values: np.ndarray, fraction: float = 0.10) -> list[tuple[int, int]]:
    order = rank_heads(values)
    return order[:math.ceil(fraction * len(order))]
