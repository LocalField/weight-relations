"""Activation harness: residual states, per-head linear writes, the final-norm RMS, and move scores.

Built for W1 of `prereg/binder-move-capacity.md` (§4, §6). Torch and Transformers are imported only when these
helpers are called.
Hooks only observe: no module output is replaced.

Quantities, for a causal Qwen2 or Qwen3 model run with eager attention:

- ``resid[l]``: the residual stream entering decoder layer ``l`` (``l = 0 .. L-1``), and ``resid[L]``: the
  stream leaving the last layer, before the final norm.
- ``z_h(s)``: head ``h``'s attention output at position ``s``, the ``h``-th ``head_dim`` slice of
  ``o_proj``'s input. It contains the value bias: ``z_h = Σ_t a_t (W_V,g x_t + b_v,g)`` with ``Σ_t a_t = 1``.
- ``o_h(s) = W_O[:, h] (z_h(s) − b_v,g(h))``: head ``h``'s **linear write**. The constant ``W_O[:, h] b_v,g``
  is excluded, as registered in the prereg's §6, correction 2. ``g(h) = h // num_key_value_groups``, the
  grouping Transformers' ``repeat_kv`` uses.
- ``rho(s) = sqrt(mean(resid[L](s)²) + eps)``: the final norm's RMS, with the module's own ``eps``.

8-bit models: ``W_O`` is dequantized to float32 once per layer, so ``o_h`` is exact for the 8-bit weights.
The model's own int8 ``o_proj`` also quantizes its input activations, so ``Σ_h o_h + const`` differs from
the output the model actually used by that error. ``decomposition_check`` reports the difference; it is a
stated limit, not corrected.
"""
import json
from contextlib import contextmanager
from pathlib import Path

DTYPES = ("bf16", "fp16", "fp32")
WHITESPACE_BYTES = frozenset(b" \t\n\r\x0b\x0c")


def _torch():
    import torch
    return torch


# ------------------------------------------------------------------ loading

def offload_map(path, offload_layers, device=0):
    """An explicit accelerate device map: every module on ``device`` except the decoder layers listed in
    ``offload_layers``, which are held in host RAM and streamed to ``device`` for their forward pass."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from accelerate import init_empty_weights
    with init_empty_weights():
        meta = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path))
    dm = {}
    for name, _ in meta.named_children():
        if name == "model":
            for sub, _ in meta.model.named_children():
                if sub == "layers":
                    for i in range(len(meta.model.layers)):
                        dm[f"model.layers.{i}"] = "cpu" if i in set(offload_layers) else device
                else:
                    dm[f"model.{sub}"] = device
        else:
            dm[name] = device
    return dm


def tag_modules(model, path):
    """Record each module's qualified name and the checkpoint directory, so that a weight accelerate keeps
    on the ``meta`` device (an offloaded layer) can be read from the checkpoint by ``param``."""
    for name, mod in model.named_modules():
        mod._wr_name = name
        mod._wr_ckpt = str(path)
    return model


_INDEX = {}


def checkpoint_tensor(path, key):
    """One tensor, as stored, from a safetensors checkpoint (sharded with an index, or a single file). A tied
    ``lm_head.weight`` that is not stored is read as ``model.embed_tokens.weight``."""
    from safetensors import safe_open
    path = Path(path)
    if path not in _INDEX:
        idx = path / "model.safetensors.index.json"
        _INDEX[path] = (json.loads(idx.read_text())["weight_map"] if idx.exists() else None)
    wm = _INDEX[path]
    if wm is not None and key not in wm and key == "lm_head.weight":
        key = "model.embed_tokens.weight"
    fname = wm[key] if wm is not None else "model.safetensors"
    with safe_open(str(path / fname), framework="pt") as f:
        if wm is None and key not in f.keys() and key == "lm_head.weight":
            key = "model.embed_tokens.weight"
        return f.get_tensor(key)


def param(module, attr):
    """``module.<attr>`` as a real tensor: read from the checkpoint if accelerate holds it on ``meta``."""
    t = getattr(module, attr, None)
    if t is None or not t.is_meta:
        return t
    return checkpoint_tensor(module._wr_ckpt, f"{module._wr_name}.{attr}")


def load(path, *, quant="none", compute="fp32", device="cuda", offload_layers=()):
    """Load a causal LM as ccm's `harness/attn/run_attn.py` does: eager attention; ``quant`` none/8bit.
    With ``offload_layers`` (indices of decoder layers), those layers are held in host RAM by accelerate and
    streamed to the GPU for their forward pass; their weights read through ``param`` (prereg W1 addendum §8.3)."""
    torch = _torch()
    from transformers import AutoModelForCausalLM
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[compute]
    kw = {"attn_implementation": "eager", "dtype": dtype}
    if offload_layers:
        if quant != "none":
            raise ValueError("offload_layers is for unquantized models")
        kw["device_map"] = offload_map(path, offload_layers)
        model = AutoModelForCausalLM.from_pretrained(path, **kw)
        return tag_modules(model, path).eval()
    if quant == "8bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kw["device_map"] = {"": 0}
    elif quant != "none":
        raise ValueError(f"quant must be none or 8bit, not {quant!r}")
    model = AutoModelForCausalLM.from_pretrained(path, **kw)
    if quant == "none":
        model = model.to(device)
    return tag_modules(model, path).eval()


def tiny_model(family, *, seed=20261128, layers=2, vocab=40):
    """A tiny random Qwen2 or Qwen3 in float32 with nontrivial biases and norm gains (for checks)."""
    torch = _torch()
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
    Config, Model = {"qwen2": (Qwen2Config, Qwen2ForCausalLM), "qwen3": (Qwen3Config, Qwen3ForCausalLM)}[family]
    torch.manual_seed(seed)
    config = Config(vocab_size=vocab, hidden_size=32, intermediate_size=24, num_hidden_layers=layers,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-5,
                    max_position_embeddings=64, attention_dropout=0.0, tie_word_embeddings=False)
    config._attn_implementation = "eager"
    model = Model(config).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.normal_(0, .3 if p.ndim == 2 else .2)
            if name.endswith("norm.weight"):
                p.add_(1.0)
    return model


# ------------------------------------------------------------------ weights

def dense_weight(linear):
    """A Linear's weight as float32 (out, in); bitsandbytes int8 weights are dequantized."""
    torch = _torch()
    w = param(linear, "weight")
    scb = getattr(w, "SCB", None)
    if scb is None:
        scb = getattr(getattr(linear, "state", None), "SCB", None)
    if w.dtype == torch.int8:
        if scb is None:
            raise RuntimeError("int8 weight without SCB row scales")
        return w.data.float() * (scb.float().view(-1, 1) / 127.0)
    return w.detach().float()


def head_layout(attn):
    """(num heads, num kv heads, head_dim) of one self-attention module."""
    cfg = attn.config
    heads = cfg.num_attention_heads
    kv = cfg.num_key_value_heads
    return heads, kv, attn.head_dim


def value_bias(attn):
    """(kv heads, head_dim) float32 value bias, or None (Qwen3 has none)."""
    b = param(attn.v_proj, "bias")
    if b is None:
        return None
    _, kv, dh = head_layout(attn)
    return b.detach().float().view(kv, dh)


def head_writes(z, attn, w_o=None):
    """Per-head linear writes. ``z``: (P, heads·head_dim) o_proj inputs at P positions -> (P, heads, D)."""
    torch = _torch()
    heads, kv, dh = head_layout(attn)
    z = z.float().view(z.shape[0], heads, dh)
    bv = value_bias(attn)
    if bv is not None:
        group = torch.arange(heads, device=bv.device) // (heads // kv)
        z = z - bv[group].to(z.device)
    w_o = dense_weight(attn.o_proj) if w_o is None else w_o
    w_o = w_o.to(z.device).view(w_o.shape[0], heads, dh)
    return torch.einsum("phk,dhk->phd", z, w_o)


def head_constants(attn, w_o=None):
    """(heads, D): the constant part ``W_O[:, h] b_v,g(h)`` excluded from each linear write (zeros if no bias)."""
    torch = _torch()
    heads, kv, dh = head_layout(attn)
    w_o = dense_weight(attn.o_proj) if w_o is None else w_o
    bv = value_bias(attn)
    if bv is None:
        return torch.zeros(heads, w_o.shape[0])
    group = torch.arange(heads) // (heads // kv)
    return torch.einsum("hk,dhk->hd", bv.cpu()[group], w_o.cpu().view(w_o.shape[0], heads, dh))


# ------------------------------------------------------------------ capture

def _first_tensor(args, kwargs, name="hidden_states"):
    if args:
        return args[0]
    return kwargs[name]


@contextmanager
def capture(model, positions, *, heads=True, residual=True, parts=False):
    """Record, at the given sequence positions of batch row 0, the residual stream entering every layer and
    leaving the last one (``resid``), each layer's o_proj input (``z``), and with ``parts`` the attention and
    MLP outputs (``attn_out``, ``mlp_out``). Values are float32 on the CPU."""
    torch = _torch()
    pos = torch.as_tensor(list(positions), dtype=torch.long)
    layers = model.model.layers
    store = {"resid": [None] * (len(layers) + 1), "z": [None] * len(layers),
             "attn_out": [None] * len(layers), "mlp_out": [None] * len(layers)}
    handles = []

    def take(x):
        return x[0, pos.to(x.device)].detach().float().cpu()

    def pre_layer(i):
        def f(module, args, kwargs):
            store["resid"][i] = take(_first_tensor(args, kwargs))
        return f

    def pre_norm(module, args, kwargs):
        store["resid"][len(layers)] = take(_first_tensor(args, kwargs))

    def pre_oproj(i):
        def f(module, args, kwargs):
            store["z"][i] = take(_first_tensor(args, kwargs, "input"))
        return f

    def out_hook(key, i):
        def f(module, args, output):
            store[key][i] = take(output[0] if isinstance(output, tuple) else output)
        return f

    try:
        for i, layer in enumerate(layers):
            if residual:
                handles.append(layer.register_forward_pre_hook(pre_layer(i), with_kwargs=True))
            if heads:
                handles.append(layer.self_attn.o_proj.register_forward_pre_hook(pre_oproj(i), with_kwargs=True))
            if parts:
                handles.append(layer.self_attn.o_proj.register_forward_hook(out_hook("attn_out", i)))
                handles.append(layer.mlp.register_forward_hook(out_hook("mlp_out", i)))
        if residual:
            handles.append(model.model.norm.register_forward_pre_hook(pre_norm, with_kwargs=True))
        yield store
    finally:
        for h in handles:
            h.remove()


def final_rms(model, resid_last):
    """rho = sqrt(mean(x²) + eps) of the final norm, for rows of the last residual (float32)."""
    torch = _torch()
    eps = float(model.model.norm.variance_epsilon)
    x = resid_last.float()
    return torch.sqrt(x.pow(2).mean(-1) + eps)


def run(model, input_ids, positions, *, heads=True, residual=True):
    """One forward pass. Returns float32 CPU tensors: ``resid`` (L+1, P, D), ``rho`` (P,), ``logits`` (P, V),
    and with ``heads`` the per-head linear writes ``o`` (L, P, H, D)."""
    torch = _torch()
    ids = torch.as_tensor(input_ids).view(1, -1).to(model.device)
    with torch.no_grad(), capture(model, positions, heads=heads, residual=True) as st:
        out = model(input_ids=ids, use_cache=False)
    pos = torch.as_tensor(list(positions), dtype=torch.long)
    res = {"logits": out.logits[0, pos.to(out.logits.device)].detach().float().cpu()}
    resid = torch.stack(st["resid"])
    res["rho"] = final_rms(model, resid[-1])
    if residual:
        res["resid"] = resid
    if heads:
        res["o"] = torch.stack([head_writes(st["z"][i], layer.self_attn)
                                for i, layer in enumerate(model.model.layers)])
    return res


# ------------------------------------------------------------------ move scores

def _byte_decoder():
    """Inverse of the GPT-2 byte-to-unicode map that byte-level BPE (Qwen) token strings use."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def whitespace_start_ids(tokenizer):
    """Ids of ordinary (non-special) tokens whose first byte is ASCII whitespace."""
    dec = _byte_decoder()
    special = set(tokenizer.all_special_ids)
    added = set(getattr(tokenizer, "added_tokens_decoder", {}) or {})
    out = []
    for tok, i in tokenizer.get_vocab().items():
        if i in special or i in added or not tok:
            continue
        b = dec.get(tok[0])
        if b is not None and b in WHITESPACE_BYTES:
            out.append(i)
    return sorted(out)


def move_logprob(model, prompt_ids, candidates, ws_ids):
    """For each candidate (a list of token ids), teacher-forced
    log P(candidate | prompt) + log P(next token starts with whitespace | prompt, candidate)."""
    torch = _torch()
    ws = torch.as_tensor(ws_ids, dtype=torch.long)
    scores = []
    for cand in candidates:
        ids = torch.as_tensor(list(prompt_ids) + list(cand)).view(1, -1).to(model.device)
        with torch.no_grad():
            logp = torch.log_softmax(model(input_ids=ids, use_cache=False).logits[0].float(), -1).cpu()
        n = len(prompt_ids)
        lp = sum(float(logp[n - 1 + j, t]) for j, t in enumerate(cand))
        lp += float(torch.logsumexp(logp[n - 1 + len(cand), ws], 0))
        scores.append(lp)
    return scores


# ------------------------------------------------------------------ checks

def _rel(a, b):
    torch = _torch()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def decomposition_check(model, input_ids, positions, layers=None):
    """Relative errors of the bookkeeping the harness relies on, at the given positions:

    - ``heads``: Σ_h o_h + Σ_h W_O,h b_v,g(h) against the o_proj output the model computed (per layer, max);
    - ``z_recomputed``: each head's o_proj input against Σ_t a_t v_g(h),t rebuilt from the eager attention
      weights and v_proj (this, not ``heads``, tests the head-to-group map: the bias terms cancel in ``heads``);
    - ``residual``: resid[l+1] against resid[l] + attn_out[l] + mlp_out[l];
    - ``logits``: the model's logits against W_U (γ ⊙ resid[L] / rho).

    ``layers``: the decoder layers whose errors are taken (default all). Weights of offloaded layers are read
    through ``param``; ``v`` is rebuilt from the dense ``v_proj`` weight and bias."""
    torch = _torch()
    ids = torch.as_tensor(input_ids).view(1, -1).to(model.device)
    pos = torch.as_tensor(list(positions), dtype=torch.long)
    layers_ = model.model.layers
    full = [None] * len(layers_)   # full-length normed inputs of each layer, for the rebuild of z

    def keep_normed(i):
        def f(module, args, output):
            full[i] = output.detach()
        return f
    hs = [layer.input_layernorm.register_forward_hook(keep_normed(i)) for i, layer in enumerate(layers_)]
    try:
        with torch.no_grad(), capture(model, positions, heads=True, residual=True, parts=True) as st:
            out = model(input_ids=ids, use_cache=False, output_attentions=True)
    finally:
        for h in hs:
            h.remove()
    errs = {"heads": 0.0, "z_recomputed": 0.0, "residual": 0.0}
    chosen = set(range(len(layers_)) if layers is None else layers)
    layers = layers_
    for i, layer in enumerate(layers):
        if i not in chosen:
            continue
        attn = layer.self_attn
        heads, kv, dh = head_layout(attn)
        w_o = dense_weight(attn.o_proj)
        o = head_writes(st["z"][i], attn, w_o)
        total = o.sum(1) + head_constants(attn, w_o).sum(0)
        if attn.o_proj.bias is not None:
            total = total + attn.o_proj.bias.detach().float().cpu()
        errs["heads"] = max(errs["heads"], _rel(total, st["attn_out"][i]))
        # independent rebuild of z from the attention weights and the values
        with torch.no_grad():
            bv = param(attn.v_proj, "bias")
            x_n = full[i].float()
            v = torch.nn.functional.linear(x_n, dense_weight(attn.v_proj).to(x_n.device),
                                           None if bv is None else bv.float().to(x_n.device))
        v = v[0].view(-1, kv, dh)                                    # T × kv × dh
        a = out.attentions[i][0].float()                             # heads × T × T
        group = torch.arange(heads) // (heads // kv)
        z = torch.einsum("hst,thk->shk", a, v[:, group.to(v.device)])  # T × heads × dh
        z = z[pos.to(z.device)].reshape(len(pos), heads * dh).cpu()
        errs["z_recomputed"] = max(errs["z_recomputed"], _rel(z, st["z"][i]))
        nxt = st["resid"][i + 1]
        errs["residual"] = max(errs["residual"], _rel(st["resid"][i] + st["attn_out"][i] + st["mlp_out"][i], nxt))
    rho = final_rms(model, st["resid"][-1])
    gamma = param(model.model.norm, "weight").detach().float().cpu()
    w_u = dense_weight(model.lm_head).cpu()
    logits = (gamma * st["resid"][-1] / rho[:, None]) @ w_u.T
    errs["logits"] = _rel(logits, out.logits[0, pos.to(out.logits.device)].float().cpu())
    return errs
