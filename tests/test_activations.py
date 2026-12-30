"""Activation harness (`weight_relations.activations`) on tiny random Qwen2/Qwen3 models, CPU, float32.

The sum check (`heads`) cannot see a wrong head-to-group map: the value-bias terms cancel in it. The map is
tested by `z_recomputed` (the o_proj input rebuilt from the eager attention weights) and by a zero-embedding
witness, with a negative control showing the witness fails under the wrong map.
"""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from weight_relations import activations as act

TOL = 1e-5
CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "previous-token-qwen25-05b"


@pytest.mark.parametrize("family", ["qwen2", "qwen3"])
def test_decomposition_on_tiny_models(family):
    model = act.tiny_model(family, layers=3)
    ids = torch.randint(0, model.config.vocab_size, (11,), generator=torch.Generator().manual_seed(7))
    errs = act.decomposition_check(model, ids, [0, 4, 10])
    assert set(errs) == {"heads", "z_recomputed", "residual", "logits"}
    for name, e in errs.items():
        assert e <= TOL, f"{family} {name}: {e:.2e}"


@pytest.mark.parametrize("family", ["qwen2", "qwen3"])
def test_run_shapes_and_rho(family):
    model = act.tiny_model(family)
    cfg = model.config
    res = act.run(model, [1, 5, 9, 2, 3], [1, 4])
    assert res["o"].shape == (cfg.num_hidden_layers, 2, cfg.num_attention_heads, cfg.hidden_size)
    assert res["resid"].shape == (cfg.num_hidden_layers + 1, 2, cfg.hidden_size)
    assert res["logits"].shape == (2, cfg.vocab_size)
    x = res["resid"][-1]
    assert torch.allclose(res["rho"], torch.sqrt(x.pow(2).mean(-1) + cfg.rms_norm_eps))


def test_zero_embedding_witness_and_its_negative_control():
    model = act.tiny_model("qwen2")
    with torch.no_grad():
        model.model.embed_tokens.weight[0].zero_()
    attn = model.model.layers[0].self_attn
    assert attn.v_proj.bias.abs().max() > 0.05          # the witness needs a nonzero value bias
    with act.capture(model, range(6)) as st, torch.no_grad():
        model(input_ids=torch.zeros(1, 6, dtype=torch.long), use_cache=False)
    z = st["z"][0]
    o = act.head_writes(z, attn)
    assert o.abs().max() <= 1e-6                         # the value bias is all a zero input leaves
    # negative control: the wrong group map (h % kv instead of h // groups) leaves a nonzero write
    heads, kv, dh = act.head_layout(attn)
    wrong = z.view(-1, heads, dh) - act.value_bias(attn)[torch.arange(heads) % kv]
    assert wrong.abs().max() > 1e-2


def test_move_logprob_matches_direct_computation():
    model = act.tiny_model("qwen3")
    prompt, cand, ws = [3, 1, 4, 1, 5], [9, 2], [0, 7, 11]
    got = act.move_logprob(model, prompt, [cand], ws)[0]
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids=torch.tensor([prompt + cand])).logits[0], -1)
    want = float(lp[4, 9] + lp[5, 2] + torch.logsumexp(lp[6, ws], 0))
    assert abs(got - want) < 1e-5


@pytest.mark.skipif(not (CKPT / "tokenizer.json").exists(), reason="Qwen2.5 tokenizer not present")
def test_whitespace_ids_on_the_qwen_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CKPT)
    ws = set(act.whitespace_start_ids(tok))
    # prereg §2/§4: ∀ = [54700], ∃ = [11995, 225]; " ∀" and the " ∃" prefix start with a space, 225 does not
    assert 54700 in ws and 11995 in ws and 225 not in ws
    assert tok.convert_tokens_to_ids("Ġthe") in ws
    assert tok.convert_tokens_to_ids("the") not in ws
    assert not (set(tok.all_special_ids) & ws)


def _save(model, path):
    """A safetensors checkpoint plus config, without `save_pretrained` (which makes accelerate import DeepSpeed;
    DeepSpeed is installed here but cannot initialise without CUDA_HOME)."""
    from safetensors.torch import save_file
    save_file({k: v.detach().clone().contiguous() for k, v in model.state_dict().items()},
              str(path / "model.safetensors"))
    model.config.save_pretrained(path)


def test_decomposition_on_a_subset_of_layers():
    model = act.tiny_model("qwen2", layers=3)
    ids = torch.randint(0, model.config.vocab_size, (9,), generator=torch.Generator().manual_seed(3))
    errs = act.decomposition_check(model, ids, [2, 8], layers=[0, 2])
    for name, e in errs.items():
        assert e <= TOL, f"{name}: {e:.2e}"


@pytest.mark.parametrize("family", ["qwen2", "qwen3"])
def test_meta_weights_are_read_from_the_checkpoint(family, tmp_path):
    """An offloaded layer's weights sit on `meta`; `param` must return the stored tensors exactly."""
    model = act.tiny_model(family, layers=2)
    _save(model, tmp_path)
    act.tag_modules(model, tmp_path)
    attn = model.model.layers[1].self_attn
    w_o = act.dense_weight(attn.o_proj).clone()
    bv = act.value_bias(attn)
    bv = None if bv is None else bv.clone()
    attn.o_proj.weight = torch.nn.Parameter(torch.empty_like(attn.o_proj.weight, device="meta"))
    if attn.v_proj.bias is not None:
        attn.v_proj.bias = torch.nn.Parameter(torch.empty_like(attn.v_proj.bias, device="meta"))
    assert attn.o_proj.weight.is_meta
    assert torch.equal(act.dense_weight(attn.o_proj), w_o)
    if bv is None:
        assert act.value_bias(attn) is None
    else:
        assert torch.equal(act.value_bias(attn), bv)
    # vacuity witness: without the tag the meta weight cannot be read
    del attn.o_proj._wr_ckpt
    with pytest.raises(AttributeError):
        act.dense_weight(attn.o_proj)


def test_offload_map_places_only_the_listed_layers_on_the_host(tmp_path):
    model = act.tiny_model("qwen3", layers=4)
    _save(model, tmp_path)
    dm = act.offload_map(tmp_path, [1, 2])
    assert dm["model.layers.1"] == "cpu" and dm["model.layers.2"] == "cpu"
    assert dm["model.layers.0"] == 0 and dm["model.layers.3"] == 0
    assert {"model.embed_tokens", "model.norm", "lm_head"} <= set(dm)
    assert all(v == 0 for k, v in dm.items() if not k.startswith("model.layers."))
