"""Numerical check of the derived (not Lean-proved) residual statement in docs/qwen3.8.md.

Qwen3.8-27B (`model_type` qwen3_5) is a plain pre-norm stack: every sublayer (Gated DeltaNet, gated full attention,
MLP) reads the residual stream through `Qwen3_5RMSNorm` (gain `1 + w`) and linear maps, and adds a linear write back.
That is the shape of `Sublayer` in formal/WeightRelations/Residual.lean, so the O(d) residual gauge (`stack_gauge`,
`logits_gauge`) should carry once each norm gain is folded into the maps that read it.

Checked on a tiny random model built from the Transformers implementation itself (float64 weights; the norms compute
in float32):
  - fold the gains, then apply an orthogonal Q to the embedding, every reader (W -> W Q^T) and every writer
    (W -> Q W): the logits do not change;
  - vacuity witnesses: the same rotation without folding the gains changes the logits, and so does a non-orthogonal
    invertible map (cf. `orthogonal_of_sublayer_equivariant`, `scale_not_sublayer_symmetry`).
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5ForCausalLM"):
    pytest.skip("this Transformers version has no qwen3_5", allow_module_level=True)

D, V = 48, 97


def tiny_model():
    torch.manual_seed(0)
    cfg = transformers.Qwen3_5TextConfig(
        vocab_size=V, hidden_size=D, intermediate_size=64, num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"], num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, max_position_embeddings=64, tie_word_embeddings=False)
    m = transformers.Qwen3_5ForCausalLM(cfg).double().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("layernorm.weight") or name == "model.norm.weight":
                p.copy_(0.3 * torch.randn_like(p))        # nonzero residual-norm gains, so folding matters
    return m


def residual_maps(m):
    """(norm, readers, writers) for every read of the residual stream, plus the final norm and lm_head."""
    out = []
    for layer in m.model.layers:
        if hasattr(layer, "linear_attn"):
            a = layer.linear_attn
            out.append((layer.input_layernorm, [a.in_proj_qkv, a.in_proj_z, a.in_proj_b, a.in_proj_a], [a.out_proj]))
        else:
            a = layer.self_attn
            out.append((layer.input_layernorm, [a.q_proj, a.k_proj, a.v_proj], [a.o_proj]))
        out.append((layer.post_attention_layernorm, [layer.mlp.gate_proj, layer.mlp.up_proj], [layer.mlp.down_proj]))
    out.append((m.model.norm, [m.lm_head], []))
    for _, readers, writers in out:
        assert all(r.bias is None for r in readers) and all(w.bias is None for w in writers)
    return out


@torch.no_grad()
def fold_gains(m):
    for norm, readers, _ in residual_maps(m):
        g = 1.0 + norm.weight.double()
        for r in readers:
            r.weight.mul_(g)                                  # W[:, i] *= g_i
        norm.weight.zero_()                                   # gain 1 + 0


@torch.no_grad()
def apply_residual_map(m, A):
    A_inv = torch.linalg.inv(A)
    m.model.embed_tokens.weight.copy_(m.model.embed_tokens.weight @ A.T)     # each row h -> A h
    for _, readers, writers in residual_maps(m):
        for r in readers:
            r.weight.copy_(r.weight @ A_inv)
        for w in writers:
            w.weight.copy_(A @ w.weight)


def logits(m, ids):
    with torch.no_grad():
        return m(ids).logits


def orthogonal(seed):
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(D, D, generator=g, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))


IDS = torch.randint(0, V, (1, 11), generator=torch.Generator().manual_seed(1))


def test_folding_the_gains_changes_nothing():
    m = tiny_model()
    before = logits(m, IDS)
    fold_gains(m)
    assert (logits(m, IDS) - before).abs().max() < 1e-5


def test_orthogonal_residual_map_preserves_logits():
    m = tiny_model()
    before = logits(m, IDS)
    fold_gains(m)
    apply_residual_map(m, orthogonal(2))
    assert (logits(m, IDS) - before).abs().max() < 1e-5


def test_witness_rotation_without_folding_changes_logits():
    m = tiny_model()
    before = logits(m, IDS)
    apply_residual_map(m, orthogonal(2))
    assert (logits(m, IDS) - before).abs().max() > 1e-2


@pytest.mark.parametrize("which", ["scale", "general"])
def test_witness_non_orthogonal_map_changes_logits(which):
    m = tiny_model()
    before = logits(m, IDS)
    fold_gains(m)
    if which == "scale":
        A = 2.0 * torch.eye(D, dtype=torch.float64)
    else:
        g = torch.Generator().manual_seed(3)
        A = torch.eye(D, dtype=torch.float64) + 0.3 * torch.randn(D, D, generator=g, dtype=torch.float64)
    apply_residual_map(m, A)
    assert (logits(m, IDS) - before).abs().max() > 1e-2
