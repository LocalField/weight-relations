"""Qwen3 q/k-norm support: config, plane classification, gauge, ingest, real layer.

The score function here is an independent NumPy implementation of Qwen3 attention
logits (input RMSNorm, projections, per-head RMSNorm with gain, rotate_half RoPE),
written from modeling_qwen3.py rather than from the package. The last test checks
the classification against the installed Transformers Qwen3 layer itself.
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from weight_relations.checkpoints import QwenConfig
from weight_relations.pipeline import ingest
from weight_relations.qk_norm import classify_planes, gauge_pair

HIDDEN, HEADS, KV, HD, THETA, EPS = 6, 2, 1, 4, 1.0e6, 1e-6
# Plane 0 = coordinates (0, 2), plane 1 = (1, 3).
# q gains: plane 0 (1.5, -1.5) pair-symmetric in |.|, plane 1 (0.8, 2.0) not.
# k gains: both planes pair-symmetric.  So plane 0 is "circle", plane 1 is "sign".
Q_GAIN = np.array([1.5, 0.8, -1.5, 2.0])
K_GAIN = np.array([0.7, 1.1, 0.7, 1.1])


def qwen3_config(**extra):
    return {"model_type": "qwen3", "hidden_size": HIDDEN, "num_attention_heads": HEADS,
            "num_key_value_heads": KV, "head_dim": HD, "num_hidden_layers": 1,
            "intermediate_size": 5, "rope_theta": THETA, "rms_norm_eps": EPS,
            "attention_bias": False, **extra}


def write_config(tmp_path, cfg):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    return path


# --- config -------------------------------------------------------------------

def test_qwen3_config_with_decoupled_head_dim(tmp_path):
    loaded = QwenConfig.load(write_config(tmp_path, qwen3_config()))
    assert loaded.architecture == "qwen3" and loaded.qk_norm
    assert loaded.head_dim == HD and HEADS * HD != HIDDEN
    assert loaded.rope_theta == THETA and loaded.rms_norm_eps == EPS


@pytest.mark.parametrize("extra, message", [
    ({"head_dim": None}, "must state head_dim"),
    ({"attention_bias": True}, "attention_bias"),
    ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "RoPE"),
    ({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6, "factor": 4.0}}, "RoPE"),
    ({"rope_parameters": {"rope_type": "default", "rope_theta": 5e5}}, "conflicting"),
    ({"rms_norm_eps": -1.0}, "rms_norm_eps"),
])
def test_qwen3_config_rejections(tmp_path, extra, message):
    with pytest.raises(ValueError, match=message):
        QwenConfig.load(write_config(tmp_path, qwen3_config(**extra)))


def test_transformers5_rope_parameters_are_read(tmp_path):
    # Transformers 5 writes rope_theta: null and the value inside rope_parameters.
    cfg = qwen3_config(rope_theta=None, rope_parameters={"rope_type": "default", "rope_theta": 5e5})
    assert QwenConfig.load(write_config(tmp_path, cfg)).rope_theta == 5e5


def test_transformers5_qwen2_config_with_null_head_dim(tmp_path):
    cfg = {"model_type": "qwen2", "hidden_size": 8, "num_attention_heads": 4,
           "num_key_value_heads": 2, "num_hidden_layers": 1, "intermediate_size": 6,
           "head_dim": None, "rope_theta": None,
           "rope_parameters": {"rope_type": "default", "rope_theta": 1e6}}
    loaded = QwenConfig.load(write_config(tmp_path, cfg))
    assert (loaded.architecture, loaded.head_dim, loaded.rope_theta) == ("qwen2", 2, 1e6)


# --- plane classification ---------------------------------------------------------

def test_classify_planes():
    planes = classify_planes(Q_GAIN, K_GAIN, THETA, EPS)
    assert [p.gauge for p in planes] == ["circle", "sign"]
    assert planes[0].q_pair_symmetric and planes[0].k_pair_symmetric
    assert not planes[1].q_pair_symmetric and planes[1].k_pair_symmetric
    assert planes[1].q_relative_gap == pytest.approx(0.6)
    assert planes[0].frequency == 1.0 and planes[1].frequency == pytest.approx(THETA ** -0.5)
    zero = classify_planes([1.0, 0.0, 1.0, 2.0], K_GAIN, THETA, EPS)
    assert [p.gauge for p in zero] == ["circle", "outside_theorem"]
    assert {p.gauge for p in classify_planes(Q_GAIN, K_GAIN, THETA, 0.0)} == {"outside_theorem"}


def test_classify_planes_compares_exact_values():
    tiny = np.nextafter(np.float32(2.0), np.float32(3.0))
    planes = classify_planes(np.array([1, 2, 1, tiny], dtype=np.float32), K_GAIN, THETA, EPS)
    assert [p.gauge for p in planes] == ["circle", "sign"]


# --- independent Qwen3 scores -----------------------------------------------------

def rms(x, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def qwen3_scores(x, wq, wk, q_gain, k_gain, input_gain):
    """Pre-softmax logits [head, query, key], before the 1/sqrt(d) factor."""
    tokens = len(x)
    h = rms(x, EPS) * input_gain
    q = (h @ wq.T).reshape(tokens, HEADS, HD)
    k = (h @ wk.T).reshape(tokens, KV, HD)
    q, k = rms(q, EPS) * q_gain, rms(k, EPS) * k_gain
    freqs = THETA ** (-2.0 * np.arange(HD // 2) / HD)
    angles = np.arange(tokens)[:, None] * np.concatenate([freqs, freqs])[None, :]
    cos, sin = np.cos(angles)[:, None, :], np.sin(angles)[:, None, :]
    q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
    group = HEADS // KV
    return np.stack([q[:, head] @ k[:, head // group].T for head in range(HEADS)])


def apply_gauge(wq, wk, a, b):
    wq = wq.copy()
    for head in range(HEADS):
        wq[head * HD:(head + 1) * HD] = a @ wq[head * HD:(head + 1) * HD]
    return wq, np.vstack([b @ wk[g * HD:(g + 1) * HD] for g in range(KV)])


@pytest.fixture
def weights():
    rng = np.random.default_rng(20261119)
    return (rng.normal(size=(9, HIDDEN)), rng.normal(size=(HEADS * HD, HIDDEN)),
            rng.normal(size=(KV * HD, HIDDEN)), rng.uniform(0.5, 1.5, HIDDEN))


@pytest.mark.parametrize("angles, preserved", [
    ([0.7, 0.0], True),          # rotation on the circle plane
    ([np.pi, np.pi], True),      # half-turn on both planes
    ([0.0, 0.7], False),         # rotation on the sign plane
    ([0.0, np.pi / 2], False),
])
def test_classified_pairs_preserve_real_qwen3_scores(weights, angles, preserved):
    x, wq, wk, gamma = weights
    a, b = gauge_pair(Q_GAIN, K_GAIN, angles)
    before = qwen3_scores(x, wq, wk, Q_GAIN, K_GAIN, gamma)
    after = qwen3_scores(x, *apply_gauge(wq, wk, a, b), Q_GAIN, K_GAIN, gamma)
    assert np.allclose(after, before, rtol=0, atol=1e-12) == preserved
    if not preserved:
        assert np.max(np.abs(after - before)) > 1e-3


def test_qwen2_style_gauge_is_not_a_qwen3_symmetry(weights):
    # A scaled rotation in the plain RoPE commutant (a Qwen2 symmetry) changes Qwen3 scores.
    x, wq, wk, gamma = weights
    a = np.eye(HD)
    a[0, 0] = a[2, 2] = 2.0
    b = np.linalg.inv(a).T
    before = qwen3_scores(x, wq, wk, Q_GAIN, K_GAIN, gamma)
    after = qwen3_scores(x, *apply_gauge(wq, wk, a, b), Q_GAIN, K_GAIN, gamma)
    assert np.max(np.abs(after - before)) > 1e-3


# --- ingest -------------------------------------------------------------------------

def qwen3_checkpoint(path: Path, wq, wk, gamma, seed=7):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(qwen3_config()))
    rng = np.random.default_rng(seed)
    prefix = "model.layers.0."
    tensors = {
        prefix + "input_layernorm.weight": gamma,
        prefix + "post_attention_layernorm.weight": rng.uniform(0.5, 1.5, HIDDEN),
        prefix + "self_attn.q_proj.weight": wq,
        prefix + "self_attn.k_proj.weight": wk,
        prefix + "self_attn.v_proj.weight": rng.normal(size=(KV * HD, HIDDEN)),
        prefix + "self_attn.o_proj.weight": rng.normal(size=(HIDDEN, HEADS * HD)),
        prefix + "self_attn.q_norm.weight": Q_GAIN,
        prefix + "self_attn.k_norm.weight": K_GAIN,
        prefix + "mlp.gate_proj.weight": rng.normal(size=(5, HIDDEN)),
        prefix + "mlp.up_proj.weight": rng.normal(size=(5, HIDDEN)),
        prefix + "mlp.down_proj.weight": rng.normal(size=(HIDDEN, 5)),
    }
    save_file({k: np.asarray(v, dtype=np.float32) for k, v in tensors.items()},
              str(path / "model.safetensors"))
    return path


def test_ingest_qwen3_planes_and_gained_circuits(tmp_path, weights):
    _, wq, wk, gamma = weights
    db = tmp_path / "q3.sqlite"
    counts = ingest(qwen3_checkpoint(tmp_path / "cp", wq, wk, gamma), db, "toy-qwen3")
    assert counts == {"layers": 1, "circuits": 4, "neurons": 5, "tensors": 11,
                      "rope_sectors": 8, "qk_norm_planes": 2}
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT architecture FROM models").fetchone() == ("qwen3",)
        planes = con.execute("SELECT plane_index, gauge, q_pair_symmetric, k_pair_symmetric, "
                             "q_gain_first, q_gain_second, formal_reference FROM qk_norm_planes "
                             "ORDER BY plane_index").fetchall()
        assert planes == [(0, "circle", 1, 1, 1.5, -1.5, "WeightRelations.qknorm_gauge_int_iff"),
                          (1, "sign", 0, 1, pytest.approx(0.8), 2.0, "WeightRelations.qknorm_gauge_int_iff")]
        scopes = dict(con.execute("SELECT kind, scope FROM circuits GROUP BY kind").fetchall())
        assert scopes == {"qk": "weight_only_qknorm_delta0", "ov": "weight_only_ov"}
        rule, left = con.execute("SELECT gauge_rule, left_slice FROM operator_pairs WHERE kind='qk' "
                                 "LIMIT 1").fetchone()
        assert "qknorm_gauge_int_iff" in rule and "diag(q_norm)" in left


def _qk_measurements(db):
    with sqlite3.connect(db) as con:
        circuits = con.execute("SELECT query_head, singular_values_json FROM circuits "
                               "WHERE kind='qk' ORDER BY query_head").fetchall()
        sectors = con.execute("SELECT query_head, plane_index, component, singular_values_json "
                              "FROM rope_sectors ORDER BY 1, 2, 3").fetchall()
    return ([np.array(json.loads(s)) for _, s in circuits],
            [np.array(json.loads(s)) for *_, s in sectors])


def test_gained_measurements_are_gauge_invariant(tmp_path, weights):
    _, wq, wk, gamma = weights
    base, gauged = tmp_path / "base.sqlite", tmp_path / "gauged.sqlite"
    ingest(qwen3_checkpoint(tmp_path / "a", wq, wk, gamma), base, "base")
    a, b = gauge_pair(Q_GAIN, K_GAIN, [0.9, np.pi])
    ingest(qwen3_checkpoint(tmp_path / "b", *apply_gauge(wq, wk, a, b), gamma), gauged, "gauged")
    for x, y in zip(*map(_qk_measurements, (base, gauged))):
        for u, v in zip(x, y):
            assert np.allclose(u, v, rtol=1e-5, atol=1e-6)
    # Without the q/k gains, the same gauge changes the plain product: why the gains are folded.
    wq2, wk2 = apply_gauge(wq, wk, a, b)
    plain = np.linalg.svd(wq[:HD].T @ wk[:HD], compute_uv=False)
    plain2 = np.linalg.svd(wq2[:HD].T @ wk2[:HD], compute_uv=False)
    assert np.max(np.abs(plain - plain2)) > 1e-3


# --- the installed Transformers Qwen3 layer ---------------------------------------------

def test_classification_matches_real_transformers_qwen3(weights):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    _, wq, wk, gamma = weights
    config = transformers.Qwen3Config(
        hidden_size=HIDDEN, num_attention_heads=HEADS, num_key_value_heads=KV, head_dim=HD,
        num_hidden_layers=1, intermediate_size=5, vocab_size=16, rms_norm_eps=EPS,
        rope_parameters={"rope_type": "default", "rope_theta": THETA}, attention_bias=False)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = transformers.Qwen3Model(config).to(torch.float64).eval()
    attn = model.layers[0].self_attn
    with torch.no_grad():
        attn.q_norm.weight.copy_(torch.tensor(Q_GAIN))
        attn.k_norm.weight.copy_(torch.tensor(K_GAIN))
        model.layers[0].input_layernorm.weight.copy_(torch.tensor(gamma))
    embeds = torch.randn(1, 9, HIDDEN, dtype=torch.float64)

    def run(q_weight, k_weight):
        with torch.no_grad():
            attn.q_proj.weight.copy_(torch.tensor(q_weight))
            attn.k_proj.weight.copy_(torch.tensor(k_weight))
            out = model(inputs_embeds=embeds, output_attentions=True)
        return out.last_hidden_state.numpy(), out.attentions[0].numpy()

    # Qwen3RMSNorm computes in float32 even inside a float64 model (modeling_qwen3.py), so a
    # symmetry is exact only up to float32 rounding: 6e-8 measured on these weights. A rotation on
    # the sign plane moves the attention probabilities by about 0.2.
    base_out, base_attn = run(wq, wk)
    for angles, preserved in (([0.7, 0.0], True), ([np.pi, np.pi], True), ([0.0, 0.7], False)):
        a, b = gauge_pair(Q_GAIN, K_GAIN, angles)
        out, attention = run(*apply_gauge(wq, wk, a, b))
        attention_change = np.max(np.abs(attention - base_attn))
        if preserved:
            assert attention_change < 1e-6 and np.max(np.abs(out - base_out)) < 1e-6, angles
        else:
            assert attention_change > 1e-2, angles


# --- evidence export ------------------------------------------------------------------

def test_qwen3_evidence_carries_qknorm_contract_and_planes(tmp_path, weights):
    from weight_relations.bridge import export_evidence
    _, wq, wk, gamma = weights
    db, out = tmp_path / "q3.sqlite", tmp_path / "evidence.jsonl"
    ingest(qwen3_checkpoint(tmp_path / "cp", wq, wk, gamma), db, "toy-qwen3")
    assert export_evidence(db, out, "toy-qwen3") == 4
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r["subject"]["architecture"] for r in records} == {"qwen3"}
    qk = [r for r in records if r["subject"]["circuit"] == "qk"]
    ov = [r for r in records if r["subject"]["circuit"] == "ov"]
    assert {r["gauge_contract"] for r in qk} == {"rope_qknorm_gauge_v1"}
    assert {r["gauge_contract"] for r in ov} == {"paired_head_factorization_product_v2"}
    for record in qk:
        assert [p["gauge"] for p in record["qk_norm_planes"]] == ["circle", "sign"]
        assert record["qk_norm_planes"][0]["formal_reference"] == "WeightRelations.qknorm_gauge_int_iff"
        assert len(record["rope_sectors"]) == HD // 2
    assert all("qk_norm_planes" not in r for r in ov)
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((Path(__file__).resolve().parents[1] / "schema" / "evidence.schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema)
    validator.check_schema(schema)
    for record in records:
        validator.validate(record)
    # The schema refuses the plain-RoPE contract on a Qwen3 QK record, and planes on OV.
    for bad in (dict(qk[0], gauge_contract="rope_qk_commutant_v2"),
                dict(ov[0], qk_norm_planes=qk[0]["qk_norm_planes"])):
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(bad)
