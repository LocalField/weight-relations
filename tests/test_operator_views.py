"""SQL operator-view acceptance against original independent dense arrays."""
import sqlite3

import numpy as np
import pytest
from safetensors.numpy import save_file

from weight_relations.operator_views import run_operator_views
from weight_relations.roundtrip import import_checkpoint
from weight_relations.spectral import thin_singular_values
from weight_relations.sql_runtime import register_math


PREFIX = "model.layers.0.self_attn."
GAMMA = "model.layers.0.input_layernorm.weight"
QH, KVH, DIM, HIDDEN = 4, 2, 4, 5


def _arrays():
    rng = np.random.default_rng(20261113)
    return {
        PREFIX + "q_proj.weight": rng.normal(scale=.4, size=(QH * DIM, HIDDEN)),
        PREFIX + "k_proj.weight": rng.normal(scale=.4, size=(KVH * DIM, HIDDEN)),
        PREFIX + "v_proj.weight": rng.normal(scale=.4, size=(KVH * DIM, HIDDEN)),
        PREFIX + "o_proj.weight": rng.normal(scale=.4, size=(HIDDEN, QH * DIM)),
        GAMMA: np.array([1.5, -.5, 0, 2, .25]),
    }


def _archive(tmp_path, arrays=None, name="model"):
    arrays = _arrays() if arrays is None else arrays
    source = tmp_path / (name + "-source")
    source.mkdir()
    save_file(arrays, str(source / "model.safetensors"))
    database = tmp_path / (name + ".sqlite")
    imported = import_checkpoint(source, database, name)
    return database, imported, arrays, source


def _run(database, model_id="model", **kwargs):
    parameters = {"query_heads": QH, "kv_heads": KVH, "head_dim": DIM}
    parameters.update(kwargs)
    return run_operator_views(database, model_id, **parameters)


def _reference(arrays, normalization):
    gamma = arrays[GAMMA] if normalization == "folded" else np.ones(HIDDEN)
    q = arrays[PREFIX + "q_proj.weight"] * gamma
    k = arrays[PREFIX + "k_proj.weight"] * gamma
    v = arrays[PREFIX + "v_proj.weight"] * gamma
    o = arrays[PREFIX + "o_proj.weight"]
    qk, ov, cosine, sine = [], [], [], []
    generator = np.array([[0., -1.], [1., 0.]])
    for head in range(QH):
        kv = head // (QH // KVH)
        qs = q[head * DIM:(head + 1) * DIM]
        ks = k[kv * DIM:(kv + 1) * DIM]
        vs = v[kv * DIM:(kv + 1) * DIM]
        os = o[:, head * DIM:(head + 1) * DIM]
        qk.append(qs.T @ ks)
        ov.append(os @ vs)
        cos_head, sin_head = [], []
        for plane in range(DIM // 2):
            pair = [plane, plane + DIM // 2]
            cos_head.append(qs[pair].T @ ks[pair])
            sin_head.append(qs[pair].T @ generator @ ks[pair])
        cosine.append(cos_head)
        sine.append(sin_head)
    return {"qk": np.asarray(qk), "ov": np.asarray(ov),
            "cosine": np.asarray(cosine), "sine": np.asarray(sine)}


@pytest.mark.parametrize("normalization", ["folded", "unfolded"])
def test_sql_view_entries_match_dense_products_and_thin_spectra(tmp_path, normalization):
    database, imported, arrays, _ = _archive(tmp_path)
    result = _run(database, normalization=normalization)
    expected = _reference(arrays, normalization)
    assert result["normalization"] == normalization
    assert result["normalization_tensor"] == (GAMMA if normalization == "folded" else None)
    assert result["manifest_sha256"] == imported["manifest_sha256"]
    assert result["formal_status"] == "not_submitted_to_lean"
    assert result["scopes"]["qk"] == "weight_only_rope_delta0"
    for name, matrix in expected.items():
        np.testing.assert_allclose(result["stages"][name], matrix, rtol=1e-10, atol=1e-12)
        assert len(result["rows"][name]) == matrix.size
    gamma = arrays[GAMMA] if normalization == "folded" else np.ones(HIDDEN)
    q, k = arrays[PREFIX + "q_proj.weight"] * gamma, arrays[PREFIX + "k_proj.weight"] * gamma
    for head in range(QH):
        kv = head // (QH // KVH)
        qs, ks = q[head * DIM:(head + 1) * DIM], k[kv * DIM:(kv + 1) * DIM]
        dense = np.linalg.svd(result["stages"]["qk"][head], compute_uv=False)
        thin = thin_singular_values(qs.T, ks)
        np.testing.assert_allclose(dense[:len(thin)], thin, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(dense[len(thin):], 0, atol=1e-12)
        for plane in range(DIM // 2):
            pair = [plane, plane + DIM // 2]
            dense = np.linalg.svd(result["stages"]["cosine"][head][plane], compute_uv=False)
            thin = thin_singular_values(qs[pair].T, ks[pair])
            np.testing.assert_allclose(dense[:2], thin, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(dense[2:], 0, atol=1e-12)


def _rotation(delta, theta):
    rotation = np.zeros((DIM, DIM))
    for plane in range(DIM // 2):
        angle = delta * theta ** (-2.0 * plane / DIM)
        pair = [plane, plane + DIM // 2]
        rotation[np.ix_(pair, pair)] = [[np.cos(angle), -np.sin(angle)],
                                      [np.sin(angle), np.cos(angle)]]
    return rotation


def test_sector_views_reconstruct_nonzero_relative_position_kernels(tmp_path):
    database, _, arrays, _ = _archive(tmp_path)
    result = _run(database, normalization="unfolded", rope_theta=10000.)
    cosine, sine = np.asarray(result["stages"]["cosine"]), np.asarray(result["stages"]["sine"])
    frequencies = np.asarray(result["frequencies"])
    for delta in (0, -7, 3, 40):
        for head in range(QH):
            kv = head // (QH // KVH)
            q = arrays[PREFIX + "q_proj.weight"][head * DIM:(head + 1) * DIM]
            k = arrays[PREFIX + "k_proj.weight"][kv * DIM:(kv + 1) * DIM]
            reconstructed = np.sum(np.cos(delta * frequencies)[:, None, None] * cosine[head]
                                   + np.sin(delta * frequencies)[:, None, None] * sine[head], axis=0)
            np.testing.assert_allclose(reconstructed, q.T @ _rotation(delta, 10000.) @ k,
                                       rtol=1e-10, atol=1e-12)


def _transformed(arrays, transform):
    out = {name: value.copy() for name, value in arrays.items()}
    inverse = np.linalg.inv(transform)
    for head in range(QH):
        rows = slice(head * DIM, (head + 1) * DIM)
        out[PREFIX + "q_proj.weight"][rows] = transform @ arrays[PREFIX + "q_proj.weight"][rows]
        out[PREFIX + "o_proj.weight"][:, rows] = arrays[PREFIX + "o_proj.weight"][:, rows] @ inverse
    for kv in range(KVH):
        rows = slice(kv * DIM, (kv + 1) * DIM)
        out[PREFIX + "k_proj.weight"][rows] = inverse.T @ arrays[PREFIX + "k_proj.weight"][rows]
        out[PREFIX + "v_proj.weight"][rows] = transform @ arrays[PREFIX + "v_proj.weight"][rows]
    return out


def test_commutant_preserves_sectors_but_generic_product_gauge_changes_them(tmp_path):
    database, _, arrays, _ = _archive(tmp_path)
    original = _run(database, normalization="unfolded")["stages"]
    commutant = np.zeros((DIM, DIM))
    for plane, (a, b) in enumerate(((1.2, .3), (.8, -.2))):
        pair = [plane, plane + DIM // 2]
        commutant[np.ix_(pair, pair)] = [[a, -b], [b, a]]
    generic = np.eye(DIM)
    generic[0, 1] = .7
    for name, transform in (("commutant", commutant), ("generic", generic)):
        changed_db, _, _, _ = _archive(tmp_path, _transformed(arrays, transform), name=name)
        changed = _run(changed_db, name, normalization="unfolded")["stages"]
        for operator in ("qk", "ov"):
            np.testing.assert_allclose(changed[operator], original[operator], rtol=1e-10, atol=1e-12)
        if name == "commutant":
            for operator in ("cosine", "sine"):
                np.testing.assert_allclose(changed[operator], original[operator], rtol=1e-10, atol=1e-12)
        else:
            freq = np.array([1, .01])
            old_kernel = np.sum(np.cos(3 * freq)[:, None, None] * np.asarray(original["cosine"])[0]
                                + np.sin(3 * freq)[:, None, None] * np.asarray(original["sine"])[0], axis=0)
            new_kernel = np.sum(np.cos(3 * freq)[:, None, None] * np.asarray(changed["cosine"])[0]
                                + np.sin(3 * freq)[:, None, None] * np.asarray(changed["sine"])[0], axis=0)
            assert np.max(np.abs(old_kernel - new_kernel)) > 1e-3


def test_views_need_only_sql_archive_and_leave_it_unchanged(tmp_path):
    database, _, _, source = _archive(tmp_path)
    source.rename(tmp_path / "source-renamed")
    before = database.read_bytes()
    result = _run(database)
    assert result["stages"]["qk"]
    assert "CREATE TEMP VIEW op_qk" in result["sql"]
    assert "main.checkpoint_weights" in result["sql"]
    assert database.read_bytes() == before


def test_view_script_replays_against_raw_rows_on_fresh_connection(tmp_path):
    database, _, _, _ = _archive(tmp_path)
    result = _run(database)
    replayed = {}
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as con:
        register_math(con)
        statement = ""
        for line in result["sql"].splitlines(keepends=True):
            statement += line
            if sqlite3.complete_statement(statement):
                cursor = con.execute(statement)
                if cursor.description and cursor.description[0][0] == "stage":
                    rows = cursor.fetchall()
                    replayed[rows[0][0]] = [list(row[1:]) for row in rows]
                statement = ""
        assert not statement.strip()
    assert replayed == result["rows"]


def test_unfolded_views_do_not_consume_a_normalization_tensor(tmp_path):
    arrays = _arrays()
    del arrays[GAMMA]
    database, _, _, _ = _archive(tmp_path, arrays)
    result = _run(database, normalization="unfolded")
    assert GAMMA not in result["tensor_sha256"]
    with pytest.raises(ValueError, match="missing checkpoint tensor"):
        _run(database, normalization="folded")


@pytest.mark.parametrize("kwargs", [
    {"query_heads": 3}, {"kv_heads": 0}, {"head_dim": 3}, {"head_dim": True},
    {"normalization": "unknown"}, {"rope_theta": 1}, {"rope_theta": float("inf")},
    {"rope_theta": 10**1000},
])
def test_invalid_operator_contract_is_rejected(tmp_path, kwargs):
    database, _, _, _ = _archive(tmp_path)
    with pytest.raises(ValueError):
        _run(database, **kwargs)


@pytest.mark.parametrize("replacement", [np.ones((HIDDEN, HIDDEN)), np.ones(HIDDEN),
                                          np.ones((QH * DIM, HIDDEN), dtype=np.int32)])
def test_invalid_projection_shapes_or_dtype_fail(tmp_path, replacement):
    arrays = _arrays()
    arrays[PREFIX + "q_proj.weight"] = replacement
    database, _, _, _ = _archive(tmp_path, arrays)
    with pytest.raises(ValueError):
        _run(database)


def test_stale_numeric_cache_fails_before_views_aggregate(tmp_path):
    database, _, _, _ = _archive(tmp_path)
    with sqlite3.connect(database) as con:
        con.execute("UPDATE checkpoint_weights SET value=NULL WHERE tensor_name=? AND element_index=0",
                    (PREFIX + "q_proj.weight",))
    with pytest.raises(ValueError):
        _run(database)


def test_folding_overflow_is_not_hidden_by_a_zero_factor(tmp_path):
    arrays = _arrays()
    arrays[PREFIX + "q_proj.weight"][:] = 1e308
    arrays[PREFIX + "k_proj.weight"][:] = 0
    arrays[GAMMA][:] = 2
    database, _, _, _ = _archive(tmp_path, arrays)
    with pytest.raises(ValueError, match="nonfinite"):
        _run(database)
