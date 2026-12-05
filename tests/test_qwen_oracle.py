"""Acceptance against the installed real Qwen2 layer, not a handwritten oracle."""
import json
import sqlite3

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from weight_relations.decoder import run_decoder_block
from weight_relations.qwen_oracle import capture_layer, make_tiny_qwen, validate_tiny_qwen


@pytest.fixture(scope="module")
def observed(tmp_path_factory):
    directory = tmp_path_factory.mktemp("real-qwen")
    return directory, validate_tiny_qwen(directory)


def test_sql_matches_real_unmodified_qwen2_layer_and_stages(observed):
    directory, report = observed
    assert len(report["comparison"]) == 20
    assert all(result["passed"] for result in report["comparison"].values())
    assert report["database_unchanged"] and report["source_path_unavailable"]
    assert report["reference"]["upstream_dtype"] == "torch.float32"
    assert len(report["reference"]["upstream_source_sha256"]) == 64
    archived = directory / "source-after-import" / "config.json"
    config = json.loads(archived.read_text())
    assert config["rope_parameters"]["rope_type"] == "default"
    assert report["sql"]["config_sha256"]


@pytest.mark.parametrize("mutation", ["flipped_rope_sign", "wrong_gqa_grouping", "epsilon_outside_sqrt"])
def test_real_oracle_rejects_shared_spec_mutations(observed, mutation):
    _, report = observed
    assert report["mutations"][mutation]["rejected"]
    assert not report["mutations"][mutation]["comparison"]["output"]["passed"]


def test_observation_matches_the_uninstrumented_real_model_forward(tmp_path):
    import torch

    model, inputs, positions = make_tiny_qwen(tmp_path / "source")
    reference = capture_layer(model, inputs, positions)
    native_outputs = []
    handle = model.model.layers[0].register_forward_hook(
        lambda module, args, output: native_outputs.append(output.detach().cpu().clone()))
    try:
        with torch.inference_mode():
            model.model(inputs_embeds=inputs.unsqueeze(0),
                        attention_mask=torch.ones((1, len(inputs)), dtype=torch.long),
                        position_ids=torch.tensor([positions]), use_cache=False)
    finally:
        handle.remove()
    assert torch.equal(torch.tensor(reference["stages"]["output"]), native_outputs[0].squeeze(0))


@pytest.mark.parametrize("parameters", [
    {"rope_type": "linear", "rope_theta": 10000.0},
    {"rope_type": "default", "rope_theta": 10000.0, "factor": 2},
    {"rope_type": "default"},
])
def test_saved_rope_parameters_reject_unsupported_or_ambiguous_configs(observed, tmp_path, parameters):
    import hashlib
    directory, report = observed
    database = tmp_path / "changed.sqlite"
    database.write_bytes((directory / "checkpoint.sqlite").read_bytes())
    with sqlite3.connect(database) as con:
        config = json.loads(con.execute("SELECT contents FROM checkpoint_assets WHERE file_name='config.json'").fetchone()[0])
        config["rope_parameters"] = parameters
        raw = json.dumps(config).encode()
        con.execute("UPDATE checkpoint_assets SET contents=?,sha256=? WHERE file_name='config.json'",
                    (raw, hashlib.sha256(raw).hexdigest()))
    with pytest.raises(ValueError):
        run_decoder_block(database, "tiny-real-qwen", report["reference"]["inputs"])
