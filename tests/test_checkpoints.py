import json

import pytest

from weight_relations.checkpoints import QwenConfig


def test_qwen3_moe_is_rejected_explicitly(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": "qwen3_moe"}))
    with pytest.raises(ValueError, match="Qwen3-MoE is not supported"):
        QwenConfig.load(config)


def test_qwen2_config_remains_supported(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "model_type": "qwen2", "hidden_size": 8,
        "num_attention_heads": 4, "num_key_value_heads": 2,
        "num_hidden_layers": 1, "intermediate_size": 6,
    }))
    loaded = QwenConfig.load(config)
    assert loaded.head_dim == 2
    assert loaded.num_key_value_heads == 2
    assert loaded.rope_theta == 10000.


@pytest.mark.parametrize("extra", [
    {"rope_scaling": {"rope_type": "dynamic", "factor": 2.}},
    {"rope_scaling": {"rope_type": "yarn", "factor": 4.}},
    {"rope_theta": 1.}, {"rope_theta": 0.}, {"rope_theta": float("inf")},
    {"hidden_size": 12},
])
def test_reject_unimplemented_rope_definitions(tmp_path, extra):
    cfg = {"model_type": "qwen2", "hidden_size": 8,
           "num_attention_heads": 4, "num_key_value_heads": 2,
           "num_hidden_layers": 1, "intermediate_size": 6, **extra}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="RoPE"):
        QwenConfig.load(config)
