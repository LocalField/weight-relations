"""Independent acceptance using the installed Hugging Face Qwen2 forward.

This optional validation module observes the real layer; it does not provide
an alternative Qwen2 implementation. Torch/Transformers are imported only when
these helpers are called. SQL retains its float64 contract, while the observed
upstream layer retains its native float32 RMSNorm/RoPE/softmax arithmetic.
"""
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
from unittest.mock import patch


RTOL, ATOL = 2e-5, 2e-6
SEED = 20261113


def capture_layer(model, inputs, position_ids=None, *, layer=0):
    """Observe a real eager Qwen2 layer on supplied residual vectors.

    Module hooks and wrappers call the original implementations and never
    replace their results. Temporary process-local tracing is not thread-safe.
    Scores are the observed native matmul scaled by the actual call argument;
    RMS denominators are sqrt of the observed native rsqrt arguments.
    """
    import torch
    import transformers
    from transformers.models.qwen2 import modeling_qwen2 as qwen
    from transformers.masking_utils import create_causal_mask

    core = model.model if hasattr(model, "model") else model
    block = core.layers[layer]
    if core.config._attn_implementation != "eager":
        raise ValueError("oracle capture requires the actual eager attention implementation")
    parameter = next(block.parameters())
    values = torch.as_tensor(inputs, dtype=parameter.dtype, device=parameter.device)
    if values.ndim != 2 or not len(values):
        raise ValueError("oracle inputs must be a nonempty [tokens, hidden] sequence")
    positions = list(range(len(values))) if position_ids is None else list(position_ids)
    position_tensor = torch.tensor([positions], dtype=torch.long, device=values.device)
    hidden = values.unsqueeze(0)
    captured, handles = {}, []
    active_norm = [None]

    def record(name, value):
        captured[name] = value.detach().cpu().squeeze(0).clone()

    def hook(name):
        return lambda module, args, output: record(name, output)

    def before(name):
        return lambda module, args: record(name, args[0])

    def norm_before(name):
        def call(module, args):
            active_norm[0] = name
            if name == "post_attention":
                record("post_attention", args[0])
        return call

    for name, module in (("input_norm", block.input_layernorm),
                         ("post_attention_norm", block.post_attention_layernorm),
                         ("q", block.self_attn.q_proj), ("k", block.self_attn.k_proj),
                         ("v", block.self_attn.v_proj), ("gate", block.mlp.gate_proj),
                         ("up", block.mlp.up_proj), ("down", block.mlp.down_proj)):
        handles.append(module.register_forward_hook(hook(name)))
    handles.append(block.input_layernorm.register_forward_pre_hook(norm_before("input")))
    handles.append(block.post_attention_layernorm.register_forward_pre_hook(norm_before("post_attention")))
    handles.append(block.self_attn.o_proj.register_forward_pre_hook(before("concat")))
    handles.append(block.mlp.down_proj.register_forward_pre_hook(before("swiglu")))
    handles.append(block.self_attn.register_forward_hook(
        lambda module, args, output: record("attention_output", output[0])))
    handles.append(block.register_forward_hook(hook("output")))

    original_rotary, original_eager = qwen.apply_rotary_pos_emb, qwen.eager_attention_forward
    original_rsqrt = torch.rsqrt

    def rotary(*args, **kwargs):
        result = original_rotary(*args, **kwargs)
        for name, value in zip(("q_rot", "k_rot"), result):
            record(name, value.transpose(1, 2).reshape(value.shape[0], value.shape[2], -1))
        return result

    def rsqrt(argument, *args, **kwargs):
        result = original_rsqrt(argument, *args, **kwargs)
        if active_norm[0] is not None:
            record(active_norm[0] + "_rms_denominator", torch.sqrt(argument))
            active_norm[0] = None
        return result

    def eager(module, query, key, value, attention_mask, scaling, *args, **kwargs):
        matmuls = []
        original_matmul = torch.matmul

        def matmul(*operands, **options):
            result = original_matmul(*operands, **options)
            matmuls.append(result.detach().clone())
            return result

        with patch.object(torch, "matmul", matmul):
            result = original_eager(module, query, key, value, attention_mask,
                                    scaling, *args, **kwargs)
        if len(matmuls) != 2:
            raise RuntimeError("upstream eager attention changed; update the observational adapter")
        record("scores", matmuls[0] * scaling)
        record("head_outputs", result[0])
        record("probabilities", result[1])
        return result

    model.eval()
    try:
        with torch.inference_mode(), patch.object(qwen, "apply_rotary_pos_emb", rotary), \
                patch.object(qwen, "eager_attention_forward", eager), patch.object(torch, "rsqrt", rsqrt):
            embeddings = core.rotary_emb(hidden, position_tensor)
            # Explicitly declare one all-valid sequence. In this upstream
            # version, omitting the mask infers packed boundaries from gaps
            # in position IDs, which is a different input contract.
            validity_mask = torch.ones((1, len(values)), dtype=torch.long, device=values.device)
            mask = create_causal_mask(config=core.config, inputs_embeds=hidden,
                                     attention_mask=validity_mask, past_key_values=None,
                                     position_ids=position_tensor)
            block(hidden, attention_mask=mask, position_ids=position_tensor,
                  position_embeddings=embeddings, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    source = Path(inspect.getfile(qwen))
    return {"inputs": values.cpu().tolist(), "position_ids": positions,
            "attention_mask": validity_mask.cpu().tolist(),
            "mask_contract": "one explicit all-valid sequence; no implicit packed-boundary inference",
            "stages": {name: value.tolist() for name, value in captured.items()},
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "upstream_source": str(source), "upstream_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "upstream_dtype": str(parameter.dtype), "device": str(parameter.device),
            "observation": {"forward": "unchanged native Qwen2 decoder/eager attention",
                            "scores": "observed native matmul times actual scaling argument",
                            "rms_denominators": "sqrt of observed native torch.rsqrt input"}}


def make_tiny_qwen(directory, *, seed=SEED):
    """Save a tiny genuine Qwen2 checkpoint with nontrivial bias/norm values."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from safetensors.torch import save_model

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=12,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                         rms_norm_eps=1e-4, max_position_embeddings=64, attention_dropout=0.0,
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
    config._attn_implementation = "eager"
    model = Qwen2ForCausalLM(config).float().eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.normal_(0, .25 if parameter.ndim == 2 else .1)
            if "layernorm.weight" in name:
                parameter.copy_(torch.linspace(-.8, 1.2, len(parameter)))
    # Save the genuine config and state dict without Accelerate's optional
    # distributed-unwrapping import. This CPU workspace has DeepSpeed installed
    # but lacks its CUDA build prerequisites; that is unrelated to Qwen2 math.
    directory = Path(directory)
    directory.mkdir(parents=True)
    model.config.save_pretrained(directory)
    save_model(model, str(directory / "model.safetensors"), metadata={"format": "pt"})
    inputs = torch.randn(5, 16) * .2
    inputs[0] *= 1e-4
    return model, inputs, [0, 1, 3, 8, 13]


def comparison(actual, reference, *, rtol=RTOL, atol=ATOL):
    """Check SQL stage values against captured real-layer observations."""
    import numpy as np

    results = {}
    for name, expected in reference["stages"].items():
        observed, expected = np.asarray(actual["stages"][name]), np.asarray(expected)
        if observed.shape != expected.shape:
            raise AssertionError(f"oracle stage shape differs: {name}")
        absolute = np.abs(observed - expected)
        away = np.abs(expected) > atol
        results[name] = {
            "passed": bool(np.allclose(observed, expected, rtol=rtol, atol=atol)),
            "max_absolute_error": float(absolute.max()),
            "max_relative_error_away_from_zero": float((absolute[away] / np.abs(expected[away])).max()) if away.any() else 0.0,
        }
    return results


@contextmanager
def _sql_mutation(kind):
    """Validation-only interventions in the SQL path; never alter HF forward."""
    from .sql_runtime import Session

    original = Session.execute
    touched = [0]

    def execute(session, sql, parameters=()):
        if kind == "flipped_rope_sign" and "THEN -b.value ELSE b.value END" in sql:
            sql = sql.replace("THEN -b.value ELSE b.value END", "THEN b.value ELSE -b.value END")
            touched[0] += 1
        elif kind == "wrong_gqa_grouping" and sql.startswith("INSERT INTO attn_head_map"):
            parameters = (parameters[0], parameters[0] % 2)
            touched[0] += 1
        elif kind == "epsilon_outside_sqrt" and "wr_sqrt(SUM(value*value) / ? + ?)" in sql:
            sql = sql.replace("wr_sqrt(SUM(value*value) / ? + ?)", "wr_sqrt(SUM(value*value) / ?) + ?")
            touched[0] += 1
        return original(session, sql, parameters)

    with patch.object(Session, "execute", execute):
        yield
    if not touched[0]:
        raise AssertionError(f"mutation did not touch SQL: {kind}")


def validate_tiny_qwen(run_directory):
    """Save/import a real tiny model and record baseline plus mutation checks."""
    from .decoder import run_decoder_block
    from .roundtrip import import_checkpoint

    run = Path(run_directory)
    run.mkdir(parents=True, exist_ok=True)
    source = run / "source"
    model, inputs, positions = make_tiny_qwen(source)
    reference = capture_layer(model, inputs, positions)
    archive = run / "checkpoint.sqlite"
    imported = import_checkpoint(source, archive, "tiny-real-qwen")
    source.rename(run / "source-after-import")
    before = hashlib.sha256(archive.read_bytes()).hexdigest()
    result = run_decoder_block(archive, "tiny-real-qwen", reference["inputs"], position_ids=positions)
    checks = comparison(result, reference)
    if not all(check["passed"] for check in checks.values()):
        raise AssertionError(f"real Qwen2 oracle mismatch: {checks}")
    mutations = {}
    for mutation in ("flipped_rope_sign", "wrong_gqa_grouping", "epsilon_outside_sqrt"):
        with _sql_mutation(mutation):
            changed = run_decoder_block(archive, "tiny-real-qwen", reference["inputs"], position_ids=positions)
        comparisons = comparison(changed, reference)
        failed = [name for name, check in comparisons.items() if not check["passed"]]
        if not failed or comparisons["output"]["passed"]:
            raise AssertionError(f"real oracle did not reject mutation: {mutation}")
        mutations[mutation] = {"rejected": True, "failed_stages": failed, "comparison": comparisons}
    after = hashlib.sha256(archive.read_bytes()).hexdigest()
    if before != after:
        raise AssertionError("oracle execution changed the checkpoint archive")
    report = {"fixture_seed": SEED, "tolerance": {"rtol": RTOL, "atol": ATOL},
              "reference": reference, "sql": result, "comparison": checks, "mutations": mutations,
              "checkpoint": imported, "database_sha256": before, "database_unchanged": True,
              "source_path_unavailable": not source.exists(),
              "checkpoint_save_method": "native config.save_pretrained plus safetensors.torch.save_model on genuine model state",
              "precision_contract": "SQL float64 versus unmodified CPU float32 Qwen2; numerical agreement, not bit equality"}
    (run / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (run / "execution.sql").write_text(result["sql"])
    return report
