"""Safetensors index for local Hugging Face Qwen2 and Qwen3 checkpoints.

No model execution, no Hugging Face downloads, and no pickle loading.
Qwen3 differs in attention by a per-head q/k RMSNorm with learned gains
(``q_norm``/``k_norm``) before RoPE; see ``formal/WeightRelations/QKNorm.lean``.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from safetensors import safe_open


@dataclass(frozen=True)
class QwenConfig:
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    intermediate_size: int
    head_dim: int
    config_sha256: str
    rope_theta: float = 10000.0
    architecture: str = "qwen2"
    rms_norm_eps: float = 1e-6

    @property
    def qk_norm(self) -> bool:
        """Qwen3 normalizes each head's query and key before RoPE."""
        return self.architecture == "qwen3"

    @classmethod
    def load(cls, path: Path):
        raw = path.read_bytes()
        cfg = json.loads(raw)
        architecture = cfg.get("model_type")
        if architecture == "qwen3_moe":
            raise ValueError("Qwen3-MoE is not supported: its attention matches qwen3, "
                             "but its expert MLPs need their own definitions")
        if architecture not in ("qwen2", "qwen3"):
            raise ValueError("supports model_type='qwen2' or 'qwen3' only")
        d = int(cfg["hidden_size"])
        h = int(cfg["num_attention_heads"])
        kv = int(cfg["num_key_value_heads"])
        if architecture == "qwen3":
            # Qwen3 decouples head_dim from hidden_size; Transformers defaults it to 128, so
            # require it explicitly rather than guess.
            if cfg.get("head_dim") is None:
                raise ValueError("qwen3 config must state head_dim")
            if cfg.get("attention_bias"):
                raise ValueError("qwen3 with attention_bias is not supported: biases enter before the q/k norm")
        hd = int(cfg["head_dim"]) if cfg.get("head_dim") is not None else d // h
        if not all(x > 0 for x in (d, h, kv, hd)) or h % kv or (architecture == "qwen2" and h * hd != d):
            raise ValueError("unsupported/inconsistent Qwen attention dimensions")
        theta = cfg.get("rope_theta")
        # Transformers 5 writes plain RoPE as rope_parameters (rope_theta at the top level is null).
        parameters = cfg.get("rope_parameters")
        if parameters is not None:
            if (not isinstance(parameters, dict) or parameters.get("rope_type", "default") != "default"
                    or set(parameters) - {"rope_type", "rope_theta"} or "rope_theta" not in parameters):
                raise ValueError("only plain RoPE is supported; rope_parameters needs its own frequency definition")
            if theta is not None and theta != parameters["rope_theta"]:
                raise ValueError("conflicting rope_theta and rope_parameters RoPE theta")
            theta = parameters["rope_theta"]
        theta = float(10000.0 if theta is None else theta)
        scaling = cfg.get("rope_scaling")
        if scaling not in (None, {}) and scaling != {"rope_type": "default"} and scaling != {"type": "default"}:
            raise ValueError("only plain RoPE is supported; rope_scaling needs its own frequency definition")
        if hd % 2 or not np.isfinite(theta) or theta <= 1:
            raise ValueError("plain RoPE requires even head_dim and finite rope_theta > 1")
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        if not np.isfinite(eps) or eps < 0:
            raise ValueError("rms_norm_eps must be finite and nonnegative")
        return cls(d, h, kv, int(cfg["num_hidden_layers"]),
                   int(cfg["intermediate_size"]), hd,
                   hashlib.sha256(raw).hexdigest(), theta, architecture, eps)


class SafetensorsCheckpoint:
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.config = QwenConfig.load(self.path / "config.json")
        index_file = self.path / "model.safetensors.index.json"
        if index_file.exists():
            weight_map = json.loads(index_file.read_text())["weight_map"]
            self.files = {k: self._inside_checkpoint(v) for k, v in weight_map.items()}
        else:
            shards = sorted(self.path.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"no .safetensors weights in {self.path}")
            self.files = {}
            for shard in shards:
                with safe_open(str(shard), framework="np") as f:
                    for name in f.keys():
                        if name in self.files:
                            raise ValueError(f"duplicate tensor: {name}")
                        self.files[name] = shard

    def _inside_checkpoint(self, name: str):
        p = (self.path / name).resolve()
        if not p.is_relative_to(self.path) or p.suffix != ".safetensors":
            raise ValueError("unsafe safetensors shard path")
        if not p.is_file():
            raise FileNotFoundError(p)
        return p

    def describe(self):
        """Read only headers, including BF16 dtype and shape."""
        for filename in sorted(set(self.files.values())):
            with safe_open(str(filename), framework="np") as f:
                for name in sorted(k for k, file in self.files.items() if file == filename):
                    sl = f.get_slice(name)
                    yield (name, filename.name, sl.get_dtype(), sl.get_shape())

    def checkpoint_sha256(self) -> str:
        """Content-derived checkpoint fingerprint, streaming shards in O(1) RAM."""
        digest = hashlib.sha256()
        digest.update(self.config.config_sha256.encode("ascii"))
        for file in sorted(set(self.files.values()), key=lambda p: p.name):
            shard_hash = hashlib.sha256()
            with file.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    shard_hash.update(block)
            digest.update(file.name.encode("utf-8"))
            digest.update(shard_hash.digest())
        return digest.hexdigest()

    def rows(self, name: str, max_rows: int = 32) -> np.ndarray:
        """Read only the first `max_rows` of a 1D/2D tensor as float32.

        Safetensors slices avoid loading entire large embeddings. BF16 uses
        optional torch on CPU to decode the sliced region.
        """
        if name not in self.files:
            raise KeyError(f"unknown tensor: {name}")
        if max_rows < 1:
            raise ValueError("max_rows must be positive")
        filename = str(self.files[name])
        with safe_open(filename, framework="np") as f:
            sl = f.get_slice(name)
            shape = sl.get_shape()
            dtype = sl.get_dtype()
            if len(shape) not in (1, 2):
                raise ValueError("only vectors and matrices can be materialized as rows")
            row_count = min(max_rows, shape[0]) if len(shape) == 2 else 1
            if dtype != "BF16":
                arr = sl[:row_count] if len(shape) == 2 else sl[:]
                return np.asarray(arr, dtype=np.float32).reshape(row_count, -1)
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise RuntimeError("BF16 weights require pip install -e '.[bf16]'") from exc
        with safe_open(filename, framework="pt", device="cpu") as f:
            sl = f.get_slice(name)
            arr = sl[:row_count] if len(shape) == 2 else sl[:]
            return arr.to(torch.float32).numpy().reshape(row_count, -1)

    def tensor(self, name: str) -> np.ndarray:
        if name not in self.files:
            raise KeyError(f"missing expected Qwen tensor {name}")
        filename = str(self.files[name])
        try:
            with safe_open(filename, framework="np") as f:
                array = f.get_tensor(name)
            return np.asarray(array, dtype=np.float32)
        except TypeError as exc:
            # NumPy safetensors cannot decode BF16. PyTorch is optional, CPU only.
            try:
                import torch  # type: ignore
            except ImportError:
                raise RuntimeError("BF16 weights require: pip install -e '.[bf16]' ") from exc
            with safe_open(filename, framework="pt", device="cpu") as f:
                return f.get_tensor(name).to(torch.float32).numpy()
