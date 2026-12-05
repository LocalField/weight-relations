"""Observe a real tiny HF Qwen2, compare SQL, and reject three SQL mutations."""
import json
from pathlib import Path
import tempfile

from weight_relations.qwen_oracle import validate_tiny_qwen


def main():
    root = Path("outputs/qwen-oracle")
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    report = validate_tiny_qwen(run)
    print(json.dumps({"artifacts": str(run), "stages_checked": len(report["comparison"]),
                      "max_absolute_error": max(c["max_absolute_error"] for c in report["comparison"].values()),
                      "mutations_rejected": list(report["mutations"]),
                      "torch_version": report["reference"]["torch_version"],
                      "transformers_version": report["reference"]["transformers_version"],
                      "database_unchanged": report["database_unchanged"]}, indent=2))


if __name__ == "__main__":
    main()
