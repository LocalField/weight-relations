"""Explicit, revision-pinned download for the preregistered CPU experiment.

Run separately from the experiment. Downloads no Python model code. The output
is ignored by git; immutable Hub revision and file hashes are retained locally.
"""
import hashlib
import json
from pathlib import Path


REPO = "Qwen/Qwen2.5-0.5B"
FILES = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "vocab.json", "merges.txt", "generation_config.json"}


def main():
    from huggingface_hub import HfApi, snapshot_download

    target = Path("checkpoints/previous-token-qwen25-05b")
    metadata = target / "source-revision.json"
    if metadata.exists():
        raise ValueError("download already recorded; reuse the pinned local checkpoint")
    info = HfApi().model_info(REPO, files_metadata=True)
    selected = [entry for entry in info.siblings if entry.rfilename in FILES]
    if "model.safetensors" not in {entry.rfilename for entry in selected}:
        raise ValueError("expected single safetensors model missing; review before downloading")
    total = sum(entry.size or 0 for entry in selected)
    if not 0 < total <= 1_200_000_000:
        raise ValueError(f"unexpected download size: {total}")
    snapshot_download(REPO, revision=info.sha, local_dir=target,
                      allow_patterns=sorted(FILES), max_workers=2)
    hashes = {}
    for entry in selected:
        path = target / entry.rfilename
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        hashes[entry.rfilename] = {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}
    record = {"repo_id": REPO, "revision": info.sha, "download_bytes": total,
              "files": hashes, "trust_remote_code": False}
    metadata.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"checkpoint": str(target), "revision": info.sha,
                      "download_bytes": total, "files": len(hashes)}, indent=2))


if __name__ == "__main__":
    main()
