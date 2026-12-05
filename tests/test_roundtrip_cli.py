import json
import os
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file

from weight_relations import roundtrip
from weight_relations.cli import main


def _checkpoint(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    save_file({"weight": np.arange(6, dtype="float32").reshape(2, 3)}, str(source / "model.safetensors"))
    return source


def test_cli_roundtrip_works_without_source(tmp_path, capsys):
    source = _checkpoint(tmp_path)
    original = (source / "model.safetensors").read_bytes()
    database = tmp_path / "weights.sqlite"
    main(["checkpoint-import", str(source), "--db", str(database), "--model-id", "cli", "--batch-size", "3"])
    stored = json.loads(capsys.readouterr().out)
    assert (stored["files"], stored["tensors"], stored["elements"]) == (1, 1, 6)
    source.rename(tmp_path / "hidden-source")
    restored = tmp_path / "restored"
    main(["checkpoint-export", "--db", str(database), "--model-id", "cli", "--out", str(restored), "--batch-size", "1"])
    assert json.loads(capsys.readouterr().out) == stored
    assert (restored / "model.safetensors").read_bytes() == original


@pytest.mark.skipif(not (sys.platform.startswith("linux") or os.name == "nt"), reason="native no-replace publication")
def test_publication_keeps_directory_created_after_final_checks(tmp_path, monkeypatch):
    source = _checkpoint(tmp_path)
    database = tmp_path / "weights.sqlite"
    roundtrip.import_checkpoint(source, database, "race")
    original_publish = roundtrip._publish_directory
    observed = {}

    def competing_creator(stage, destination):
        destination.mkdir()
        observed["inode"] = destination.stat().st_ino
        original_publish(stage, destination)

    monkeypatch.setattr(roundtrip, "_publish_directory", competing_creator)
    destination = tmp_path / "restored"
    with pytest.raises(ValueError, match="output already exists"):
        roundtrip.export_checkpoint(database, "race", destination)
    assert destination.is_dir()
    assert destination.stat().st_ino == observed["inode"]
    assert list(destination.iterdir()) == []
    assert list(tmp_path.glob(".restored-*")) == []


@pytest.mark.parametrize("name", ["C:/escape/model.safetensors", "C:relative.safetensors", "dir/model.safetensors:stream"])
def test_checkpoint_index_rejects_windows_drives_and_streams(tmp_path, name):
    source = _checkpoint(tmp_path)
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": name}}))
    with pytest.raises(ValueError, match="unsafe checkpoint file name"):
        roundtrip.import_checkpoint(source, tmp_path / "weights.sqlite", "paths")
