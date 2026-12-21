from dataclasses import replace
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from glm51_runpod_r2_cold import bootstrap
from test_config_and_server import make_config


@pytest.fixture
def bootstrap_entry(tmp_path, monkeypatch):
    original = make_config()
    config = replace(
        original,
        model_root_base=tmp_path / "models",
        bootstrap=replace(original.bootstrap, auto_mirror_to_r2=False),
    )
    config.model_root.mkdir(parents=True)
    existing = config.model_root / "incomplete.bin"
    existing.write_bytes(b"keep until the cache is accepted")
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_model.py"
    spec = importlib.util.spec_from_file_location("bootstrap_model_entry", script_path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    monkeypatch.setattr(entry, "load_app_config", lambda: config)

    storage = Mock()
    monkeypatch.setattr(bootstrap, "_build_r2_client", lambda _: storage)
    download = Mock()
    monkeypatch.setattr(bootstrap, "_download_from_huggingface", download)
    return SimpleNamespace(
        main=entry.main,
        config=config,
        existing=existing,
        storage=storage,
        download=download,
    )


@pytest.mark.parametrize(
    "manifest",
    [
        {"model_id": "another-org/another-model"},
        {"model_id": ""},
        {"model_id": " zai-org/GLM-5.1-FP8 "},
        {},
        {"model_id": None},
        {"model_id": 1},
        {"model_id": True},
        {"model_id": ["zai-org/GLM-5.1-FP8"]},
        {"model_id": {"id": "zai-org/GLM-5.1-FP8"}},
        [],
        "zai-org/GLM-5.1-FP8",
    ],
)
def test_bootstrap_rejects_other_or_invalid_manifest_identity_before_changing_files(
    bootstrap_entry, manifest
):
    entry = bootstrap_entry
    entry.storage.read_json.return_value = manifest

    with pytest.raises(RuntimeError, match="R2 manifest model_id must match"):
        entry.main()

    entry.storage.read_json.assert_called_once_with(entry.config.manifest_key)
    entry.storage.download_manifest_tree.assert_not_called()
    entry.storage.upload_model_tree.assert_not_called()
    entry.download.assert_not_called()
    assert entry.existing.read_bytes() == b"keep until the cache is accepted"
    assert list(entry.config.model_root.iterdir()) == [entry.existing]
    assert not entry.config.completion_marker_path.exists()


def test_bootstrap_restores_matching_manifest_and_records_completion(bootstrap_entry, capsys):
    entry = bootstrap_entry
    manifest = {
        "model_id": entry.config.model_id,
        "file_count": 1,
        "total_size_bytes": 5,
        "files": [{"relative_path": "config.json", "size_bytes": 5}],
    }
    entry.storage.read_json.return_value = manifest

    def restore(received_manifest, artifact_prefix, target_root):
        assert received_manifest == manifest
        assert artifact_prefix == entry.config.artifact_prefix
        assert not entry.existing.exists()
        (target_root / "config.json").write_bytes(b"model")

    entry.storage.download_manifest_tree.side_effect = restore
    entry.main()

    result = json.loads(capsys.readouterr().out)
    assert result["source"] == "r2"
    assert result["manifest"] == manifest
    assert (entry.config.model_root / "config.json").read_bytes() == b"model"
    entry.storage.download_manifest_tree.assert_called_once()
    entry.download.assert_not_called()
    marker = json.loads(entry.config.completion_marker_path.read_text())
    assert marker["model_id"] == entry.config.model_id
    assert marker["source"] == "r2"
    assert marker["manifest_key"] == entry.config.manifest_key


def test_bootstrap_downloads_when_manifest_is_absent(bootstrap_entry, capsys):
    entry = bootstrap_entry
    entry.storage.read_json.return_value = None

    def download(config):
        assert config is entry.config
        assert not entry.existing.exists()
        (config.model_root / "config.json").write_bytes(b"fresh")

    entry.download.side_effect = download
    entry.main()

    result = json.loads(capsys.readouterr().out)
    assert result["source"] == "huggingface"
    assert result["manifest"] is None
    assert (entry.config.model_root / "config.json").read_bytes() == b"fresh"
    entry.storage.download_manifest_tree.assert_not_called()
    entry.storage.upload_model_tree.assert_not_called()
    entry.download.assert_called_once_with(entry.config)
    marker = json.loads(entry.config.completion_marker_path.read_text())
    assert marker["source"] == "huggingface"
    assert marker["manifest_key"] is None
