from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from boto3.exceptions import S3UploadFailedError

from glm51_runpod_r2_cold import bootstrap
from glm51_runpod_r2_cold.config import load_app_config


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def bootstrap_entry(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("bootstrap_entry", ROOT / "scripts" / "bootstrap_model.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    config = load_app_config()
    config = replace(
        config,
        model_root_base=tmp_path / "models",
        r2=replace(
            config.r2,
            account_id="offline-account",
            bucket="offline-bucket",
            access_key_id="offline-key",
            secret_access_key="offline-secret",
        ),
        bootstrap=replace(config.bootstrap, auto_mirror_to_r2=True),
    )
    monkeypatch.setattr(entry, "load_app_config", lambda: config)
    storage = Mock()
    storage.read_json.return_value = None
    monkeypatch.setattr(bootstrap, "_build_r2_client", lambda _: storage)

    def download(download_config):
        download_config.model_root.mkdir(parents=True, exist_ok=True)
        (download_config.model_root / "config.json").write_text('{"model_type": "offline"}\n', encoding="utf-8")
        (download_config.model_root / "weights.safetensors").write_bytes(b"complete model fixture")

    downloader = Mock(side_effect=download)
    monkeypatch.setattr(bootstrap, "_download_from_huggingface", downloader)
    return entry, config, storage, downloader


@pytest.mark.parametrize("failure", [OSError("upload interrupted"), S3UploadFailedError("upload failed")])
def test_failed_optional_mirror_preserves_completed_model_for_entrypoint_retry(bootstrap_entry, capsys, failure):
    entry, config, storage, downloader = bootstrap_entry
    storage.upload_model_tree.side_effect = failure

    with pytest.raises(type(failure), match=str(failure)):
        entry.main()

    marker = json.loads(config.completion_marker_path.read_text(encoding="utf-8"))
    assert marker["source"] == "huggingface"
    assert marker["manifest_key"] is None
    assert marker["file_count"] is None
    assert marker["total_size_bytes"] is None
    before = {path.name: path.read_bytes() for path in config.model_root.iterdir()}
    assert capsys.readouterr().out == ""

    entry.main()

    result = json.loads(capsys.readouterr().out)
    assert result == {"source": "local", "manifest": None, "model_root": str(config.model_root)}
    assert {path.name: path.read_bytes() for path in config.model_root.iterdir()} == before
    downloader.assert_called_once_with(config)
    storage.read_json.assert_called_once_with(config.manifest_key)
    assert storage.upload_model_tree.call_count == 1


def test_failed_download_stays_incomplete_and_does_not_start_mirror(bootstrap_entry, capsys):
    entry, config, storage, downloader = bootstrap_entry

    def interrupted_download(download_config):
        assert not (download_config.model_root / "partial.safetensors").exists()
        (download_config.model_root / "partial.safetensors").write_bytes(b"partial")
        raise OSError("download interrupted")

    downloader.side_effect = interrupted_download
    for _ in range(2):
        with pytest.raises(OSError, match="download interrupted"):
            entry.main()
        assert not config.completion_marker_path.exists()

    assert downloader.call_count == 2
    storage.upload_model_tree.assert_not_called()
    assert capsys.readouterr().out == ""


def test_successful_mirror_replaces_local_marker_with_manifest_details(bootstrap_entry, capsys):
    entry, config, storage, downloader = bootstrap_entry
    manifest = {"file_count": 2, "total_size_bytes": 42}

    def upload(**kwargs):
        marker = json.loads(config.completion_marker_path.read_text(encoding="utf-8"))
        assert marker["manifest_key"] is None
        assert kwargs["source_root"] == config.model_root
        return manifest

    storage.upload_model_tree.side_effect = upload
    entry.main()

    result = json.loads(capsys.readouterr().out)
    assert result["source"] == "huggingface"
    assert result["manifest"] == manifest
    marker = json.loads(config.completion_marker_path.read_text(encoding="utf-8"))
    assert marker["manifest_key"] == config.manifest_key
    assert marker["file_count"] == 2
    assert marker["total_size_bytes"] == 42
    downloader.assert_called_once_with(config)


def test_disabled_optional_mirror_retains_successful_local_bootstrap(bootstrap_entry, capsys):
    entry, config, storage, downloader = bootstrap_entry
    config.bootstrap.auto_mirror_to_r2 = False

    entry.main()

    assert json.loads(capsys.readouterr().out)["source"] == "huggingface"
    assert config.completion_marker_path.exists()
    downloader.assert_called_once_with(config)
    storage.upload_model_tree.assert_not_called()


def test_successful_r2_restore_keeps_its_existing_completion_metadata(bootstrap_entry, capsys):
    entry, config, storage, downloader = bootstrap_entry
    manifest = {"file_count": 1, "total_size_bytes": 8}
    storage.read_json.return_value = manifest

    def restore(_manifest, _prefix, target):
        (target / "weights.safetensors").write_bytes(b"restored")

    storage.download_manifest_tree.side_effect = restore
    entry.main()

    assert json.loads(capsys.readouterr().out)["source"] == "r2"
    marker = json.loads(config.completion_marker_path.read_text(encoding="utf-8"))
    assert marker["source"] == "r2"
    assert marker["manifest_key"] == config.manifest_key
    assert marker["file_count"] == 1
    downloader.assert_not_called()
    storage.upload_model_tree.assert_not_called()


def test_failed_r2_restore_stays_incomplete(bootstrap_entry, capsys):
    entry, config, storage, downloader = bootstrap_entry
    storage.read_json.return_value = {"file_count": 1, "total_size_bytes": 8}
    storage.download_manifest_tree.side_effect = OSError("restore interrupted")

    with pytest.raises(OSError, match="restore interrupted"):
        entry.main()

    assert not config.completion_marker_path.exists()
    downloader.assert_not_called()
    storage.upload_model_tree.assert_not_called()
    assert capsys.readouterr().out == ""
