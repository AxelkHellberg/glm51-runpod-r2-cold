from dataclasses import replace
from unittest.mock import create_autospec

from huggingface_hub import snapshot_download
import pytest

from glm51_runpod_r2_cold import bootstrap
from test_config_and_server import make_config


@pytest.mark.parametrize("token", [None, "hf-test-token"])
def test_download_uses_installed_huggingface_signature(tmp_path, monkeypatch, token):
    config = replace(make_config(), model_root_base=tmp_path, hf_token=token)
    metadata = config.model_root / ".cache" / "huggingface"
    metadata.mkdir(parents=True)
    (metadata / "download.metadata").write_text("fixture", encoding="utf-8")
    download = create_autospec(snapshot_download, return_value=str(config.model_root))
    monkeypatch.setattr(bootstrap, "snapshot_download", download)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)

    bootstrap._download_from_huggingface(config)

    download.assert_called_once_with(
        repo_id=config.model_id,
        local_dir=str(config.model_root),
        token=token,
    )
    assert config.model_root.is_dir()
    assert not (config.model_root / ".cache").exists()
