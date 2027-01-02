import importlib.util
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from glm51_runpod_r2_cold import bootstrap
from glm51_runpod_r2_cold.r2_storage import R2Storage
from test_config_and_server import make_config
from test_r2_upload_sources import RecordingClient, mirror


@pytest.mark.parametrize("shape", ["missing", "file", "empty", "all-excluded"])
def test_invalid_source_inventory_stops_before_storage_calls(tmp_path: Path, shape: str) -> None:
    root = tmp_path / "model"
    excluded = []
    if shape == "file":
        root.write_bytes(b"not a directory")
    elif shape != "missing":
        root.mkdir()
        if shape == "all-excluded":
            cache = root / ".cache"
            cache.mkdir()
            (cache / "progress").write_bytes(b"download metadata")
            excluded.append(cache)
    client = RecordingClient()
    list_calls = []

    with pytest.raises(RuntimeError, match="[Ss]ource.*(directory|files)"):
        mirror(root, client, excluded=excluded, on_list=lambda: list_calls.append(True))

    assert client.objects == {}
    assert client.manifests == []
    assert list_calls == []


def test_zero_byte_model_file_is_a_nonempty_inventory(tmp_path: Path) -> None:
    (tmp_path / "empty.json").touch()
    client = RecordingClient()

    manifest = mirror(tmp_path, client)

    assert manifest["file_count"] == 1
    assert manifest["total_size_bytes"] == 0
    assert client.objects == {"model/files/empty.json": b""}
    assert len(client.manifests) == 1


@pytest.mark.parametrize("shape", ["missing", "file", "empty", "valid"])
def test_bootstrap_entrypoint_checks_downloaded_inventory_before_mirroring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], shape: str
) -> None:
    config = replace(make_config(), model_root_base=tmp_path / "models")
    script = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_model.py"
    spec = importlib.util.spec_from_file_location("bootstrap_entrypoint", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    client = RecordingClient()
    storage = object.__new__(R2Storage)
    storage.bucket = "test-bucket"
    storage.client = client
    storage.read_json = lambda key: None
    list_calls = []

    def list_etags(prefix: str) -> dict[str, str]:
        list_calls.append(prefix)
        return {key: "etag" for key in client.objects}

    storage.list_object_etags = list_etags

    def download(**kwargs: object) -> str:
        root = Path(kwargs["local_dir"])
        (root / "weights.bin").write_bytes(b"downloaded model")
        if shape in {"missing", "file"}:
            # Simulate source removal after download, before the mirror inventory.
            shutil.rmtree(root)
            if shape == "file":
                root.write_bytes(b"replaced model root")
        elif shape == "empty":
            (root / "weights.bin").unlink()
        else:
            (root / "nested").mkdir()
            (root / "nested" / "empty.json").touch()
        return str(root)

    monkeypatch.setattr(cli, "load_app_config", lambda: config)
    monkeypatch.setattr(bootstrap, "_build_r2_client", lambda cfg: storage)
    monkeypatch.setattr(bootstrap, "snapshot_download", download)

    if shape != "valid":
        with pytest.raises(RuntimeError, match="[Ss]ource.*(directory|files)"):
            cli.main()
        assert capsys.readouterr().out == ""
        assert not config.completion_marker_path.exists()
        assert client.objects == {}
        assert client.manifests == []
        assert list_calls == []
    else:
        cli.main()
        output = json.loads(capsys.readouterr().out)
        assert output["source"] == "huggingface"
        assert output["manifest"]["file_count"] == 2
        assert len(client.objects) == 2
        assert len(client.manifests) == 1
        assert len(list_calls) == 1
        marker = json.loads(config.completion_marker_path.read_text())
        assert marker["file_count"] == 2
