from io import BytesIO
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError, IncompleteReadError
from botocore.response import StreamingBody

from glm51_runpod_r2_cold.r2_storage import R2Storage


def make_storage(client):
    storage = R2Storage.__new__(R2Storage)
    storage.bucket = "test-bucket"
    storage.client = client
    return storage


@pytest.mark.parametrize(
    ("payload", "content_length", "error"),
    [
        ('{"model_id": "modèle"}'.encode("utf-8"), None, None),
        (b"not json", None, ValueError),
        (b"\xff", None, UnicodeDecodeError),
        (b"{}", 10, IncompleteReadError),
    ],
)
def test_read_json_closes_stream_on_success_and_failure(payload, content_length, error):
    raw = BytesIO(payload)
    body = StreamingBody(raw, len(payload) if content_length is None else content_length)
    client = SimpleNamespace(head_object=Mock(), get_object=Mock(return_value={"Body": body}))
    storage = make_storage(client)

    if error is None:
        assert storage.read_json("model/manifest.json") == {"model_id": "modèle"}
    else:
        with pytest.raises(error):
            storage.read_json("model/manifest.json")

    assert raw.closed
    client.head_object.assert_called_once_with(Bucket="test-bucket", Key="model/manifest.json")
    client.get_object.assert_called_once_with(Bucket="test-bucket", Key="model/manifest.json")


def test_missing_json_returns_none_without_opening_a_stream():
    error = ClientError({"Error": {"Code": "NoSuchKey"}}, "HeadObject")
    client = SimpleNamespace(head_object=Mock(side_effect=error), get_object=Mock())

    assert make_storage(client).read_json("missing.json") is None
    client.get_object.assert_not_called()


def test_json_download_errors_propagate():
    error = ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject")
    client = SimpleNamespace(head_object=Mock(), get_object=Mock(side_effect=error))

    with pytest.raises(ClientError) as caught:
        make_storage(client).read_json("manifest.json")

    assert caught.value is error


@pytest.mark.parametrize("code", ["404", "NoSuchKey", "NotFound"])
def test_json_deleted_after_existence_check_is_a_cache_miss(code):
    error = ClientError({"Error": {"Code": code}}, "GetObject")
    client = SimpleNamespace(head_object=Mock(), get_object=Mock(side_effect=error))

    assert make_storage(client).read_json("manifest.json") is None
    client.head_object.assert_called_once()
    client.get_object.assert_called_once()


@pytest.mark.parametrize("code", ["NoSuchKey", "AccessDenied"])
def test_bootstrap_entrypoint_handles_disappearing_manifest(tmp_path, monkeypatch, code):
    from glm51_runpod_r2_cold import bootstrap, config
    from test_config_and_server import make_config

    settings = make_config()
    settings.model_root_base = tmp_path / "models"
    settings.bootstrap.auto_mirror_to_r2 = False
    error = ClientError({"Error": {"Code": code}}, "GetObject")
    client = SimpleNamespace(head_object=Mock(), get_object=Mock(side_effect=error))
    monkeypatch.setattr(config, "load_app_config", lambda: settings)
    monkeypatch.setattr(bootstrap, "_build_r2_client", lambda _: make_storage(client))

    def download(_):
        (settings.model_root / "config.json").write_text("{}", encoding="utf-8")

    download_mock = Mock(side_effect=download)
    monkeypatch.setattr(bootstrap, "_download_from_huggingface", download_mock)
    script = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_model.py"

    if code == "AccessDenied":
        with pytest.raises(ClientError) as caught:
            runpy.run_path(str(script), run_name="__main__")
        assert caught.value is error
        download_mock.assert_not_called()
        assert not settings.completion_marker_path.exists()
    else:
        runpy.run_path(str(script), run_name="__main__")
        download_mock.assert_called_once_with(settings)
        assert (settings.model_root / "config.json").read_text() == "{}"
        assert settings.completion_marker_path.exists()
