from io import BytesIO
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
