import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from glm51_runpod_r2_cold import paths, state
from glm51_runpod_r2_cold.r2_storage import R2Storage


class FakeS3Client:
    def __init__(self, pages, *, failed_key=None):
        self.pages = pages
        self.failed_key = failed_key
        self.delete_calls = []

    def get_paginator(self, operation):
        assert operation == "list_objects_v2"
        return self

    def paginate(self, **kwargs):
        assert kwargs == {"Bucket": "test-bucket", "Prefix": "project/cache/"}
        return iter(self.pages)

    def delete_objects(self, **kwargs):
        assert kwargs["Bucket"] == "test-bucket"
        keys = kwargs["Delete"]["Objects"]
        self.delete_calls.append(keys)
        response = {"Deleted": [item for item in keys if item["Key"] != self.failed_key]}
        if any(item["Key"] == self.failed_key for item in keys):
            response["Errors"] = [
                {"Key": self.failed_key, "Code": "AccessDenied", "Message": "Access denied"}
            ]
        return response


def make_storage(client):
    storage = R2Storage.__new__(R2Storage)
    storage.bucket = "test-bucket"
    storage.client = client
    return storage


def test_delete_prefix_counts_successful_paginated_batches():
    keys = [{"Key": f"project/cache/file-{index}"} for index in range(1001)]
    client = FakeS3Client([{"Contents": keys[:700]}, {"Contents": keys[700:]}])

    assert make_storage(client).delete_prefix("project/cache/") == 1001
    assert [len(batch) for batch in client.delete_calls] == [1000, 1]
    assert [item for batch in client.delete_calls for item in batch] == keys


def test_delete_prefix_skips_delete_request_for_empty_listing():
    client = FakeS3Client([{}])

    assert make_storage(client).delete_prefix("project/cache/") == 0
    assert client.delete_calls == []


def test_delete_prefix_rejects_partial_errors_and_stops_later_batches():
    keys = [{"Key": f"project/cache/file-{index}"} for index in range(1001)]
    client = FakeS3Client([{"Contents": keys}], failed_key="project/cache/file-0")

    with pytest.raises(RuntimeError, match=r"project/cache/file-0.*AccessDenied"):
        make_storage(client).delete_prefix("project/cache/")

    assert len(client.delete_calls) == 1


def test_cleanup_main_preserves_state_when_r2_deletion_partly_fails(monkeypatch, tmp_path, capsys):
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "cleanup_project_resources.py"
    spec = importlib.util.spec_from_file_location("cleanup_project_resources", script_path)
    cleanup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cleanup)

    state_dir = tmp_path / ".state"
    monkeypatch.setattr(paths, "STATE_DIR", state_dir)
    state.write_active_pod_state({"pod_id": "tracked-pod"})
    state.write_endpoint_state({"base_url": "https://example.invalid"})
    state.write_live_action_ack("DONE")
    original_files = {path.name: path.read_bytes() for path in state_dir.iterdir()}

    config = SimpleNamespace(
        runpod=SimpleNamespace(api_key="test-key", pod_name_prefix="project"),
        r2=SimpleNamespace(
            account_id="test-account", bucket="test-bucket", access_key_id="test-key", secret_access_key="test-secret"
        ),
        r2_prefix_base="project/cache/",
        state_dir=state_dir,
    )

    class FakeRunpodAPI:
        def __init__(self, api_key):
            assert api_key == "test-key"

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def list_pods(self):
            return []

    client = FakeS3Client(
        [{"Contents": [{"Key": "project/cache/good"}, {"Key": "project/cache/blocked"}]}],
        failed_key="project/cache/blocked",
    )
    monkeypatch.setattr(cleanup, "parse_args", lambda: argparse.Namespace(confirm=cleanup.PROJECT_CONFIRMATION_VALUE))
    monkeypatch.setattr(cleanup, "load_app_config", lambda: config)
    monkeypatch.setattr(cleanup, "RunpodAPI", FakeRunpodAPI)
    monkeypatch.setattr(cleanup, "R2Storage", lambda **kwargs: make_storage(client))

    with pytest.raises(RuntimeError, match=r"project/cache/blocked.*AccessDenied"):
        cleanup.main()

    assert {path.name: path.read_bytes() for path in state_dir.iterdir()} == original_files
    assert "Deleted " not in capsys.readouterr().out
