import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from glm51_runpod_r2_cold import config, paths, state


R2_VALUES = {
    "R2_ACCOUNT_ID": "offline-account",
    "R2_BUCKET": "offline-bucket",
    "R2_ACCESS_KEY_ID": "offline-access-key",
    "R2_SECRET_ACCESS_KEY": "offline-secret-key",
}


@pytest.fixture
def cleanup_command(monkeypatch, tmp_path):
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "cleanup_project_resources.py"
    spec = importlib.util.spec_from_file_location("cleanup_r2_configuration", script_path)
    cleanup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cleanup)

    # Exercise the real argument parser and configuration loader without reading
    # a developer's dotenv file or constructing either network client.
    monkeypatch.setattr(sys, "argv", [str(script_path), "--confirm", cleanup.PROJECT_CONFIRMATION_VALUE])
    monkeypatch.setattr(config, "load_dotenv", lambda *args, **kwargs: None)
    for name, value in R2_VALUES.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("RUNPOD_API_KEY", "offline-runpod-key")
    monkeypatch.setenv("RUNPOD_POD_NAME", "offline-project")
    monkeypatch.delenv("RUNPOD_GPU_COUNT", raising=False)

    state_dir = tmp_path / ".state"
    monkeypatch.setattr(paths, "STATE_DIR", state_dir)
    monkeypatch.setattr(config, "STATE_DIR", state_dir)
    state.write_active_pod_state({"pod_id": "offline-pod"})
    state.write_endpoint_state({"base_url": "https://example.invalid"})
    state.write_live_action_ack("DONE")
    original_files = {path.name: path.read_bytes() for path in state_dir.iterdir()}
    calls = []

    class FakeRunpodAPI:
        def __init__(self, api_key):
            assert api_key == "offline-runpod-key"
            calls.append("runpod-client")

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def list_pods(self):
            calls.append("list-pods")
            return [{"id": "offline-pod", "name": "offline-project-session"}]

        def stop_pod(self, pod_id):
            calls.append(("stop-pod", pod_id))

        def delete_pod(self, pod_id):
            calls.append(("delete-pod", pod_id))

    class FakeR2Storage:
        def __init__(self, **kwargs):
            assert kwargs == {
                "account_id": R2_VALUES["R2_ACCOUNT_ID"],
                "bucket": R2_VALUES["R2_BUCKET"],
                "access_key_id": R2_VALUES["R2_ACCESS_KEY_ID"],
                "secret_access_key": R2_VALUES["R2_SECRET_ACCESS_KEY"],
            }
            calls.append("r2-client")

        def delete_prefix(self, prefix):
            calls.append(("delete-prefix", prefix))
            return 2

    monkeypatch.setattr(cleanup, "RunpodAPI", FakeRunpodAPI)
    monkeypatch.setattr(cleanup, "R2Storage", FakeR2Storage)
    return SimpleNamespace(main=cleanup.main, calls=calls, state_dir=state_dir, original_files=original_files)


@pytest.mark.parametrize("missing_name", R2_VALUES)
@pytest.mark.parametrize("missing_value", [None, ""])
def test_cleanup_rejects_partial_r2_before_provider_calls(
    cleanup_command, monkeypatch, capsys, missing_name, missing_value
):
    if missing_value is None:
        monkeypatch.delenv(missing_name)
    else:
        monkeypatch.setenv(missing_name, missing_value)

    with pytest.raises(SystemExit) as failure:
        cleanup_command.main()

    assert missing_name in str(failure.value)
    assert cleanup_command.calls == []
    assert {path.name: path.read_bytes() for path in cleanup_command.state_dir.iterdir()} == cleanup_command.original_files
    output = capsys.readouterr().out + str(failure.value)
    assert "Deleted " not in output
    assert not any(value in output for value in R2_VALUES.values())


def test_cleanup_reports_every_missing_r2_setting(cleanup_command, monkeypatch):
    for name in list(R2_VALUES)[1:]:
        monkeypatch.delenv(name)

    with pytest.raises(SystemExit) as failure:
        cleanup_command.main()

    for name in list(R2_VALUES)[1:]:
        assert name in str(failure.value)
    assert cleanup_command.calls == []
    assert {path.name: path.read_bytes() for path in cleanup_command.state_dir.iterdir()} == cleanup_command.original_files


def test_cleanup_without_r2_settings_preserves_pod_only_behavior(cleanup_command, monkeypatch, capsys):
    for name in R2_VALUES:
        monkeypatch.delenv(name)

    cleanup_command.main()

    assert cleanup_command.calls == [
        "runpod-client", "list-pods", ("stop-pod", "offline-pod"), ("delete-pod", "offline-pod")
    ]
    assert not cleanup_command.state_dir.exists()
    assert "Deleted 1 Pod(s) and 0 R2 object(s)" in capsys.readouterr().out


def test_cleanup_with_complete_r2_settings_preserves_full_cleanup(cleanup_command, capsys):
    cleanup_command.main()

    assert cleanup_command.calls == [
        "runpod-client", "list-pods", ("stop-pod", "offline-pod"), ("delete-pod", "offline-pod"),
        "r2-client", ("delete-prefix", "glm51-runpod-r2-cold/r2-cold"),
    ]
    assert not cleanup_command.state_dir.exists()
    assert "Deleted 1 Pod(s) and 2 R2 object(s)" in capsys.readouterr().out
