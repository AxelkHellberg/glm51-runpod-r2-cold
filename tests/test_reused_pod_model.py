from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import httpx
import pytest

from glm51_runpod_r2_cold import state
from glm51_runpod_r2_cold.constants import RUNPOD_API_BASE_URL
from glm51_runpod_r2_cold.runpod_api import RunpodAPI
from test_config_and_server import make_config


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "create_runpod_pod.py"
MODEL = "zai-org/GLM-5.1-FP8"


@pytest.fixture
def command(tmp_path: Path, monkeypatch):
    spec = importlib.util.spec_from_file_location("create_pod_for_model_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = make_config()
    config.live_deploy = True
    config.state_dir = tmp_path / ".state"

    def state_dir():
        config.state_dir.mkdir(parents=True, exist_ok=True)
        return config.state_dir

    monkeypatch.setattr(state, "ensure_state_dir", state_dir)
    state.write_active_pod_state({"pod_id": "previous-pod"})
    state.write_endpoint_state({"base_url": "https://previous.invalid"})
    state.write_live_action_ack("previous acknowledgement")
    original_state = {path.name: path.read_bytes() for path in config.state_dir.iterdir()}
    writes = []
    for name in ("write_active_pod_state", "write_endpoint_state", "write_live_action_ack"):
        original = getattr(module, name)

        def record_write(value, *, name=name, original=original):
            writes.append(name)
            return original(value)

        monkeypatch.setattr(module, name, record_write)
    monkeypatch.setattr(module, "load_app_config", lambda: config)
    monkeypatch.setattr(module, "_r2_manifest_exists", lambda _: False)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--live-action-ack", "DONE"])
    requests = []

    def invoke(pods, *, restarted=None, created=None):
        def respond(request):
            requests.append((request.method, request.url.path, request.content))
            if request.method == "GET" and request.url.path == "/v1/pods":
                return httpx.Response(200, json=pods)
            if request.method == "POST" and request.url.path.endswith("/start") and restarted is not None:
                return httpx.Response(200, json=restarted)
            if request.method == "POST" and request.url.path == "/v1/pods" and created is not None:
                return httpx.Response(200, json=created)
            pytest.fail(f"Unexpected provider operation: {request.method} {request.url.path}")

        def offline_api(api_key):
            api = RunpodAPI(api_key)
            api._client.close()
            api._client = httpx.Client(base_url=RUNPOD_API_BASE_URL, transport=httpx.MockTransport(respond))
            return api

        monkeypatch.setattr(module, "RunpodAPI", offline_api)
        module.main()

    return config, invoke, requests, writes, original_state


def pod(config, *, status="RUNNING", env=None, pod_id="existing-pod"):
    return {
        "id": pod_id,
        "name": config.runpod.pod_name_prefix + "-existing",
        "desiredStatus": status,
        "env": env,
    }


@pytest.mark.parametrize("status", ["RUNNING", "EXITED"])
@pytest.mark.parametrize("env", [
    {"MODEL_ID": "example/Other-Model", "HF_TOKEN": "private-sentinel"},
    None,
    {},
    {"MODEL_ID": None},
    {"MODEL_ID": ""},
    {"MODEL_ID": "   "},
    {"MODEL_ID": 8},
    {"MODEL_ID": True},
    [{"key": "MODEL_ID", "value": MODEL}],
])
def test_rejects_unverified_selected_model_before_restart_or_any_state_write(command, capsys, status, env):
    config, invoke, requests, writes, original_state = command
    with pytest.raises(SystemExit, match="MODEL_ID") as error:
        invoke([pod(config, status=status, env=env)])
    assert error.value.code
    assert "existing-pod" in str(error.value)
    assert "private-sentinel" not in str(error.value)
    assert "reused" not in capsys.readouterr().out
    assert [(method, path) for method, path, _ in requests] == [("GET", "/v1/pods")]
    assert writes == []
    assert {path.name: path.read_bytes() for path in config.state_dir.iterdir()} == original_state


@pytest.mark.parametrize("actual_model", [MODEL, f"  {MODEL}  "])
def test_reuses_running_pod_for_same_effective_model(command, capsys, actual_model):
    config, invoke, requests, writes, _ = command
    invoke([pod(config, env={"MODEL_ID": actual_model})])
    result = json.loads(capsys.readouterr().out)
    assert result["reused"] is True
    assert result["pod"]["pod_id"] == "existing-pod"
    assert state.load_active_pod_state()["pod_id"] == "existing-pod"
    assert state.load_endpoint_state()["pod_id"] == "existing-pod"
    assert state.read_live_action_ack() == "DONE"
    assert [(method, path) for method, path, _ in requests] == [("GET", "/v1/pods")]
    assert writes == ["write_live_action_ack", "write_active_pod_state", "write_endpoint_state"]


def test_restarts_matching_stopped_pod_with_partial_start_response(command, capsys):
    config, invoke, requests, _, _ = command
    candidate = pod(config, status="EXITED", env={"MODEL_ID": MODEL})
    restarted = {key: value for key, value in candidate.items() if key != "env"}
    restarted["desiredStatus"] = "RUNNING"
    invoke([candidate], restarted=restarted)
    result = json.loads(capsys.readouterr().out)
    assert result["reused"] is True
    assert result["pod"]["desired_status"] == "RUNNING"
    assert state.load_active_pod_state()["pod_id"] == "existing-pod"
    assert [(method, path) for method, path, _ in requests] == [
        ("GET", "/v1/pods"), ("POST", "/v1/pods/existing-pod/start"),
    ]


def test_creates_requested_model_when_no_project_pod_exists(command, capsys):
    config, invoke, requests, _, _ = command
    created = pod(config, env={"MODEL_ID": MODEL}, pod_id="new-pod")
    invoke([], created=created)
    result = json.loads(capsys.readouterr().out)
    assert result["reused"] is False
    assert result["pod"]["pod_id"] == "new-pod"
    payload = json.loads(requests[-1][2])
    assert payload["env"]["MODEL_ID"] == MODEL
    assert [(method, path) for method, path, _ in requests] == [
        ("GET", "/v1/pods"), ("POST", "/v1/pods"),
    ]


def test_does_not_skip_selected_mismatched_pod_to_reuse_another(command):
    config, invoke, requests, writes, _ = command
    mismatch = pod(config, env={"MODEL_ID": "example/Other-Model"}, pod_id="a-mismatch")
    match = pod(config, env={"MODEL_ID": MODEL}, pod_id="z-match")
    with pytest.raises(SystemExit, match="a-mismatch"):
        invoke([match, mismatch])
    assert [(method, path) for method, path, _ in requests] == [("GET", "/v1/pods")]
    assert writes == []
