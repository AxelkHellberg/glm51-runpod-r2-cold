"""Offline v2 contract and operator-command regressions; no provider access."""
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from glm51_runpod_r2_cold import state
from glm51_runpod_r2_cold.constants import RUNPOD_API_BASE_URL
from glm51_runpod_r2_cold.runpod_api import RunpodAPI, pod_state_snapshot
from glm51_runpod_r2_cold.workflow import choose_reusable_pod
from test_config_and_server import make_config


def pod(pod_id="pod-1", status="RUNNING"):
    return {"id": pod_id, "name": "glm51-runpod-r2-cold-r2-cold-session",
            "status": status, "cost": 2.5, "gpu": {"id": "NVIDIA H200", "count": 8},
            "env": {"MODEL_ID": "zai-org/GLM-5.1-FP8"}, "startedAt": "2026-12-01T00:00:00Z",
            "ssh": {"direct": {"host": "192.0.2.1"}}}


def page(pods, cursor=None):
    return {"pods": pods, "pagination": {"hasNextPage": cursor is not None, "nextCursor": cursor}}


def api_for(handler):
    api = RunpodAPI("offline-key")
    api.close()
    api._client = httpx.Client(base_url=RUNPOD_API_BASE_URL,
                               headers={"Authorization": "Bearer offline-key"},
                               transport=httpx.MockTransport(handler))
    return api


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_list_follows_v2_cursor_and_get_reads_single_pod():
    requests = []

    def handle(request):
        requests.append(request)
        assert request.url.host == "api.runpod.io"
        assert request.headers["Authorization"] == "Bearer offline-key"
        if request.url.path == "/v2/pods/pod-2":
            return httpx.Response(200, json=pod("pod-2"))
        assert request.url.path == "/v2/pods"
        return httpx.Response(200, json=page([pod("pod-2")]) if request.url.params.get("cursor") == "next/2"
                              else page([pod()], "next/2"))

    with api_for(handle) as api:
        assert [p["id"] for p in api.list_pods()] == ["pod-1", "pod-2"]
        assert api.get_pod("pod-2")["id"] == "pod-2"
    assert len(requests) == 3


@pytest.mark.parametrize("body", [[], {}, {"pods": [], "pagination": {}},
    {"pods": [], "pagination": {"hasNextPage": "false", "nextCursor": None}},
    {"pods": [], "pagination": {"hasNextPage": True, "nextCursor": None}},
    {"pods": [{"id": "missing-status"}], "pagination": {"hasNextPage": False, "nextCursor": None}},
    page([pod(), pod()]), page([pod(status="UNKNOWN")])])
def test_malformed_lists_fail_instead_of_appearing_empty(body):
    with api_for(lambda _: httpx.Response(200, json=body)) as api:
        with pytest.raises(RuntimeError):
            api.list_pods()


def test_repeated_cursor_stops_instead_of_looping():
    calls = []
    def handle(request):
        calls.append(request)
        return httpx.Response(200, json=page([pod(f"pod-{len(calls)}")], "same"))
    with api_for(handle) as api, pytest.raises(RuntimeError):
        api.list_pods()
    assert len(calls) == 2


@pytest.mark.parametrize("body", [None, [], {}, pod("wrong-id")])
def test_get_rejects_missing_or_mismatched_pod(body):
    with api_for(lambda _: httpx.Response(200, json=body)) as api, pytest.raises(RuntimeError):
        api.get_pod("pod-1")


def test_actions_use_v2_action_body_and_registry_paths():
    requests = []
    def handle(request):
        requests.append(request)
        if request.url.path == "/v2/registries":
            return httpx.Response(200, json={"registries": [{"id": "reg-1"}]})
        if request.url.path == "/v2/registries/reg-1":
            return httpx.Response(200, json={"id": "reg-1"})
        assert request.url.path == "/v2/pods/pod-1/action"
        action = json.loads(request.content)["action"]
        return httpx.Response(200, json=pod(status="EXITED" if action == "stop" else "STARTING"))
    with api_for(handle) as api:
        assert api.stop_pod("pod-1")["status"] == "EXITED"
        assert api.start_pod("pod-1")["status"] == "STARTING"
        assert api.list_container_registry_auths() == [{"id": "reg-1"}]
        assert api.get_container_registry_auth("reg-1") == {"id": "reg-1"}
    assert [json.loads(r.content) for r in requests[:2]] == [{"action": "stop"}, {"action": "start"}]


def test_snapshot_and_reuse_ranking_read_v2_fields():
    snapshot = pod_state_snapshot(pod())
    assert snapshot["desired_status"] == "RUNNING"
    assert snapshot["cost_per_hr"] == 2.5
    assert snapshot["gpu_display_name"] == "NVIDIA H200"
    assert snapshot["public_ip"] == "192.0.2.1"
    assert choose_reusable_pod([pod("bad", "ERROR"), pod("starting", "STARTING"), pod()])["id"] == "pod-1"


@pytest.fixture
def command_state(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "ensure_state_dir", lambda: tmp_path)
    state.write_active_pod_state({"pod_id": "pod-1", "proxy_base_url": "https://offline.invalid"})
    state.write_endpoint_state({"pod_id": "pod-1"})
    return tmp_path


@pytest.mark.parametrize("outcome", [204, 200, 202, 302, 401, 403, 404, 409, 429, 500, "timeout", "connection", "body"])
def test_live_down_only_clears_state_after_confirmed_v2_delete(monkeypatch, command_state, outcome):
    command = script("terminate_pod")
    requests = []
    def handle(request):
        requests.append(request)
        assert request.method == "DELETE"
        assert request.url.path == "/v2/pods/pod-1"
        if outcome == "timeout":
            raise httpx.ReadTimeout("offline ambiguous teardown", request=request)
        if outcome == "connection":
            raise httpx.ConnectError("offline connection failure", request=request)
        if outcome == "body":
            return httpx.Response(204, content=b"unexpected body")
        return httpx.Response(outcome)
    monkeypatch.setattr(command, "load_app_config", make_config)
    monkeypatch.setattr(command, "RunpodAPI", lambda _: api_for(handle))
    if outcome == 204:
        command.main()
        assert state.load_active_pod_state() is None
        assert state.load_endpoint_state() is None
    else:
        with pytest.raises((RuntimeError, httpx.HTTPError)):
            command.main()
        assert state.load_active_pod_state()["pod_id"] == "pod-1"
        assert state.load_endpoint_state()["pod_id"] == "pod-1"
    assert len(requests) == 1


def test_project_cleanup_reads_all_pages_before_any_deletion(monkeypatch, command_state):
    command = script("cleanup_project_resources")
    calls = []
    def handle(request):
        calls.append(request)
        assert request.method == "GET"
        if request.url.params.get("cursor"):
            return httpx.Response(503)
        return httpx.Response(200, json=page([pod()], "next"))
    monkeypatch.setattr(sys, "argv", ["cleanup_project_resources.py", "--confirm", "glm51-runpod-r2-cold"])
    monkeypatch.setattr(command, "load_app_config", make_config)
    monkeypatch.setattr(command, "RunpodAPI", lambda _: api_for(handle))
    with pytest.raises(httpx.HTTPStatusError):
        command.main()
    assert len(calls) == 2
    assert state.load_active_pod_state()["pod_id"] == "pod-1"


def test_plan_prints_native_v2_payload_without_provider_access(monkeypatch, capsys):
    command = script("create_runpod_pod")
    config = make_config(registry_auth="private-registry")
    monkeypatch.setattr(sys, "argv", ["create_runpod_pod.py", "--plan"])
    monkeypatch.setattr(command, "load_app_config", lambda: config)
    monkeypatch.setattr(command, "_r2_manifest_exists", lambda _: False)
    command.main()
    payload = json.loads(capsys.readouterr().out)["payload"]
    assert payload["cloud"] == "COMMUNITY"
    assert payload["gpu"] == {"id": "NVIDIA H200", "count": 8}
    assert payload["disk"] == 1000
    assert payload["registry"] == "***REDACTED***"
    assert payload["env"]["R2_SECRET_ACCESS_KEY"] == "***REDACTED***"
    assert "mounts" not in payload
    assert not {"cloudType", "gpuTypeIds", "containerDiskInGb", "imageName", "interruptible"} & payload.keys()


@pytest.mark.parametrize("ack,live", [("", True), ("DONE", False)])
def test_live_up_keeps_existing_approval_gate(monkeypatch, command_state, ack, live):
    command = script("create_runpod_pod")
    config = replace(make_config(), live_deploy=live)
    monkeypatch.setattr(sys, "argv", ["create_runpod_pod.py", "--live-action-ack", ack])
    monkeypatch.setattr(command, "load_app_config", lambda: config)
    monkeypatch.setattr(command, "_r2_manifest_exists", lambda _: False)
    monkeypatch.setattr(command, "RunpodAPI", lambda _: pytest.fail("gate must stop before Runpod access"))
    with pytest.raises(SystemExit):
        command.main()


@pytest.mark.parametrize("status", ["EXITED", "ERROR"])
def test_live_up_restarts_v2_exited_pod(monkeypatch, command_state, capsys, status):
    command = script("create_runpod_pod")
    config = replace(make_config(), live_deploy=True)
    requests = []
    def handle(request):
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json=page([pod(status=status)]))
        assert json.loads(request.content) == {"action": "start"}
        return httpx.Response(200, json=pod(status="STARTING"))
    monkeypatch.setattr(sys, "argv", ["create_runpod_pod.py", "--live-action-ack", "DONE"])
    monkeypatch.setattr(command, "load_app_config", lambda: config)
    monkeypatch.setattr(command, "_r2_manifest_exists", lambda _: True)
    monkeypatch.setattr(command, "RunpodAPI", lambda _: api_for(handle))
    command.main()
    assert state.load_active_pod_state()["desired_status"] == "STARTING"
    assert json.loads(capsys.readouterr().out)["reused"] is True
    assert len(requests) == 2


def test_live_up_retains_state_and_refuses_creation_after_unknown_inventory_status(monkeypatch, command_state):
    command = script("create_runpod_pod")
    config = replace(make_config(), live_deploy=True)
    def handle(request):
        assert request.method == "GET", "Uncertain inventory must not permit a replacement Pod"
        return httpx.Response(200, json=page([pod(status="UNKNOWN")]))
    monkeypatch.setattr(sys, "argv", ["create_runpod_pod.py", "--live-action-ack", "DONE"])
    monkeypatch.setattr(command, "load_app_config", lambda: config)
    monkeypatch.setattr(command, "_r2_manifest_exists", lambda _: True)
    monkeypatch.setattr(command, "RunpodAPI", lambda _: api_for(handle))
    with pytest.raises(RuntimeError):
        command.main()
    assert state.load_active_pod_state()["pod_id"] == "pod-1"
    assert state.load_endpoint_state()["pod_id"] == "pod-1"


@pytest.mark.parametrize("gpu_types,interruptible,compute", [([], False, "GPU"),
    (["NVIDIA H200", "NVIDIA H100"], False, "GPU"), (["NVIDIA H200"], True, "GPU"),
    (["NVIDIA H200"], False, "CPU")])
def test_payload_rejects_unsupported_v1_settings(gpu_types, interruptible, compute):
    config = make_config()
    config = replace(config, runpod=replace(config.runpod, gpu_type_ids=gpu_types,
                     interruptible=interruptible, compute_type=compute))
    with pytest.raises(ValueError):
        config.pod_payload()


def test_live_up_posts_v2_payload_and_records_created_pod(monkeypatch, command_state, capsys):
    command = script("create_runpod_pod")
    config = replace(make_config(), live_deploy=True)
    requests = []
    def handle(request):
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json=page([]))
        assert request.url.path == "/v2/pods"
        payload = json.loads(request.content)
        assert payload["gpu"] == {"id": "NVIDIA H200", "count": 8}
        assert payload["cloud"] == "COMMUNITY"
        assert payload["image"] == config.runpod.image_name
        assert "mounts" not in payload
        return httpx.Response(201, json=pod(status="PROVISIONING"))
    monkeypatch.setattr(sys, "argv", ["create_runpod_pod.py", "--live-action-ack", "DONE"])
    monkeypatch.setattr(command, "load_app_config", lambda: config)
    monkeypatch.setattr(command, "_r2_manifest_exists", lambda _: True)
    monkeypatch.setattr(command, "RunpodAPI", lambda _: api_for(handle))
    command.main()
    assert state.load_active_pod_state()["desired_status"] == "PROVISIONING"
    assert json.loads(capsys.readouterr().out)["reused"] is False
    assert len(requests) == 2


@pytest.mark.parametrize("status", ["RUNNING", "ERROR", "TERMINATED"])
def test_wait_command_uses_v2_get_and_stops_on_terminal_status(monkeypatch, command_state, status):
    command = script("wait_for_pod")
    def handle(request):
        assert request.method == "GET"
        assert request.url.path == "/v2/pods/pod-1"
        return httpx.Response(200, json=pod(status=status))
    monkeypatch.setattr(sys, "argv", ["wait_for_pod.py", "--timeout-seconds", "1"])
    monkeypatch.setattr(command, "load_app_config", make_config)
    monkeypatch.setattr(command, "RunpodAPI", lambda _: api_for(handle))
    monkeypatch.setattr(command, "wait_for_http_ready", lambda *a, **kw: {"data": []})
    if status == "RUNNING":
        command.main()
        assert state.load_endpoint_state()["models"] == {"data": []}
    else:
        with pytest.raises(SystemExit, match=status):
            command.main()
    assert state.load_active_pod_state()["desired_status"] == status


def test_doctor_reads_v2_inventory_and_registry(monkeypatch, capsys):
    command = script("doctor")
    config = make_config(registry_auth="reg-1")
    calls = []
    def handle(request):
        calls.append(request)
        if request.url.path == "/v2/pods":
            return httpx.Response(200, json=page([]))
        assert request.url.path == "/v2/registries/reg-1"
        return httpx.Response(200, json={"id": "reg-1", "name": "offline"})
    class OfflineR2:
        def __init__(self, **kwargs): pass
        def head_bucket(self): pass
        def object_exists(self, key): return True
    monkeypatch.setattr(command, "load_app_config", lambda: config)
    monkeypatch.setattr(command, "RunpodAPI", lambda _: api_for(handle))
    monkeypatch.setattr(command, "R2Storage", OfflineR2)
    command.main()
    assert len(calls) == 2
    assert "All required checks passed" in capsys.readouterr().out


@pytest.mark.parametrize("outcome", [202, 500, "timeout"])
def test_project_cleanup_keeps_local_and_r2_state_on_unconfirmed_delete(monkeypatch, command_state, outcome):
    command = script("cleanup_project_resources")
    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=page([pod()]))
        assert request.method == "DELETE"
        if outcome == "timeout":
            raise httpx.ReadTimeout("offline ambiguous deletion", request=request)
        return httpx.Response(outcome)
    monkeypatch.setattr(sys, "argv", ["cleanup_project_resources.py", "--confirm", "glm51-runpod-r2-cold"])
    monkeypatch.setattr(command, "load_app_config", make_config)
    monkeypatch.setattr(command, "RunpodAPI", lambda _: api_for(handle))
    monkeypatch.setattr(command, "R2Storage", lambda **kw: pytest.fail("R2 must be retained"))
    with pytest.raises((RuntimeError, httpx.HTTPError)):
        command.main()
    assert state.load_active_pod_state()["pod_id"] == "pod-1"
    assert state.load_endpoint_state()["pod_id"] == "pod-1"


@pytest.mark.parametrize("outcome", [400, 500, 503, "timeout"])
def test_create_fallback_only_follows_definitive_capacity_rejection(outcome):
    command = script("create_runpod_pod")
    clouds = []
    def handle(request):
        clouds.append(json.loads(request.content)["cloud"])
        if len(clouds) == 2:
            return httpx.Response(201, json=pod(status="PROVISIONING"))
        if outcome == "timeout":
            raise httpx.ReadTimeout("offline ambiguous creation", request=request)
        return httpx.Response(outcome, json={"detail": "No instances currently available"})
    with api_for(handle) as api:
        if outcome == 400:
            created, cloud = command._create_pod_with_capacity_fallback(api, make_config().pod_payload(), "COMMUNITY")
            assert created["status"] == "PROVISIONING"
            assert cloud == "SECURE"
            assert clouds == ["COMMUNITY", "SECURE"]
        else:
            with pytest.raises(httpx.HTTPError):
                command._create_pod_with_capacity_fallback(api, make_config().pod_payload(), "COMMUNITY")
            assert clouds == ["COMMUNITY"]
