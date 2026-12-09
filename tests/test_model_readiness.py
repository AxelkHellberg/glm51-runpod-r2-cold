from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from glm51_runpod_r2_cold import server, state


REAL_CLIENT = httpx.Client
MODEL = "glm-5.1-fp8"


@pytest.fixture
def clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(server.time, "monotonic", lambda: now[0])

    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(server.time, "sleep", sleep)
    return now


def install_models(monkeypatch, payloads):
    calls = []
    model_calls = [0]

    def respond(request):
        calls.append(request.url.path)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        index = min(model_calls[0], len(payloads) - 1)
        model_calls[0] += 1
        return httpx.Response(200, content=json.dumps(payloads[index]).encode("utf-8"))

    monkeypatch.setattr(
        server.httpx,
        "Client",
        lambda **kwargs: REAL_CLIENT(transport=httpx.MockTransport(respond), **kwargs),
    )
    return calls


@pytest.mark.parametrize("payload", [
    None,
    [],
    {"status": "loading"},
    {"data": None},
    {"data": {}},
    {"data": []},
    {"data": [None]},
    {"data": [{}]},
    {"data": [{"id": 42}]},
    {"data": [{"id": ""}]},
    {"data": [{"id": "  "}]},
    {"data": [{"id": MODEL}, {"id": None}]},
])
def test_successful_http_with_invalid_models_does_not_report_ready(monkeypatch, clock, payload):
    calls = install_models(monkeypatch, [payload])

    with pytest.raises(RuntimeError, match="model"):
        server.wait_for_http_ready("https://offline.invalid", timeout_seconds=1, interval_seconds=1)

    assert calls == ["/health", "/v1/models"]
    assert clock[0] == 1


def test_generic_helper_accepts_valid_discovery_without_expected_model(monkeypatch, clock):
    payload = {"object": "list", "data": [{"id": "custom-model", "owned_by": "fixture"}]}
    install_models(monkeypatch, [payload])

    assert server.wait_for_http_ready("https://offline.invalid") == payload
    assert clock[0] == 0


def test_waits_until_configured_model_appears_and_preserves_response(monkeypatch, clock):
    ready = {"object": "list", "data": [{"id": "other"}, {"id": MODEL}]}
    calls = install_models(monkeypatch, [{"data": [{"id": "other"}]}, ready])

    result = server.wait_for_http_ready(
        "https://offline.invalid", timeout_seconds=3, interval_seconds=1,
        expected_model_name=MODEL,
    )

    assert result == ready
    assert calls == ["/health", "/v1/models", "/health", "/v1/models"]
    assert clock[0] == 1


def test_discovery_recovers_from_invalid_payload(monkeypatch, clock):
    ready = {"data": [{"id": MODEL}]}
    install_models(monkeypatch, [{"data": []}, ready])

    assert server.wait_for_http_ready(
        "https://offline.invalid", timeout_seconds=3, interval_seconds=1,
        expected_model_name=MODEL,
    ) == ready
    assert clock[0] == 1


@pytest.mark.parametrize("value", ["", " ", 1])
def test_invalid_expected_model_is_rejected_before_http(monkeypatch, value):
    def unexpected_client(**kwargs):
        raise AssertionError("invalid expected model must not create an HTTP client")

    monkeypatch.setattr(server.httpx, "Client", unexpected_client)
    with pytest.raises(ValueError, match="expected_model_name"):
        server.wait_for_http_ready("https://offline.invalid", expected_model_name=value)


def load_wait_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "wait_for_pod.py"
    spec = importlib.util.spec_from_file_location("wait_for_pod_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_wait_script(monkeypatch, tmp_path, payloads, model_name=MODEL):
    module = load_wait_script()
    install_models(monkeypatch, payloads)
    monkeypatch.setattr(state, "ensure_state_dir", lambda: tmp_path)
    state.write_active_pod_state({"pod_id": "offline", "proxy_base_url": "https://offline.invalid"})
    state.write_endpoint_state({"confirmed": "previous endpoint"})
    monkeypatch.setattr(module, "load_app_config", lambda: SimpleNamespace(
        runpod=SimpleNamespace(api_key="offline-fixture"),
        vllm=SimpleNamespace(port=8000, served_model_name=model_name),
    ))
    monkeypatch.setattr("sys.argv", ["wait_for_pod.py", "--timeout-seconds", "60"])

    class FakeAPI:
        def __init__(self, api_key):
            assert api_key == "offline-fixture"

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def get_pod(self, pod_id):
            assert pod_id == "offline"
            return {"id": pod_id, "desiredStatus": "RUNNING"}

    monkeypatch.setattr(module, "RunpodAPI", FakeAPI)
    return module


@pytest.mark.parametrize("payload", [
    {"data": []},
    {"status": "loading"},
    {"data": [{"id": "another-model"}]},
    {"data": [{"id": MODEL.upper()}]},
])
def test_wait_entrypoint_preserves_endpoint_until_configured_model_is_ready(
    monkeypatch, clock, tmp_path, capsys, payload,
):
    module = prepare_wait_script(monkeypatch, tmp_path, [payload])
    before = state.endpoint_state_path().read_bytes()

    with pytest.raises(RuntimeError, match="model"):
        module.main()

    assert state.endpoint_state_path().read_bytes() == before
    assert capsys.readouterr().out == ""
    assert clock[0] == 60


@pytest.mark.parametrize("model_name", [MODEL, "custom-served-model"])
def test_wait_entrypoint_saves_discovery_after_configured_model_appears(
    monkeypatch, clock, tmp_path, capsys, model_name,
):
    ready = {"object": "list", "data": [{"id": "another-model"}, {"id": model_name}]}
    module = prepare_wait_script(monkeypatch, tmp_path, [{"data": []}, ready], model_name)

    module.main()

    saved = state.load_endpoint_state()
    assert saved["pod_id"] == "offline"
    assert saved["models"] == ready
    assert json.loads(capsys.readouterr().out) == saved
    assert clock[0] == 15
