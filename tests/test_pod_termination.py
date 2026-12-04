import importlib.util
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from glm51_runpod_r2_cold import state
from glm51_runpod_r2_cold.runpod_api import RunpodAPI


@pytest.fixture
def termination(monkeypatch, tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "terminate_pod.py"
    spec = importlib.util.spec_from_file_location("terminate_pod", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(state, "ensure_state_dir", lambda: tmp_path)
    monkeypatch.setattr(
        module,
        "load_app_config",
        lambda: SimpleNamespace(
            runpod=SimpleNamespace(api_key="offline-test-key", pod_name_prefix="example")
        ),
    )
    state.write_active_pod_state({"pod_id": "tracked-pod"})
    state.write_endpoint_state({"pod_id": "tracked-pod", "base_url": "offline"})
    return module


def use_transport(monkeypatch, module, handler):
    class OfflineAPI(RunpodAPI):
        def __init__(self, api_key):
            self._client = httpx.Client(
                base_url="https://offline.invalid/v1",
                transport=httpx.MockTransport(handler),
            )

    monkeypatch.setattr(module, "RunpodAPI", OfflineAPI)


@pytest.mark.parametrize("delete_status", [204, 404])
def test_successful_or_already_absent_pod_clears_tracked_state(
    termination, monkeypatch, delete_status, capsys
):
    requests = []

    def handler(request):
        requests.append((request.method, request.url.path))
        return httpx.Response(
            delete_status if request.method == "DELETE" else 204,
            request=request,
        )

    use_transport(monkeypatch, termination, handler)
    termination.main()

    assert requests == [
        ("POST", "/v1/pods/tracked-pod/stop"),
        ("DELETE", "/v1/pods/tracked-pod"),
    ]
    assert state.load_active_pod_state() is None
    assert state.load_endpoint_state() is None
    assert capsys.readouterr().out == "Pod tracked-pod is absent. Cleared local state.\n"


@pytest.mark.parametrize("delete_status", [401, 403, 409, 500])
def test_other_delete_errors_preserve_tracked_state(
    termination, monkeypatch, delete_status
):
    def handler(request):
        return httpx.Response(
            delete_status if request.method == "DELETE" else 204,
            request=request,
        )

    use_transport(monkeypatch, termination, handler)

    with pytest.raises(httpx.HTTPStatusError) as exc:
        termination.main()

    assert exc.value.response.status_code == delete_status
    assert state.load_active_pod_state() == {"pod_id": "tracked-pod"}
    assert state.load_endpoint_state() == {"pod_id": "tracked-pod", "base_url": "offline"}


@pytest.mark.parametrize("error_type", [httpx.ReadTimeout, httpx.ConnectError])
def test_uncertain_delete_requests_preserve_tracked_state(
    termination, monkeypatch, error_type
):
    def handler(request):
        if request.method == "DELETE":
            raise error_type("offline request failed", request=request)
        return httpx.Response(204, request=request)

    use_transport(monkeypatch, termination, handler)

    with pytest.raises(error_type):
        termination.main()

    assert state.load_active_pod_state() == {"pod_id": "tracked-pod"}
    assert state.load_endpoint_state() == {"pod_id": "tracked-pod", "base_url": "offline"}


def test_missing_pod_on_stop_and_delete_still_clears_state(termination, monkeypatch):
    use_transport(
        monkeypatch,
        termination,
        lambda request: httpx.Response(404, request=request),
    )

    termination.main()

    assert state.load_active_pod_state() is None
    assert state.load_endpoint_state() is None
