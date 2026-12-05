import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from glm51_runpod_r2_cold import config as config_module
from glm51_runpod_r2_cold.config import AppConfig, load_app_config
from glm51_runpod_r2_cold.server import build_vllm_command


def load_isolated_config(monkeypatch: pytest.MonkeyPatch, values: dict[str, str]) -> AppConfig:
    monkeypatch.setattr(config_module, "load_dotenv", lambda *args, **kwargs: None)
    with patch.dict(os.environ, values, clear=True):
        return load_app_config()


def assert_chat_model_matches_server(monkeypatch: pytest.MonkeyPatch, operator: AppConfig) -> None:
    container = load_isolated_config(monkeypatch, operator.pod_payload()["env"])
    command = build_vllm_command(container)
    served_name = command[command.index("--served-model-name") + 1]

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "test_prompt.py"
    spec = importlib.util.spec_from_file_location("chat_prompt_script", script_path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "parse_args", lambda: SimpleNamespace(prompt="hello"))
    monkeypatch.setattr(script, "load_app_config", lambda: operator)
    monkeypatch.setattr(script, "load_endpoint_state", lambda: {"base_url": "https://pod.invalid"})
    requests = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.method == "POST"
        assert request.url == "https://pod.invalid/v1/chat/completions"
        assert json.loads(request.content)["model"] == served_name
        assert served_name == operator.vllm.served_model_name
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = httpx.Client(transport=httpx.MockTransport(handle_request))
    monkeypatch.setattr(script.httpx, "Client", lambda **kwargs: client)
    script.main()
    assert len(requests) == 1


def test_default_model_name_matches_container_and_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    operator = load_isolated_config(monkeypatch, {})
    assert operator.vllm.served_model_name == "glm-5.1-fp8"
    assert_chat_model_matches_server(monkeypatch, operator)


@pytest.mark.parametrize("override", [None, "environment-model:v2"])
def test_operator_model_name_survives_container_defaults(
    monkeypatch: pytest.MonkeyPatch, override: str | None
) -> None:
    read_yaml = config_module._read_yaml

    def read_operator_yaml(path):
        values = read_yaml(path)
        if path.name == "defaults.yaml":
            values["vllm"]["served_model_name"] = "operator/model-alias"
        return values

    monkeypatch.setattr(config_module, "_read_yaml", read_operator_yaml)
    operator = load_isolated_config(
        monkeypatch, {} if override is None else {"VLLM_SERVED_MODEL_NAME": override}
    )
    assert operator.vllm.served_model_name == (override or "operator/model-alias")
    monkeypatch.setattr(config_module, "_read_yaml", read_yaml)
    assert_chat_model_matches_server(monkeypatch, operator)
