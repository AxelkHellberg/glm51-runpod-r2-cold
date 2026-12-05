import os
from unittest.mock import patch

import pytest

from glm51_runpod_r2_cold import config as config_module
from glm51_runpod_r2_cold.config import AppConfig, load_app_config
from glm51_runpod_r2_cold.server import build_vllm_command


def load_isolated_config(monkeypatch: pytest.MonkeyPatch, values: dict[str, str]) -> AppConfig:
    monkeypatch.setattr(config_module, "load_dotenv", lambda *args, **kwargs: None)
    with patch.dict(os.environ, values, clear=True):
        return load_app_config()


def assert_serving_port(config: AppConfig, port: int) -> None:
    assert config.vllm.port == port
    command = build_vllm_command(config)
    assert command[command.index("--port") + 1] == str(port)


def test_default_serving_port_remains_8000(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_isolated_config(monkeypatch, {})
    assert_serving_port(config, 8000)
    assert config.pod_env()["VLLM_PORT"] == "8000"
    assert config.pod_payload()["ports"] == ["8000/http", "22/tcp"]


def test_operator_yaml_port_survives_container_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    read_yaml = config_module._read_yaml

    def read_operator_yaml(path):
        values = read_yaml(path)
        if path.name == "defaults.yaml":
            values["vllm"]["port"] = 9000
            values["runpod"]["ports"] = ["9000/http", "22/tcp"]
        return values

    monkeypatch.setattr(config_module, "_read_yaml", read_operator_yaml)
    operator = load_isolated_config(monkeypatch, {})
    payload = operator.pod_payload()
    assert_serving_port(operator, 9000)
    assert payload["ports"] == ["9000/http", "22/tcp"]
    monkeypatch.setattr(config_module, "_read_yaml", read_yaml)
    container = load_isolated_config(monkeypatch, payload["env"])
    assert_serving_port(container, 9000)


def test_environment_port_overrides_yaml_and_reaches_container(monkeypatch: pytest.MonkeyPatch) -> None:
    operator = load_isolated_config(monkeypatch, {"VLLM_PORT": "9001"})
    assert_serving_port(operator, 9001)
    container = load_isolated_config(monkeypatch, operator.pod_env())
    assert_serving_port(container, 9001)


@pytest.mark.parametrize("value", ["1", "65535"])
def test_accepts_port_range_boundaries(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    assert_serving_port(load_isolated_config(monkeypatch, {"VLLM_PORT": value}), int(value))


@pytest.mark.parametrize("value", ["0", "-1", "65536", "9000.5", "invalid", ""])
def test_rejects_invalid_environment_ports(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    with pytest.raises(ValueError, match="VLLM_PORT must be an integer between 1 and 65535"):
        load_isolated_config(monkeypatch, {"VLLM_PORT": value})


@pytest.mark.parametrize("value", [0, 65536])
def test_rejects_out_of_range_yaml_ports(monkeypatch: pytest.MonkeyPatch, value: int) -> None:
    read_yaml = config_module._read_yaml

    def read_invalid_yaml(path):
        values = read_yaml(path)
        if path.name == "defaults.yaml":
            values["vllm"]["port"] = value
        return values

    monkeypatch.setattr(config_module, "_read_yaml", read_invalid_yaml)
    with pytest.raises(ValueError, match="VLLM_PORT must be an integer between 1 and 65535"):
        load_isolated_config(monkeypatch, {})
