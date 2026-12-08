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


def assert_serving_shape(config: AppConfig, gpu_count: int, tensor_parallel_size: int) -> None:
    assert config.runpod.gpu_count == gpu_count
    assert config.vllm.tensor_parallel_size == tensor_parallel_size
    command = build_vllm_command(config)
    assert command[command.index("--tensor-parallel-size") + 1] == str(tensor_parallel_size)


def test_default_serving_shape_remains_eight_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_isolated_config(monkeypatch, {})
    assert_serving_shape(config, 8, 8)
    assert config.pod_env()["RUNPOD_GPU_COUNT"] == "8"
    assert config.pod_env()["VLLM_TENSOR_PARALLEL_SIZE"] == "8"


def test_explicit_tensor_parallel_override_reaches_container_config(monkeypatch: pytest.MonkeyPatch) -> None:
    local = load_isolated_config(
        monkeypatch, {"RUNPOD_GPU_COUNT": "4", "VLLM_TENSOR_PARALLEL_SIZE": "2"}
    )
    payload = local.pod_payload()
    assert payload["gpuCount"] == 4
    remote = load_isolated_config(monkeypatch, payload["env"])
    assert_serving_shape(local, 4, 2)
    assert_serving_shape(remote, 4, 2)


def test_yaml_serving_shape_survives_container_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    read_yaml = config_module._read_yaml

    def read_operator_yaml(path):
        values = read_yaml(path)
        if path.name == "defaults.yaml":
            values["runpod"]["gpu_count"] = 4
            values["vllm"]["tensor_parallel_size"] = 4
        return values

    monkeypatch.setattr(config_module, "_read_yaml", read_operator_yaml)
    local = load_isolated_config(monkeypatch, {})
    assert_serving_shape(local, 4, 4)
    monkeypatch.setattr(config_module, "_read_yaml", read_yaml)
    remote = load_isolated_config(monkeypatch, local.pod_payload()["env"])
    assert_serving_shape(remote, 4, 4)


@pytest.mark.parametrize("value", ["0", "-1", "-8"])
def test_rejects_nonpositive_tensor_parallel_sizes(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    with pytest.raises(ValueError, match="VLLM_TENSOR_PARALLEL_SIZE must be a positive integer"):
        load_isolated_config(monkeypatch, {"VLLM_TENSOR_PARALLEL_SIZE": value})


@pytest.mark.parametrize(
    "values",
    [
        {"RUNPOD_GPU_COUNT": "4"},
        {"RUNPOD_GPU_COUNT": "4", "VLLM_TENSOR_PARALLEL_SIZE": "8"},
    ],
)
def test_rejects_more_tensor_workers_than_allocated_gpus(
    monkeypatch: pytest.MonkeyPatch, values: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match="VLLM_TENSOR_PARALLEL_SIZE cannot exceed RUNPOD_GPU_COUNT"):
        load_isolated_config(monkeypatch, values)
