import os
from unittest.mock import patch

import pytest

from glm51_runpod_r2_cold.config import AppConfig, load_app_config


def load_isolated_config(monkeypatch: pytest.MonkeyPatch, values: dict[str, str]) -> AppConfig:
    monkeypatch.setattr("glm51_runpod_r2_cold.config.load_dotenv", lambda *args, **kwargs: None)
    with patch.dict(os.environ, values, clear=True):
        return load_app_config()


@pytest.mark.parametrize("value", ["0", "-1", "-8"])
def test_rejects_nonpositive_gpu_counts(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    with pytest.raises(ValueError, match="RUNPOD_GPU_COUNT must be a positive integer"):
        load_isolated_config(monkeypatch, {"RUNPOD_GPU_COUNT": value})


def test_default_gpu_count_remains_eight(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_isolated_config(monkeypatch, {})
    assert config.runpod.gpu_count == 8
    assert config.pod_payload()["gpuCount"] == 8


@pytest.mark.parametrize("value", ["1", "4", "8"])
def test_preserves_positive_gpu_count_overrides(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    config = load_isolated_config(
        monkeypatch, {"RUNPOD_GPU_COUNT": value, "VLLM_TENSOR_PARALLEL_SIZE": value}
    )
    assert config.runpod.gpu_count == int(value)
    assert config.pod_payload()["gpuCount"] == int(value)
