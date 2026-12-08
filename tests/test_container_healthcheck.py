import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from glm51_runpod_r2_cold import config as config_module


def run_healthcheck(tmp_path: Path, values: dict[str, str], curl_status: int = 0):
    dockerfile = Path(__file__).resolve().parents[1] / "docker" / "Dockerfile"
    instructions = dockerfile.read_text().replace("\\\n", " ").splitlines()
    healthcheck = next(line for line in instructions if line.startswith("HEALTHCHECK "))
    _, separator, command = healthcheck.partition("CMD ")
    assert separator, "Expected a shell-form Docker healthcheck"

    curl = tmp_path / "curl"
    curl.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$CURL_ARGS"\nexit "$CURL_STATUS"\n')
    curl.chmod(0o700)
    arguments = tmp_path / "curl-arguments"
    env = {
        "PATH": str(tmp_path),
        "CURL_ARGS": str(arguments),
        "CURL_STATUS": str(curl_status),
        **values,
    }
    result = subprocess.run(["/bin/sh", "-c", command], env=env, timeout=5)
    return result.returncode, arguments.read_text().splitlines()


@pytest.mark.parametrize("port", [None, "", "9000"])
def test_healthcheck_uses_runtime_serving_port(tmp_path: Path, port: str | None) -> None:
    values = {} if port is None else {"VLLM_PORT": port}
    status, arguments = run_healthcheck(tmp_path, values)
    assert status == 0
    assert arguments == ["-fsS", f"http://127.0.0.1:{port or '8000'}/health"]


@pytest.mark.parametrize("port", [None, "9000"])
def test_healthcheck_retains_failure_exit_status(tmp_path: Path, port: str | None) -> None:
    values = {} if port is None else {"VLLM_PORT": port}
    status, arguments = run_healthcheck(tmp_path, values, curl_status=7)
    assert status == 1
    assert arguments == ["-fsS", f"http://127.0.0.1:{port or '8000'}/health"]


def test_operator_yaml_port_reaches_healthcheck(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    read_yaml = config_module._read_yaml

    def read_operator_yaml(path):
        values = read_yaml(path)
        if path.name == "defaults.yaml":
            values["vllm"]["port"] = 9001
        return values

    monkeypatch.setattr(config_module, "_read_yaml", read_operator_yaml)
    monkeypatch.setattr(config_module, "load_dotenv", lambda *args, **kwargs: None)
    with patch.dict(os.environ, {}, clear=True):
        operator = config_module.load_app_config()
    status, arguments = run_healthcheck(tmp_path, operator.pod_payload()["env"])
    assert status == 0
    assert arguments == ["-fsS", "http://127.0.0.1:9001/health"]
