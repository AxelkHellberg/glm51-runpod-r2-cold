import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("explicit_value", [None, "0", "1"])
def test_bootstrap_sets_transfer_default_before_huggingface_import(
    tmp_path: Path, explicit_value: str | None
) -> None:
    # Hugging Face reads this setting once at import time. A fresh interpreter
    # exercises the real import order rather than reusing pytest's module cache.
    environment = {key: value for key, value in os.environ.items() if not key.startswith("HF_")}
    environment.update({"HF_HOME": str(tmp_path / "hf-home"), "HF_HUB_OFFLINE": "1"})
    if explicit_value is not None:
        environment["HF_HUB_DISABLE_XET"] = explicit_value

    script = """
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from glm51_runpod_r2_cold.bootstrap import _download_from_huggingface

config = SimpleNamespace(
    model_root=Path(sys.argv[1]),
    model_id="maintenance-regression/uncached-model",
    hf_token=None,
)
try:
    _download_from_huggingface(config)
except Exception as exc:
    error = type(exc).__name__
else:
    raise AssertionError("An empty offline cache must not contain a model snapshot")

from huggingface_hub import constants

print(json.dumps({
    "environment_value": os.environ["HF_HUB_DISABLE_XET"],
    "effective_value": constants.HF_HUB_DISABLE_XET,
    "error": error,
}))
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, str(tmp_path / "model")],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    result = json.loads(completed.stdout)
    expected_value = explicit_value if explicit_value is not None else "1"
    assert result["error"] == "LocalEntryNotFoundError"
    assert result["environment_value"] == expected_value
    assert result["effective_value"] is (expected_value == "1")
