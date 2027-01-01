import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "prompt",
    [
        'Return {"ready": true}',
        "Explain the model's startup path",
        'Keep "quoted text" and backslashes: C:\\models\\weights',
        "First line\nSecond line",
        "Explain cold starts in español",
        "Keep the budget below $5",
        "Explain what $model_name means",
        "",
    ],
    ids=[
        "json", "apostrophe", "backslashes", "multiline",
        "unicode", "currency", "dollar-text", "empty",
    ],
)
def test_live_test_preserves_prompt_text(tmp_path: Path, prompt: str) -> None:
    assert_live_test_prompt(tmp_path, prompt, prompt)


def test_live_test_keeps_default_prompt(tmp_path: Path) -> None:
    assert_live_test_prompt(tmp_path, None, "hello")


@pytest.mark.parametrize(
    "prompt",
    ['Return {"source": "environment"}', "Use $5 for $model_name", "Line one\nLine two"],
)
def test_live_test_uses_environment_prompt(tmp_path: Path, prompt: str) -> None:
    assert_live_test_prompt(tmp_path, None, prompt, from_env=True)


def assert_live_test_prompt(
    tmp_path: Path,
    prompt_argument: str | None,
    expected_prompt: str,
    *,
    from_env: bool = False,
) -> None:
    # Run the real Make target, but replace uv before any application or HTTP
    # client can start. The shim records the exact arguments handed to the CLI.
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    capture = tmp_path / "arguments.json"
    uv = shim_dir / "uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "pathlib.Path(os.environ['PROMPT_CAPTURE']).write_text(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    uv.chmod(0o700)

    make = shutil.which("make")
    assert make is not None, "The Make entrypoint requires make."
    inherited_make = {"PROMPT", "MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES"}
    env = {key: value for key, value in os.environ.items() if key not in inherited_make}
    env.update(PATH=f"{shim_dir}{os.pathsep}{os.environ['PATH']}", PROMPT_CAPTURE=str(capture))
    if from_env:
        env["PROMPT"] = expected_prompt
    command = [make, "--no-print-directory", "live-test"]
    if prompt_argument is not None:
        command.append(f"PROMPT={prompt_argument}")

    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(capture.read_text(encoding="utf-8")) == [
        "run",
        "python",
        "scripts/test_prompt.py",
        "--prompt",
        expected_prompt,
    ]
