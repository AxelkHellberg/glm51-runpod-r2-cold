from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "state_case", ["absent", "removable", "unlink-error", "rmdir-error", "symlink-error"]
)
def test_cleanup_make_target_reports_local_state_failures(tmp_path: Path, state_case: str) -> None:
    state_dir = tmp_path / ".state"
    if state_case != "absent":
        if state_case == "symlink-error":
            target = tmp_path / "linked-state"
            target.mkdir()
            state_dir.symlink_to(target, target_is_directory=True)
        else:
            state_dir.mkdir()
        (state_dir / "active_pod.json").write_text('{"pod_id": "offline-pod"}\n')
        (state_dir / "live_endpoint.json").write_text('{"base_url": "offline"}\n')
        (state_dir / "live_action_ack.txt").write_text("DONE\n")
        if state_case != "rmdir-error":
            (state_dir / "residual.json").write_text('{"diagnostic": true}\n')

    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    uv = shim_dir / "uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        + textwrap.dedent(
            """
            import json
            import os
            from pathlib import Path
            import runpy
            import sys

            assert sys.argv[1:] == [
                "run", "python", "scripts/cleanup_project_resources.py",
                "--confirm", "glm51-runpod-r2-cold",
            ]

            from glm51_runpod_r2_cold import config, paths, r2_storage, runpod_api

            state_dir = Path(os.environ["GLM_TEST_STATE_DIR"])
            paths.STATE_DIR = state_dir
            config.STATE_DIR = state_dir
            config.load_dotenv = lambda *args, **kwargs: False
            calls = []

            class FakeRunpod:
                def __init__(self, *args, **kwargs):
                    calls.append("constructed")

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    Path(os.environ["GLM_TEST_PROVIDER_LOG"]).write_text(json.dumps(calls))

                def list_pods(self):
                    calls.append("listed")
                    return []

            class ForbiddenR2:
                def __init__(self, *args, **kwargs):
                    raise AssertionError("No storage provider should be called")

            runpod_api.RunpodAPI = FakeRunpod
            r2_storage.R2Storage = ForbiddenR2
            original_unlink = os.unlink
            original_rmdir = os.rmdir
            state_case = os.environ["GLM_TEST_STATE_CASE"]

            def unlink(path, *args, **kwargs):
                if state_case == "unlink-error" and path == "residual.json" and kwargs.get("dir_fd") is not None:
                    raise PermissionError("offline local unlink denied")
                return original_unlink(path, *args, **kwargs)

            def rmdir(path, *args, **kwargs):
                if state_case == "rmdir-error" and Path(path) == state_dir:
                    raise PermissionError("offline local rmdir denied")
                return original_rmdir(path, *args, **kwargs)

            os.unlink = unlink
            os.rmdir = rmdir
            sys.argv = ["scripts/cleanup_project_resources.py", *sys.argv[4:]]
            runpy.run_path("scripts/cleanup_project_resources.py", run_name="__main__")
            """
        ),
        encoding="utf-8",
    )
    uv.chmod(0o755)
    provider_log = tmp_path / "provider.json"
    env = dict(
        os.environ,
        PATH=f"{shim_dir}{os.pathsep}{os.environ['PATH']}",
        GLM_TEST_STATE_DIR=str(state_dir),
        GLM_TEST_STATE_CASE=state_case,
        GLM_TEST_PROVIDER_LOG=str(provider_log),
        RUNPOD_API_KEY="offline-test",
        RUNPOD_POD_NAME="offline-project",
        RUNPOD_CLOUD_TYPE="COMMUNITY",
        RUNPOD_GPU_COUNT="8",
        MODEL_ID="zai-org/GLM-5.1-FP8",
        R2_ACCOUNT_ID="",
        R2_BUCKET="",
        R2_ACCESS_KEY_ID="",
        R2_SECRET_ACCESS_KEY="",
    )
    result = subprocess.run(
        ["make", "nuke-project", "CONFIRM=glm51-runpod-r2-cold"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )

    assert json.loads(provider_log.read_text()) == ["constructed", "listed"]
    if state_case.endswith("-error"):
        assert result.returncode != 0, result.stdout
        if state_case == "symlink-error":
            assert "Cannot call rmtree on a symbolic link" in result.stderr
        else:
            assert f"offline local {state_case.removesuffix('-error')} denied" in result.stderr
        assert "Deleted 0 Pod(s)" not in result.stdout
        assert state_dir.exists()
        if state_case in {"unlink-error", "symlink-error"}:
            assert (state_dir / "residual.json").read_text() == '{"diagnostic": true}\n'
    else:
        assert result.returncode == 0, result.stderr
        assert "Deleted 0 Pod(s) and 0 R2 object(s)" in result.stdout
        assert not state_dir.exists()
