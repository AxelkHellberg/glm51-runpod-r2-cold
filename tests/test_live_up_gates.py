from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

# Dispatch the real creation command with offline clients, and record whether
# make proceeds to its waiter. All state writes stay in the temporary event log.
UV_SHIM = r'''
import importlib.util
import json
import os
import sys
from pathlib import Path

root = Path(os.environ["LIVE_UP_TEST_ROOT"])
sys.path[:0] = [str(root / "src"), str(root / "tests")]
from test_config_and_server import make_config

def record(event):
    with open(os.environ["LIVE_UP_TEST_EVENTS"], "a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")

args = sys.argv[1:]
if args[:3] == ["run", "python", "scripts/wait_for_pod.py"]:
    record("waiter")
    raise SystemExit(0)
if args[:3] != ["run", "python", "scripts/create_runpod_pod.py"]:
    raise AssertionError(f"Unexpected command: {args!r}")

spec = importlib.util.spec_from_file_location(
    "create_runpod_pod", root / "scripts" / "create_runpod_pod.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
config = make_config()
config.live_deploy = True
case = os.environ["LIVE_UP_TEST_CASE"]
if case == "missing-image":
    config.runpod.image_name = None
elif case == "missing-key":
    config.runpod.api_key = None
elif case == "live-disabled":
    config.live_deploy = False
module.load_app_config = lambda: config
class FakeR2:
    def __init__(self, *args, **kwargs):
        record("r2-open")
    def object_exists(self, key):
        record("r2-manifest")
        if case != "plan":
            raise RuntimeError("R2 is unavailable before the operator gate")
        return False
module.R2Storage = FakeR2
module.read_live_action_ack = lambda: None
module.write_live_action_ack = lambda ack: record("write-ack")
module.write_active_pod_state = lambda state: record("write-pod-state")
module.write_endpoint_state = lambda state: record("write-endpoint-state")

def pod(status="RUNNING"):
    return {
        "id": "offline-pod",
        "name": config.runpod.pod_name_prefix + "-existing",
        "desiredStatus": status,
    }

class FakeRunpod:
    def __init__(self, *args, **kwargs):
        record("api-open")
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def list_pods(self):
        record("list-pods")
        if case == "acknowledged-reuse":
            return [pod()]
        if case == "acknowledged-restart":
            return [pod("EXITED")]
        return []
    def create_pod(self, payload):
        record("create-pod")
        return pod()
    def start_pod(self, pod_id):
        record("start-pod")
        return pod()

module.RunpodAPI = FakeRunpod
sys.argv = ["create_runpod_pod.py", *args[3:]]
module.main()
'''


def run_operator_command(tmp_path: Path, case: str, *, plan: bool = False) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    shim = tmp_path / "uv"
    shim.write_text(f"#!{sys.executable}\n" + UV_SHIM, encoding="utf-8")
    shim.chmod(0o700)
    events = tmp_path / "events.jsonl"
    events.write_text("", encoding="utf-8")
    env = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "LIVE_UP_TEST_ROOT": str(ROOT),
        "LIVE_UP_TEST_EVENTS": str(events),
        "LIVE_UP_TEST_CASE": case,
    }
    ack = "DONE" if case.startswith("acknowledged-") else ""
    result = subprocess.run(
        ([str(shim), "run", "python", "scripts/create_runpod_pod.py", "--plan"]
         if plan else ["make", "live-up", f"LIVE_ACTION_ACK={ack}"]),
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
    )
    return result, [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(
    "case,message",
    [
        ("missing-image", "MANUAL STEP REQUIRED"),
        ("missing-key", "Missing required live values: RUNPOD_API_KEY"),
        ("live-disabled", "LIVE_DEPLOY must be set to 1"),
        ("unacknowledged", "LIVE ACTION READY"),
    ],
)
def test_live_up_stops_before_waiting_when_manual_action_is_needed(
    tmp_path: Path, case: str, message: str
) -> None:
    result, events = run_operator_command(tmp_path, case)

    assert message in result.stdout + result.stderr
    assert result.returncode != 0
    assert events == []


@pytest.mark.parametrize(
    "case,action",
    [
        ("acknowledged-create", "create-pod"),
        ("acknowledged-reuse", None),
        ("acknowledged-restart", "start-pod"),
    ],
)
def test_live_up_waits_after_successful_creation_or_reuse(
    tmp_path: Path, case: str, action: str | None
) -> None:
    result, events = run_operator_command(tmp_path, case)

    assert result.returncode == 0, result.stderr
    expected = ["write-ack", "api-open", "list-pods"]
    if action:
        expected.append(action)
    expected.extend(["write-pod-state", "write-endpoint-state", "waiter"])
    assert events == expected


def test_plan_retains_the_explicit_r2_manifest_probe(tmp_path: Path) -> None:
    result, events = run_operator_command(tmp_path, "plan", plan=True)

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["manifest_exists_in_r2"] is False
    assert events == ["r2-open", "r2-manifest"]
