from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier, Lock

import pytest

from glm51_runpod_r2_cold.state import _write_json


def test_overlapping_writers_use_independent_temporary_files(tmp_path, monkeypatch):
    target = tmp_path / "active-pod.json"
    original_payload = {"pod_id": "previous"}
    _write_json(target, original_payload)
    payloads = [{"pod_id": "first"}, {"pod_id": "second", "name": "Café"}]
    both_ready = Barrier(2, timeout=5)
    paths_lock = Lock()
    temporary_paths = []
    original_replace = Path.replace

    def replace_after_both_writes(source, destination):
        if destination == target:
            with paths_lock:
                temporary_paths.append(source)
            # A completed temporary write must leave the previous JSON visible.
            assert json.loads(target.read_text(encoding="utf-8")) == original_payload
            both_ready.wait()
        return original_replace(source, destination)

    monkeypatch.setattr(Path, "replace", replace_after_both_writes)
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = [workers.submit(_write_json, target, payload) for payload in payloads]
        for result in results:
            result.result(timeout=10)

    assert len(set(temporary_paths)) == 2
    assert all(path.parent == target.parent for path in temporary_paths)
    assert json.loads(target.read_text(encoding="utf-8")) in payloads
    assert list(tmp_path.iterdir()) == [target]


def test_failed_replacement_preserves_previous_state_and_cleans_temporary_file(tmp_path, monkeypatch):
    target = tmp_path / "endpoint.json"
    previous = {"base_url": "https://previous.invalid"}
    _write_json(target, previous)

    def fail_replace(source, destination):
        assert destination == target
        raise OSError("replacement failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        _write_json(target, {"base_url": "https://next.invalid"})

    assert json.loads(target.read_text(encoding="utf-8")) == previous
    assert list(tmp_path.iterdir()) == [target]


def test_unserializable_payload_preserves_previous_state_and_leaves_no_temporary_file(tmp_path):
    target = tmp_path / "active-pod.json"
    previous = {"pod_id": "previous"}
    _write_json(target, previous)

    with pytest.raises(TypeError):
        _write_json(target, {"invalid": object()})

    assert json.loads(target.read_text(encoding="utf-8")) == previous
    assert list(tmp_path.iterdir()) == [target]


def test_json_state_creates_parent_and_round_trips_unicode(tmp_path):
    target = tmp_path / "nested" / "endpoint.json"
    payload = {"name": "Café 日本語", "pod_id": "example"}

    _write_json(target, payload)

    contents = target.read_text(encoding="utf-8")
    assert json.loads(contents) == payload
    assert contents == json.dumps(payload, indent=2, sort_keys=True) + "\n"
    assert list(target.parent.iterdir()) == [target]
