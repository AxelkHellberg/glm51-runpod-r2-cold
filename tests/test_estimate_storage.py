import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def estimate_storage(monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "estimate_storage.py"
    spec = importlib.util.spec_from_file_location("estimate_storage", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module, "load_app_config", lambda: SimpleNamespace(hf_token=None, model_id="example/model")
    )
    return module


def set_files(monkeypatch, module, files):
    class FakeApi:
        def __init__(self, *, token):
            assert token is None

        def model_info(self, model_id, *, files_metadata):
            assert model_id == "example/model"
            assert files_metadata is True
            return SimpleNamespace(siblings=files)

    monkeypatch.setattr(module, "HfApi", FakeApi)


@pytest.mark.parametrize("size", [None, -1, 1.5, "1024", True])
def test_estimate_rejects_unknown_or_invalid_file_size(estimate_storage, monkeypatch, capsys, size):
    set_files(monkeypatch, estimate_storage, [SimpleNamespace(rfilename="weights.safetensors", size=size)])
    with pytest.raises(SystemExit, match="weights.safetensors"):
        estimate_storage.main()
    assert capsys.readouterr().out == ""


def test_estimate_rejects_missing_size_after_known_files(estimate_storage, monkeypatch, capsys):
    set_files(monkeypatch, estimate_storage, [
        SimpleNamespace(rfilename="config.json", size=1024),
        SimpleNamespace(rfilename="weights.safetensors"),
    ])
    with pytest.raises(SystemExit, match="weights.safetensors"):
        estimate_storage.main()
    assert capsys.readouterr().out == ""


def test_estimate_preserves_known_zero_sizes_and_exact_totals(estimate_storage, monkeypatch, capsys):
    set_files(monkeypatch, estimate_storage, [
        SimpleNamespace(rfilename="empty.txt", size=0),
        SimpleNamespace(rfilename="first.safetensors", size=1024**3),
        SimpleNamespace(rfilename="second.safetensors", size=1024**3),
    ])
    estimate_storage.main()
    report = json.loads(capsys.readouterr().out)
    assert report["file_count"] == 3
    assert report["total_size_bytes"] == 2 * 1024**3
    assert report["total_size_gib"] == 2.0
    assert report["estimated_r2_storage_usd_per_month_at_0_015_per_gib"] == 0.03
