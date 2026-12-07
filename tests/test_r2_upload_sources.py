from pathlib import Path
from typing import Callable

import pytest

from glm51_runpod_r2_cold.r2_storage import R2Storage


class RecordingClient:
    def __init__(self, on_upload: Callable[[Path], None] = lambda path: None) -> None:
        self.on_upload = on_upload
        self.objects: dict[str, bytes] = {}
        self.manifests: list[dict] = []

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        path = Path(filename)
        self.objects[key] = path.read_bytes()
        self.on_upload(path)

    def put_object(self, **kwargs: object) -> None:
        self.manifests.append(kwargs)


def mirror(
    root: Path,
    client: RecordingClient,
    *,
    excluded: list[Path] | None = None,
    on_list: Callable[[], None] = lambda: None,
) -> dict:
    storage = object.__new__(R2Storage)
    storage.bucket = "test-bucket"
    storage.client = client

    def list_etags(prefix: str) -> dict[str, str]:
        on_list()
        return {key: "etag" for key in client.objects}

    storage.list_object_etags = list_etags
    return storage.upload_model_tree(root, "model/manifest.json", "model/files", "test/model", excluded or [])


def test_stable_sources_publish_sizes_matching_uploaded_bytes(tmp_path: Path) -> None:
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "part.bin").write_bytes(b"weights")
    (tmp_path / "config.json").write_bytes(b"{}")
    excluded = tmp_path / ".cache"
    excluded.mkdir()
    (excluded / "progress").write_bytes(b"ignored")
    client = RecordingClient()

    manifest = mirror(tmp_path, client, excluded=[excluded])

    assert manifest["file_count"] == 2
    assert manifest["total_size_bytes"] == 9
    assert {item["relative_path"] for item in manifest["files"]} == {"config.json", "weights/part.bin"}
    for item in manifest["files"]:
        assert item["size_bytes"] == len(client.objects[item["object_key"]])
    assert len(client.manifests) == 1


@pytest.mark.parametrize("mutation", ["grow", "same-size", "replace", "remove"])
def test_source_changes_during_upload_do_not_publish_manifest(tmp_path: Path, mutation: str) -> None:
    source = tmp_path / "weights.bin"
    source.write_bytes(b"original")

    def change(path: Path) -> None:
        if mutation == "grow":
            path.write_bytes(b"a different length")
        elif mutation == "same-size":
            path.write_bytes(b"modified")
        elif mutation == "replace":
            replacement = path.with_suffix(".new")
            replacement.write_bytes(b"original")
            replacement.replace(path)
        else:
            path.unlink()

    client = RecordingClient(change)
    with pytest.raises(RuntimeError, match="source.*changed"):
        mirror(tmp_path, client)
    assert client.manifests == []


def test_earlier_source_changes_during_a_later_upload_are_detected(tmp_path: Path) -> None:
    first = tmp_path / "a.bin"
    first.write_bytes(b"first")
    (tmp_path / "b.bin").write_bytes(b"second")

    def change(path: Path) -> None:
        if path.name == "b.bin":
            first.write_bytes(b"changed after its upload")

    client = RecordingClient(change)
    with pytest.raises(RuntimeError, match="source.*changed"):
        mirror(tmp_path, client)
    assert client.manifests == []


def test_new_source_files_during_upload_do_not_publish_partial_inventory(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"first")

    def change(path: Path) -> None:
        (tmp_path / "b.bin").write_bytes(b"new model shard")

    client = RecordingClient(change)
    with pytest.raises(RuntimeError, match="source.*changed"):
        mirror(tmp_path, client)
    assert client.manifests == []


def test_changed_later_source_is_not_uploaded(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"first")
    later = tmp_path / "b.bin"
    later.write_bytes(b"second")

    def change(path: Path) -> None:
        later.write_bytes(b"changed before upload")

    client = RecordingClient(change)
    with pytest.raises(RuntimeError, match="source.*changed"):
        mirror(tmp_path, client)
    assert list(client.objects) == ["model/files/a.bin"]
    assert client.manifests == []


def test_source_changes_while_listing_etags_prevent_manifest_publication(tmp_path: Path) -> None:
    source = tmp_path / "weights.bin"
    source.write_bytes(b"weights")
    client = RecordingClient()
    with pytest.raises(RuntimeError, match="source.*changed"):
        mirror(tmp_path, client, on_list=lambda: source.write_bytes(b"changed during listing"))
    assert client.manifests == []


def test_excluded_cache_changes_do_not_invalidate_model_upload(tmp_path: Path) -> None:
    (tmp_path / "weights.bin").write_bytes(b"weights")
    excluded = tmp_path / ".cache"
    excluded.mkdir()

    def change(path: Path) -> None:
        (excluded / "progress").write_bytes(b"new download metadata")

    client = RecordingClient(change)
    manifest = mirror(tmp_path, client, excluded=[excluded])
    assert manifest["file_count"] == 1
    assert len(client.manifests) == 1
