import hashlib

import pytest

import dataset_files

CONTENT = b"1,2\n2,3\n"
SHA256 = hashlib.sha256(CONTENT).hexdigest()


def test_download_is_verified_and_then_served_from_the_cache(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(CONTENT)
    path = dataset_files.fetch("toy", source.as_uri(), SHA256, tmp_path / "cache")
    source.unlink()
    assert dataset_files.fetch("toy", source.as_uri(), SHA256, tmp_path / "cache") == path
    assert path.read_bytes() == CONTENT


def test_damaged_cache_file_is_replaced(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(CONTENT)
    (tmp_path / "toy.txt").write_bytes(b"damaged")
    path = dataset_files.fetch("toy", source.as_uri(), SHA256, tmp_path)
    assert path.read_bytes() == CONTENT


def test_unexpected_content_is_rejected_and_not_cached(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"something else")
    with pytest.raises(dataset_files.DatasetError, match="expected " + SHA256):
        dataset_files.fetch("toy", source.as_uri(), SHA256, tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_failed_download_raises_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_files.time, "sleep", lambda seconds: None)
    missing = (tmp_path / "missing.txt").as_uri()
    with pytest.raises(dataset_files.DatasetError, match="Could not download"):
        dataset_files.fetch("toy", missing, SHA256, tmp_path / "cache")
