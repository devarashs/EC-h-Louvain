import hashlib
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ec_h_louvain import datasets

CONTENT = b"1,2\n2,3\n"
SHA256 = hashlib.sha256(CONTENT).hexdigest()


def test_download_is_verified_and_then_served_from_the_cache(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(CONTENT)
    path = datasets.fetch("toy", source.as_uri(), SHA256, tmp_path / "cache")
    source.unlink()
    assert datasets.fetch("toy", source.as_uri(), SHA256, tmp_path / "cache") == path
    assert path.read_bytes() == CONTENT


def test_damaged_cache_file_is_replaced(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(CONTENT)
    (tmp_path / "toy.txt").write_bytes(b"damaged")
    path = datasets.fetch("toy", source.as_uri(), SHA256, tmp_path)
    assert path.read_bytes() == CONTENT


def test_unexpected_content_is_rejected_and_not_cached(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"something else")
    with pytest.raises(datasets.DatasetError, match="expected " + SHA256):
        datasets.fetch("toy", source.as_uri(), SHA256, tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_failed_download_raises_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets.time, "sleep", lambda seconds: None)
    missing = (tmp_path / "missing.txt").as_uri()
    with pytest.raises(datasets.DatasetError, match="Could not download"):
        datasets.fetch("toy", missing, SHA256, tmp_path / "cache")


def test_install_does_not_overwrite_another_dataset(tmp_path):
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_bytes(CONTENT)
    second.write_bytes(b"3,4\n")
    output = tmp_path / "data" / "dataset.txt"
    datasets.install(first, output)
    datasets.install(first, output)
    with pytest.raises(datasets.DatasetError, match="holds another dataset"):
        datasets.install(second, output)
    assert output.read_bytes() == CONTENT


@pytest.fixture
def interrupted_server(monkeypatch):
    """A server that closes the connection halfway through the first `failures` replies."""
    monkeypatch.setattr(datasets.time, "sleep", lambda seconds: None)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.requests += 1
            interrupt = self.server.requests <= self.server.failures
            self.send_response(200)
            self.send_header("Content-Length", str(len(CONTENT)))
            self.end_headers()
            self.wfile.write(CONTENT[:3] if interrupt else CONTENT)

        def log_message(self, *arguments):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.requests = 0
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        yield server
        server.shutdown()
        thread.join()


def test_interrupted_download_is_retried(tmp_path, interrupted_server):
    interrupted_server.failures = 2
    url = f"http://127.0.0.1:{interrupted_server.server_port}/toy.txt"
    path = datasets.fetch("toy", url, SHA256, tmp_path)
    assert path.read_bytes() == CONTENT
    assert interrupted_server.requests == 3


def test_download_that_is_always_interrupted_raises_a_clear_error(tmp_path, interrupted_server):
    interrupted_server.failures = 100
    url = f"http://127.0.0.1:{interrupted_server.server_port}/toy.txt"
    with pytest.raises(datasets.DatasetError, match="Could not download"):
        datasets.fetch("toy", url, SHA256, tmp_path)
    assert interrupted_server.requests == datasets.ATTEMPTS
