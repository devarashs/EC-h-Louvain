"""Download the datasets that the golden tests need.

They are not part of this repository: the school contact datasets are licensed
for non-commercial use only (see archive/2025-07-06/README.md). Files are kept in
.cache/datasets, which git ignores, and are checked against a SHA-256 on each use.
"""

import functools
import hashlib
import time
import urllib.request
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / ".cache" / "datasets"
ATTEMPTS = 3


class DatasetError(Exception):
    """A dataset could not be downloaded, or is not the expected file."""


def _download(url):
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read()
        except OSError as error:
            if attempt == ATTEMPTS:
                raise DatasetError(
                    f"Could not download {url} after {ATTEMPTS} attempts: {error}. "
                    "The golden tests need this file, so check the network "
                    "connection and run them again."
                ) from error
            time.sleep(attempt)


def fetch(name, url, sha256, cache=CACHE):
    """Return the path of a verified local copy, downloading it if needed."""
    path = cache / f"{name}.txt"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return path
    content = _download(url)
    actual = hashlib.sha256(content).hexdigest()
    if actual != sha256:
        raise DatasetError(f"{url} has SHA-256 {actual}, expected {sha256}.")
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


@functools.cache
def _fetch_once(name, url, sha256):
    # functools.cache does not remember exceptions. Return them instead, so that
    # a missing connection is reported by every test without retrying each time.
    try:
        return fetch(name, url, sha256)
    except DatasetError as error:
        return error


def dataset_path(name, datasets):
    """`datasets` is the "datasets" part of the archive's manifest."""
    entry = datasets["files"][name]
    result = _fetch_once(name, datasets["base_url"] + entry["file"], entry["sha256"])
    if isinstance(result, DatasetError):
        raise result
    return result
