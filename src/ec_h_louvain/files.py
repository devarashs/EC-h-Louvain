"""Where the steps read and write, relative to the working directory.

A file that one step makes for the next gets a marker file beside it, which holds
the SHA-256 of the dataset. A step refuses files that were made from another dataset.
"""

import csv
import hashlib
import json
import pickle
from datetime import datetime
from pathlib import Path

DATA = Path("data")
RESULTS = Path("results")

DATASET = DATA / "dataset.txt"
HYPERGRAPH = DATA / "hypergraphs" / "hypergraph.pickle"
TWO_SECTION_GRAPH = DATA / "2-section" / "2_section_graph.pickle"
PARTITIONS = DATA / "partitions"
PLOTS = DATA / "visualizations"

KMEANS_FOLDERS = {
    "node2vec": PARTITIONS / "kmeans",
    "deepwalk": PARTITIONS / "deepwalk_kmeans",
    "hyper2vec": PARTITIONS / "hyper2vec_kmeans",
}


def embeddings_path(method):
    return DATA / "vectors" / method / f"{method}_embeddings.pickle"


class StaleFileError(Exception):
    """A file was made from another dataset than the one in data/dataset.txt."""


def dataset_id():
    return hashlib.sha256(DATASET.read_bytes()).hexdigest()


def marker(path):
    return path.with_name(f"{path.name}.dataset")


def mark(path):
    """Remember which dataset a file was made from."""
    marker(path).write_text(dataset_id())


def check(path):
    if not path.exists():
        raise FileNotFoundError(None, "not found", str(path))
    if not marker(path).exists() or marker(path).read_text() != dataset_id():
        raise StaleFileError(
            f"{path} was not made from the current {DATASET}. Run the step that makes it again."
        )


def load_pickle(path):
    check(path)
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pickle(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(value, f)
    mark(path)


def save_json(value, path, indent=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=indent))


def seed_path(method):
    """The k-means partition that Louvain starts from."""
    return KMEANS_FOLDERS[method] / "partition.json"


def save_seed(partition, method):
    save_json(partition, seed_path(method), indent=None)
    mark(seed_path(method))


def load_seed(method):
    check(seed_path(method))
    return json.loads(seed_path(method).read_text())


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def append_result(name, row):
    """Add a row to a CSV file in results/, with a header if the file is new."""
    path = RESULTS / name
    path.parent.mkdir(exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def date_and_time():
    now = datetime.now()
    return {"date": now.strftime("%Y-%m-%d"), "timestamp": now.strftime("%H:%M:%S")}
