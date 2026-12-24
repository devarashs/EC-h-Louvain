"""Where the steps read and write, relative to the working directory."""

import csv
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


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pickle(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(value, f)


def save_json(value, path, indent=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=indent))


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
