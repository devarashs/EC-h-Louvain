"""Pin what every pipeline step does today, on small fixed inputs.

This includes known bugs: a change here should be a decision, not a surprise.
To accept a change, run the tests with UPDATE_SNAPSHOTS=1 and review the diff.
"""

import csv
import json
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent / "behaviour"
SRC = Path(__file__).resolve().parents[1] / "src"
SNAPSHOTS = HERE / "snapshots"

HYPERGRAPH = "scripts.hypergraph.generate_hypergraph"
TWO_SECTION = "scripts.hypergraph.generate_2_section_graph"
STEPS = {
    "embed-node2vec": "scripts.vector.create_Node2Vec_embeddings",
    "embed-deepwalk": "scripts.vector.create_deepwalk_embeddings",
    "embed-hyper2vec": "scripts.vector.create_hyper2vec_embeddings",
    "kmeans-node2vec": "scripts.partition.node2vec_kmeans_partition",
    "kmeans-deepwalk": "scripts.partition.deepwalk_kmeans_partition",
    "kmeans-hyper2vec": "scripts.partition.hyper2vec_kmeans_partition",
    "ec-louvain-node2vec": "scripts.community-detection.run-ec-louvain_node2vec",
    "ec-louvain-deepwalk": "scripts.community-detection.run-ec-louvain_deepwalk",
    "ec-louvain-hyper2vec": "scripts.community-detection.run-ec-louvain_hyper2vec",
    "louvain": "scripts.community-detection.run-louvain",
    "louvain-label-node2vec": "scripts.community-detection.run-louvain_node2vec",
    "louvain-label-deepwalk": "scripts.community-detection.run-louvain_deepwalk",
    "h-louvain": "scripts.community-detection.run-h-louvain",
}
KMEANS_DIRS = {"node2vec": "kmeans", "deepwalk": "deepwalk_kmeans", "hyper2vec": "hyper2vec_kmeans"}
TIMESTAMP = re.compile(r"\d{8}_\d{6}")
VOLATILE = {"clustering_time", "total_runtime", "date", "timestamp"}


def write_dataset(path):
    """Four groups of ten nodes, noise between them, and a node listed twice."""
    rng = random.Random(1)
    hyperedges = [
        rng.sample(range(first, first + 10), rng.choice([2, 3, 4]))
        for first in (1, 11, 21, 31)
        for _ in range(12)
    ]
    hyperedges += [rng.sample(range(1, 41), 2) for _ in range(25)] + [[5, 7, 5]]
    path.write_text("".join(",".join(map(str, h)) + "\n" for h in hyperedges))


def write_embeddings(data):
    """The same four groups as well separated points, in a shuffled node order."""
    nodes = list(range(1, 41))
    random.Random(2).shuffle(nodes)
    rng = random.Random(3)
    embeddings = {
        str(node): np.array(
            [
                round(5 * ((node - 1) // 10 == axis) + rng.uniform(-1, 1), 3)
                for axis in range(4)
            ],
            dtype=np.float32,
        )
        for node in nodes
    }
    for method in KMEANS_DIRS:
        folder = data / "vectors" / method
        folder.mkdir(parents=True)
        (folder / f"{method}_embeddings.pickle").write_bytes(pickle.dumps(embeddings))


def write_seeds(data):
    """k-means output, with leftovers from a dataset that shares half of the nodes."""
    nodes = list(range(1, 41))
    random.Random(2).shuffle(nodes)
    labels = [(node - 1) // 10 for node in nodes]
    own = {str(node): label for node, label in zip(nodes, labels)}
    foreign = {str(node): node % 3 + 1 for node in range(21, 61)}
    for method in ("node2vec", "deepwalk"):
        folder = data / "partitions" / KMEANS_DIRS[method]
        folder.mkdir(parents=True)
        (folder / "partition.json").write_text(json.dumps(own))
        (folder / "other_partition.json").write_text(json.dumps(foreign))
        (folder / "cluster_summary.json").write_text('{"num_clusters": 4}')
        np.save(folder / "cluster_labels.npy", np.array(labels, dtype=np.int32))
    folder = data / "partitions" / KMEANS_DIRS["hyper2vec"]
    folder.mkdir(parents=True)
    for timestamp, partition in (("20250101_000000", foreign), ("20250102_000000", own)):
        (folder / f"hyper2vec_kmeans_partition_{timestamp}.json").write_text(json.dumps(partition))
        (folder / f"hyper2vec_kmeans_metadata_{timestamp}.json").write_text('{"num_clusters": 4}')


def run_step(src, module):
    environment = os.environ | {"PYTHONHASHSEED": "0", "MPLBACKEND": "Agg", "PYTHONUTF8": "1"}
    run = subprocess.run(
        [sys.executable, str(HERE / "run_step.py"), *module.split()],
        cwd=src,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        timeout=300,
    )
    assert run.returncode == 0, run.stdout[-3000:]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """A copy of src in which the steps shared by all methods have run."""
    src = tmp_path_factory.mktemp("prepared") / "src"
    ignored = shutil.ignore_patterns("data", "results", "h-louvain", "__pycache__")
    shutil.copytree(SRC, src, ignore=ignored)
    (src / "data").mkdir()
    write_dataset(src / "data" / "dataset.txt")
    run_step(src, HYPERGRAPH)
    run_step(src, TWO_SECTION)
    return src


def canonical(partition):
    """Number the communities by first appearance: k-means may name them in any order."""
    names = {}
    return {node: names.setdefault(label, len(names)) for node, label in partition.items()}


def files_below(src):
    return {
        path.relative_to(src).as_posix(): path
        for path in src.rglob("*")
        if path.is_file() and path.suffix not in {".py", ".ps1", ".md", ".pyc"}
    }


def describe(src, before):
    """Everything a step wrote, without times and timestamps."""
    # Seeds are used in the order of the files in a folder, which depends on the
    # platform.
    calls = json.loads((src / "calls.json").read_text())
    if all(call["call"] == "best_partition" for call in calls):
        calls.sort(key=lambda call: json.dumps(call["start"]))
    result = {"calls": calls}
    new = {name: path for name, path in files_below(src).items() if name not in before}
    new.pop("calls.json", None)
    result["files"] = sorted({TIMESTAMP.sub("TIMESTAMP", name) for name in new})
    for name, path in sorted(new.items()):
        key = TIMESTAMP.sub("TIMESTAMP", name)
        if path.suffix == ".csv":
            header, *rows = csv.reader(path.read_text().splitlines())
            kept = [i for i, column in enumerate(header) if column not in VOLATILE]
            # Rows follow the same order as the calls above.
            result[key] = [[header[i] for i in kept]] + sorted(
                [TIMESTAMP.sub("TIMESTAMP", row[i]) for i in kept] for row in rows
            )
        elif path.suffix == ".npy":
            labels = np.load(path).tolist()
            result[key] = list(canonical(dict(enumerate(labels))).values())
        elif path.suffix == ".json" and "kmeans/" in name:
            content = json.loads(path.read_text())
            sizes = content.get("cluster_sizes")
            if sizes:
                content["cluster_sizes"] = sorted(sizes.values())
            result[key] = canonical(content) if "partition" in path.name else content
        elif path.suffix == ".json" and "hyper2vec_result" not in name:
            result[key] = json.loads(path.read_text())
        elif path.suffix == ".pickle" and "vectors/" in name:
            result[key] = list(pickle.loads(path.read_bytes()))
    return result


def check(name, actual):
    path = SNAPSHOTS / f"{name}.json"
    if os.environ.get("UPDATE_SNAPSHOTS"):
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(actual, indent=1) + "\n", newline="\n")
    assert_same(json.loads(json.dumps(actual)), json.loads(path.read_text()), name)


def assert_same(actual, expected, where):
    """Compare exactly, except for rounding in numbers and numbers in text."""
    if isinstance(expected, dict):
        assert list(actual) == list(expected), where
        for key in expected:
            assert_same(actual[key], expected[key], f"{where}: {key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), where
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_same(a, e, f"{where}[{i}]")
    elif actual != expected:
        try:
            assert float(actual) == pytest.approx(float(expected), rel=1e-6, abs=1e-12), where
        except (TypeError, ValueError):
            assert actual == expected, where


def test_hypergraph_and_two_section_graph(prepared):
    incidence = pickle.loads((prepared / "data/hypergraphs/hypergraph.pickle").read_bytes())
    graph = pickle.loads((prepared / "data/2-section/2_section_graph.pickle").read_bytes())
    check(
        "hypergraph",
        {
            "files": sorted(set(files_below(prepared)) - {"calls.json", "data/dataset.txt"}),
            "hypergraph": {edge: list(nodes) for edge, nodes in incidence.items()},
            "nodes": list(graph.nodes),
            "edges": list(graph.edges(data=True)),
        },
    )


@pytest.mark.parametrize("step", STEPS)
def test_step(step, prepared, tmp_path):
    src = tmp_path / "src"
    shutil.copytree(prepared, src)
    if step.startswith("kmeans"):
        write_embeddings(src / "data")
    elif step.startswith("ec-louvain"):
        write_seeds(src / "data")
    elif step == "h-louvain":
        (src / "h-louvain").mkdir()
        shutil.copy(HERE / "fake_h_louvain.py", src / "h-louvain" / "h_louvain.py")
    before = set(files_below(src))
    run_step(src, STEPS[step])
    check(step, describe(src, before))
