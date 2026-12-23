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
SNAPSHOTS = HERE / "snapshots"

STEPS = [
    *(
        f"{step}-{method}"
        for step in ("embed", "kmeans", "ec-louvain")
        for method in ("node2vec", "deepwalk", "hyper2vec")
    ),
    "louvain",
    "h-louvain",
]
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


def run_step(folder, *arguments):
    environment = os.environ | {"PYTHONHASHSEED": "0", "MPLBACKEND": "Agg", "PYTHONUTF8": "1"}
    run = subprocess.run(
        [sys.executable, str(HERE / "run_step.py"), "ec_h_louvain", *arguments],
        cwd=folder,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        timeout=300,
    )
    assert run.returncode == 0, run.stdout[-3000:]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """A folder in which the steps shared by all methods have run."""
    folder = tmp_path_factory.mktemp("prepared")
    (folder / "data").mkdir()
    write_dataset(folder / "data" / "dataset.txt")
    run_step(folder, "hypergraph")
    run_step(folder, "two-section")
    return folder


def canonical(partition):
    """Number the communities by first appearance: k-means may name them in any order."""
    names = {}
    return {node: names.setdefault(label, len(names)) for node, label in partition.items()}


def files_below(folder):
    return {
        path.relative_to(folder).as_posix(): path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix not in {".py", ".pyc"}
    }


def describe(folder, before):
    """Everything a step wrote, without times and timestamps."""
    # Seeds are used in the order of the files in a folder, which depends on the
    # platform.
    calls = json.loads((folder / "calls.json").read_text())
    if all(call["call"] == "best_partition" for call in calls):
        calls.sort(key=lambda call: json.dumps(call["start"]))
    result = {"calls": calls}
    new = {name: path for name, path in files_below(folder).items() if name not in before}
    new.pop("calls.json", None)
    result["files"] = sorted(TIMESTAMP.sub("TIMESTAMP", name) for name in new)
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
        lines = [f"{json.dumps(key)}: {json.dumps(value)}" for key, value in actual.items()]
        path.write_text("{\n" + ",\n".join(lines) + "\n}\n", newline="\n")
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
    folder = tmp_path / "src"
    shutil.copytree(prepared, folder)
    if step.startswith("kmeans"):
        write_embeddings(folder / "data")
    elif step.startswith("ec-louvain"):
        write_seeds(folder / "data")
    elif step == "h-louvain":
        (folder / "h-louvain").mkdir()
        shutil.copy(HERE / "fake_h_louvain.py", folder / "h-louvain" / "h_louvain.py")
    before = set(files_below(folder))
    # For example: ec-louvain-node2vec runs `ec-louvain node2vec`.
    command, _, method = step.rpartition("-")
    run_step(folder, *([command, method] if method != "louvain" else [step]))
    check(step, describe(folder, before))


def test_every_seed_keeps_its_own_files(prepared, tmp_path):
    """Several runs can finish within the same second."""
    folder = tmp_path / "run"
    shutil.copytree(prepared, folder)
    seeds = folder / "data" / "partitions" / KMEANS_DIRS["hyper2vec"]
    seeds.mkdir(parents=True)
    partition = json.dumps({str(node): (node - 1) // 10 for node in range(1, 41)})
    for day in range(1, 7):
        (seeds / f"hyper2vec_kmeans_partition_2025010{day}_000000.json").write_text(partition)
    run_step(folder, "ec-louvain", "hyper2vec")
    assert len(list((folder / "data/partitions").glob("ec_louvain_hyper2vec_result_*.json"))) == 6
    assert len(list((folder / "data/visualizations/ec_louvain_hyper2vec").glob("*.png"))) == 6
