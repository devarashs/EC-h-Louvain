"""Rescore the archived July 2025 partitions and compare them with the published CSVs.

The graphs are built by the project's own code, because the methods do not agree
on how to turn a hypergraph into a graph (see archive/2025-07-06/README.md).
No optimiser is run here: the original runs recorded no random seeds.
"""

import collections
import csv
import functools
import hashlib
import json
from pathlib import Path

import community as community_louvain
import networkx as nx
import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from ec_h_louvain.clustering import neighbour_graph
from ec_h_louvain.datasets import dataset_path
from ec_h_louvain.hypergraph import create, parse, two_section_graph
from ec_h_louvain.louvain import weighted_modularity
from ec_h_louvain.metrics import Scorer

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "archive" / "2025-07-06"
MANIFEST = json.loads((ARCHIVE / "manifest.json").read_text(encoding="utf-8"))
SCORES = MANIFEST["scores"]

# Only floating-point summation order may differ. Do not raise this to make a
# test pass: a larger difference means the score or the partition is wrong.
TOLERANCE = 1e-12

SCORE_COLUMNS = {
    "leaderboard.csv": ["Modularity"],
    "louvain_scores.csv": ["modularity"],
    "partitions_scores.csv": ["modularity"],
    "pure_louvain_scores.csv": ["Modularity_qC"],
    "hLouvain_scores.csv": ["Modularity_qC"],
    "hyper2vec_ec_louvain_detailed.csv": ["graph_modularity", "hypergraph_modularity"],
}

# Same table as in the archive's README. Fixed here so that a row cannot quietly
# be relabelled as "lost" to avoid rescoring it.
EVIDENCE_COUNTS = {
    "leaderboard.csv": {"own-output": 17, "same-score": 3, "lost": 11},
    "louvain_scores.csv": {"own-output": 8, "same-score": 1, "lost": 3},
    "partitions_scores.csv": {"own-output": 2, "lost": 4},
    "pure_louvain_scores.csv": {"same-score": 2},
    "hLouvain_scores.csv": {"lost": 2},
    "hyper2vec_ec_louvain_detailed.csv": {"own-output": 9, "lost": 6},
}


@functools.cache
def rows(name):
    with open(ARCHIVE / "results" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def csv_row(entry):
    return rows(entry["csv"])[entry["row"] - 1]


@functools.cache
def hypergraph(dataset):
    """The dict that the hypergraph step saves for the later steps."""
    return create(parse(dataset_path(dataset))).incidence_dict


@functools.cache
def two_section(dataset, weighted):
    return two_section_graph(hypergraph(dataset).values(), weighted=weighted)


@functools.cache
def embedding_neighbours(path):
    with np.load(ARCHIVE / path, allow_pickle=False) as archive:
        return neighbour_graph(archive["nodes"].tolist(), archive["vectors"])


def build_graph(entry):
    """Build the graph that a manifest entry was scored on."""
    if entry["graph"] == "embedding-10nn":
        return embedding_neighbours(entry["embeddings"])
    assert entry["graph"] in ("two-section", "two-section-weighted")
    return two_section(entry["dataset"], weighted=entry["graph"] == "two-section-weighted")


def load_partition(entry, graph):
    """Load a partition with the node type (int or str) that the graph uses."""
    raw = json.loads((ARCHIVE / entry["partition"]).read_text(encoding="utf-8"))
    node_type = type(next(iter(graph)))
    partition = {node_type(node): community for node, community in raw.items()}
    assert set(partition) == set(graph), "partition and graph have different nodes"
    return partition


def with_evidence(*kinds):
    return [
        pytest.param(e, id=f"{e['csv']}-row{e['row']}")
        for e in SCORES
        if e["evidence"] in kinds
    ]


@pytest.mark.parametrize("path", MANIFEST["files"])
def test_archived_file_is_the_original_git_blob(path):
    content = (ARCHIVE / path).read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()
    assert blob == MANIFEST["files"][path]["blob"]


@pytest.mark.parametrize("path", MANIFEST["converted_files"])
def test_converted_file_is_unchanged(path):
    digest = hashlib.sha256((ARCHIVE / path).read_bytes()).hexdigest()
    assert digest == MANIFEST["converted_files"][path]["sha256"]


@pytest.mark.parametrize("name", EVIDENCE_COUNTS)
def test_evidence_counts_are_as_documented(name):
    counts = collections.Counter(e["evidence"] for e in SCORES if e["csv"] == name)
    assert counts == EVIDENCE_COUNTS[name]


def test_manifest_accounts_for_every_csv_row():
    listed = collections.Counter((e["csv"], e["row"]) for e in SCORES)
    expected = {(name, i + 1) for name in SCORE_COLUMNS for i in range(len(rows(name)))}
    assert listed == dict.fromkeys(expected, 1)


@pytest.mark.parametrize("entry", with_evidence("own-output", "same-score"))
def test_partition_reproduces_csv_score(entry):
    graph = build_graph(entry)
    partition = load_partition(entry, graph)
    row = csv_row(entry)

    actual = {}
    for column in SCORE_COLUMNS[entry["csv"]]:
        if column == "hypergraph_modularity":
            by_name = {str(node): community for node, community in partition.items()}
            actual[column] = weighted_modularity(by_name, hypergraph(entry["dataset"]))
        else:
            actual[column] = community_louvain.modularity(partition, graph)

    expected = {column: float(row[column]) for column in actual}
    assert actual == pytest.approx(expected, rel=0, abs=TOLERANCE)
    if "num_clusters" in row:
        assert len(set(partition.values())) == int(row["num_clusters"])


def has_checkable_size(entry):
    # pure_louvain_scores.csv and hLouvain_scores.csv record no sizes, and a lost
    # k-means row has no embeddings left to build its graph from.
    row = csv_row(entry)
    return ("num_nodes" in row or "Nodes" in row) and (
        entry["graph"] != "embedding-10nn" or "embeddings" in entry
    )


@pytest.mark.parametrize(
    "entry",
    [p for p in with_evidence("own-output", "same-score", "lost") if has_checkable_size(p.values[0])],
)
def test_graph_size_matches_csv(entry):
    row = csv_row(entry)
    edges_in_dataset = hypergraph(entry["dataset"])
    if entry["graph"] == "hypergraph":
        nodes, edges = len(set().union(*edges_in_dataset.values())), len(edges_in_dataset)
    else:
        graph = build_graph(entry)
        nodes, edges = graph.number_of_nodes(), graph.number_of_edges()
    assert nodes == int(row.get("num_nodes") or row["Nodes"])
    assert edges == int(row.get("num_edges") or row["Edges"])
    if "num_hyperedges" in row:
        assert len(edges_in_dataset) == int(row["num_hyperedges"])


def test_unseeded_louvain_uses_the_same_graph():
    """It reads the dataset itself, and does not remove repeated nodes."""
    for dataset in ("contact-primary-school", "contact-high-school"):
        own = two_section_graph(parse(dataset_path(dataset)), weighted=False)
        assert nx.utils.graphs_equal(own, two_section(dataset, weighted=False))


def test_every_archived_partition_is_scored_on_all_metrics():
    """src/results/archive_metrics.csv, made with `ec-h-louvain score`."""
    datasets = {e["partition"]: e["dataset"] for e in SCORES if "partition" in e}
    with open(ROOT / "src" / "results" / "archive_metrics.csv", newline="") as f:
        table = list(csv.DictReader(f))
    assert [f"partitions/{row['partition']}" for row in table] == sorted(
        datasets, key=lambda path: (datasets[path], path)
    )

    scorers = {name: Scorer.of_dataset(name) for name in set(datasets.values())}
    for row in table:
        path = f"partitions/{row.pop('partition')}"
        assert row.pop("dataset") == datasets[path]
        partition = json.loads((ARCHIVE / path).read_text(encoding="utf-8"))
        scores = scorers[datasets[path]].score(partition)
        actual = {name: float(value) for name, value in row.items()}
        assert actual == pytest.approx(scores, rel=0, abs=TOLERANCE), path
