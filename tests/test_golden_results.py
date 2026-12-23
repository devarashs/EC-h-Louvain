"""Rescore the archived July 2025 partitions and compare them with the published CSVs.

The graphs are built by the project's own scripts, because the scripts do not
agree on how to turn a hypergraph into a graph (see archive/2025-07-06/README.md).
No optimiser is run here: the original runs recorded no random seeds.
"""

import collections
import csv
import functools
import hashlib
import importlib.util
import json
import pickle
import runpy
from pathlib import Path

import community as community_louvain
import networkx as nx
import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from dataset_files import dataset_path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "src" / "scripts"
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


def load_script(relative_path):
    path = SCRIPTS / relative_path
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.cache
def rows(name):
    with open(ARCHIVE / "results" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def csv_row(entry):
    return rows(entry["csv"])[entry["row"] - 1]


@functools.cache
def hypergraph(dataset):
    """The dict that generate_hypergraph.py pickles for the later steps."""
    script = load_script("hypergraph/generate_hypergraph.py")
    hyperedges = script.load_hyperedges(dataset_path(dataset, MANIFEST["datasets"]))
    return script.create_hypergraph(hyperedges).incidence_dict


@pytest.fixture(scope="session")
def build_graph(tmp_path_factory):
    """Return a function that builds the graph a manifest entry was scored on."""

    @functools.cache
    def two_section(dataset):
        # generate_2_section_graph.py has no functions: it reads and writes
        # fixed paths below the working directory as soon as it runs.
        workdir = tmp_path_factory.mktemp(dataset)
        (workdir / "data" / "hypergraphs").mkdir(parents=True)
        with open(workdir / "data" / "hypergraphs" / "hypergraph.pickle", "wb") as f:
            pickle.dump(hypergraph(dataset), f)
        with pytest.MonkeyPatch.context() as patch:
            patch.chdir(workdir)
            runpy.run_path(str(SCRIPTS / "hypergraph" / "generate_2_section_graph.py"))
        with open(workdir / "data" / "2-section" / "2_section_graph.pickle", "rb") as f:
            return pickle.load(f)

    @functools.cache
    def two_section_weighted(dataset):
        script = load_script("community-detection/run-ec-louvain_hyper2vec.py")
        return script.build_2_section_graph_from_hypergraph(hypergraph(dataset))

    @functools.cache
    def embedding_neighbours(path):
        # Same steps as main() in partition/*_kmeans_partition.py, which cannot
        # be called without also rerunning k-means and the plots.
        with np.load(ARCHIVE / path, allow_pickle=False) as archive:
            nodes, vectors = archive["nodes"].tolist(), archive["vectors"]
        _, indices = NearestNeighbors(n_neighbors=10).fit(vectors).kneighbors(vectors)
        graph = nx.Graph()
        graph.add_nodes_from(nodes)
        for i, neighbours in enumerate(indices):
            graph.add_edges_from((nodes[i], nodes[j]) for j in neighbours[1:])
        return graph

    def build(entry):
        if entry["graph"] == "two-section":
            return two_section(entry["dataset"])
        if entry["graph"] == "two-section-weighted":
            return two_section_weighted(entry["dataset"])
        assert entry["graph"] == "embedding-10nn"
        return embedding_neighbours(entry["embeddings"])

    return build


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
def test_partition_reproduces_csv_score(entry, build_graph):
    graph = build_graph(entry)
    partition = load_partition(entry, graph)
    row = csv_row(entry)

    actual = {}
    for column in SCORE_COLUMNS[entry["csv"]]:
        if column == "hypergraph_modularity":
            script = load_script("community-detection/run-ec-louvain_hyper2vec.py")
            actual[column] = script.calculate_hypergraph_modularity(
                partition, hypergraph(entry["dataset"])
            )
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
def test_graph_size_matches_csv(entry, build_graph):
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


def test_run_louvain_builds_the_same_graph_as_the_pipeline(build_graph):
    """run-louvain.py parses the dataset itself instead of using the pickle."""
    script = load_script("community-detection/run-louvain.py")
    for dataset in ("contact-primary-school", "contact-high-school"):
        path = dataset_path(dataset, MANIFEST["datasets"])
        own = script.hypergraph_to_graph(script.read_hyperedges(path))
        shared = build_graph({"graph": "two-section", "dataset": dataset})
        assert nx.utils.graphs_equal(own, shared)
