"""Regression tests for the three bugs in #5, run through the command line."""

import json
import random

import community
import numpy as np
import pytest

from ec_h_louvain import cli, files, plots

METHODS = ["node2vec", "deepwalk", "hyper2vec"]
NODES = list(range(1, 41))
GROUPS = {node: (node - 1) // 10 for node in NODES}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run a command in an empty folder, without drawing pictures."""
    monkeypatch.chdir(tmp_path)
    for name in ("draw_partition", "draw_k_selection", "draw_bipartite", "draw_connectivity"):
        monkeypatch.setattr(plots, name, lambda *arguments: None)

    def run(*arguments):
        monkeypatch.setattr("sys.argv", ["ec-h-louvain", *arguments])
        cli.main()

    return run


@pytest.fixture
def louvain_starts(monkeypatch):
    """The starting partition of every Louvain run."""
    starts = []
    real = community.best_partition

    def best_partition(graph, partition=None):
        starts.append({int(node): partition[node] for node in graph})
        return real(graph, partition=partition, random_state=0)

    monkeypatch.setattr(community, "best_partition", best_partition)
    return starts


def write_dataset(groups):
    """Hyperedges inside the groups only."""
    rng = random.Random(1)
    lines = []
    for group in sorted(set(groups.values())):
        members = [node for node in NODES if groups[node] == group]
        lines += [f"{a},{b}" for a, b in zip(members, members[1:])]
        lines += [",".join(map(str, rng.sample(members, 3))) for _ in range(20)]
    files.DATASET.parent.mkdir(exist_ok=True)
    files.DATASET.write_text("\n".join(lines) + "\n")


def write_embeddings(method):
    """Four well separated groups, in an order that is not the order of the IDs."""
    rng = random.Random(2)
    nodes = rng.sample(NODES, len(NODES))
    embeddings = {
        str(node): np.array(
            [5 * (GROUPS[node] == axis) + rng.uniform(-1, 1) for axis in range(4)], dtype=np.float32
        )
        for node in nodes
    }
    files.save_pickle(embeddings, files.embeddings_path(method))


def same_groups(partition, groups):
    pairs = {(partition[node], groups[node]) for node in NODES}
    return len(pairs) == len(set(partition.values())) == len(set(groups.values()))


@pytest.mark.parametrize("method", METHODS)
def test_kmeans_uses_the_k_with_the_best_silhouette_score(run, method):
    write_dataset(GROUPS)
    run("hypergraph")
    write_embeddings(method)
    run("kmeans", method)
    (path,) = files.KMEANS_FOLDERS[method].glob("*partition*.json")
    assert len(set(json.loads(path.read_text()).values())) == 4


@pytest.mark.parametrize("method", METHODS)
def test_every_seed_gives_nodes_their_own_cluster(run, louvain_starts, method):
    write_dataset(GROUPS)
    run("hypergraph")
    run("two-section")
    write_embeddings(method)
    # Left by an earlier version: labels without node IDs.
    files.KMEANS_FOLDERS[method].mkdir(parents=True)
    np.save(files.KMEANS_FOLDERS[method] / "cluster_labels.npy", np.arange(40) % 4)
    run("kmeans", method)
    run("ec-louvain", method)
    assert len(louvain_starts) == 1
    assert same_groups(louvain_starts[0], GROUPS)


@pytest.mark.parametrize("method", METHODS)
def test_seeds_from_another_dataset_are_refused(run, louvain_starts, method):
    write_dataset(GROUPS)
    run("hypergraph")
    write_embeddings(method)
    run("kmeans", method)

    # Another dataset with the same node IDs, so that the IDs cannot give it away.
    write_dataset({node: node % 4 for node in NODES})
    run("hypergraph")
    run("two-section")
    with pytest.raises(SystemExit, match="was not made from the current"):
        run("ec-louvain", method)
    with pytest.raises(SystemExit, match="was not made from the current"):
        run("kmeans", method)
    assert louvain_starts == []
