import itertools
import math
import random

import hypernetx
import hypernetx.algorithms.hypergraph_modularity as reference
import pytest

from ec_h_louvain import datasets, files
from ec_h_louvain.metrics import VARIANTS, Scorer, hypergraph_modularity

# Degrees are 2, 2, 2 and 1, so the communities have volumes 4 and 3 out of 7.
HYPEREDGES = [{"1", "2"}, {"3", "4"}, {"1", "2", "3"}]
PARTITION = {"1": 0, "2": 0, "3": 1, "4": 1}


@pytest.mark.parametrize(
    "variant, observed, expected",
    [
        # Two hyperedges of size 2: 2 * ((4/7)^2 + (3/7)^2) = 50/49 expected.
        # One of size 3: (4/7)^3 + (3/7)^3 = 13/49 expected with all nodes inside.
        ("strict", 2, 50 / 49 + 13 / 49),
        # With two communities, one always has the majority of three nodes.
        ("majority", 3, 50 / 49 + 1),
        # Exactly two of three nodes: 1 - 13/49 = 36/49 expected, each counting 2/3.
        ("linear", 2 + 2 / 3, 50 / 49 + 13 / 49 + 2 / 3 * 36 / 49),
        ("quadratic", 2 + 4 / 9, 50 / 49 + 13 / 49 + 4 / 9 * 36 / 49),
    ],
)
def test_hypergraph_modularity_by_hand(variant, observed, expected):
    actual = hypergraph_modularity(PARTITION, HYPEREDGES, variant)
    assert actual == pytest.approx((observed - expected) / 3, abs=1e-12)


def test_graph_modularity_by_hand():
    scores = Scorer("toy", HYPEREDGES).score(PARTITION)
    # Weighted: 5 pairs, 3 inside, community degrees 6 and 4 out of 10.
    assert scores["weighted_modularity"] == pytest.approx(3 / 5 - 0.6**2 - 0.4**2, abs=1e-12)
    # Unweighted: 4 different pairs, 2 inside, community degrees 4 and 4 out of 8.
    assert scores["unweighted_modularity"] == pytest.approx(2 / 4 - 0.5, abs=1e-12)


def random_case(seed):
    rng = random.Random(seed)
    nodes = [str(i) for i in range(6)]
    hyperedges = [set(rng.sample(nodes, rng.randint(2, 5))) for _ in range(rng.randint(3, 9))]
    present = set().union(*hyperedges)
    return hyperedges, {node: rng.randrange(3) for node in sorted(present)}


def brute_force(partition, hyperedges, variant):
    """The definition, taken literally: try every way to draw every hyperedge."""
    degree = {node: sum(node in edge for edge in hyperedges) for node in partition}
    volume = sum(degree.values())

    def value(members):
        """What a hyperedge with these members counts for, over all communities."""
        d, total = len(members), 0
        for community in set(partition.values()):
            c = sum(partition[node] == community for node in members)
            if c > d / 2:
                total += {"strict": int(c == d), "majority": 1, "linear": c / d}[variant]
        return total

    result = 0
    for edge in hyperedges:
        expected = sum(
            value(draw) * math.prod(degree[node] / volume for node in draw)
            for draw in itertools.product(partition, repeat=len(edge))
        )
        result += value(edge) - expected
    return result / len(hyperedges)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("seed", range(5))
def test_hypergraph_modularity_matches_brute_force(seed, variant):
    hyperedges, partition = random_case(seed)
    actual = hypergraph_modularity(partition, hyperedges, variant)
    assert actual == pytest.approx(brute_force(partition, hyperedges, variant), abs=1e-12)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("seed", range(20))
def test_hypergraph_modularity_matches_hypernetx(seed, variant):
    hyperedges, partition = random_case(seed)
    parts = [
        {node for node in partition if partition[node] == community}
        for community in sorted(set(partition.values()))
    ]
    expected = reference.modularity(
        hypernetx.Hypergraph(dict(enumerate(hyperedges))), parts, getattr(reference, variant)
    )
    actual = hypergraph_modularity(partition, hyperedges, variant)
    assert actual == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("variant", VARIANTS)
def test_one_community_scores_zero(variant):
    assert hypergraph_modularity(dict.fromkeys("1234", 0), HYPEREDGES, variant) == pytest.approx(0)


def test_known_labels_are_scored():
    labels = {"1": 7, "2": 7, "3": 9, "4": 9}
    scores = Scorer("toy", HYPEREDGES, labels).score(PARTITION)
    assert scores["ami"] == pytest.approx(1)
    assert scores["ari"] == pytest.approx(1)
    assert Scorer("toy", HYPEREDGES).score(PARTITION)["ami"] == ""


def test_partition_of_another_dataset_is_refused():
    scorer = Scorer("toy", HYPEREDGES)
    with pytest.raises(ValueError, match="1 nodes are missing and 0 are unknown"):
        scorer.score({"1": 0, "2": 0, "3": 1})
    with pytest.raises(ValueError, match="0 nodes are missing and 1 are unknown"):
        scorer.score(PARTITION | {"5": 0})


def test_missing_labels_only_leave_ami_and_ari_empty(tmp_path, monkeypatch, capsys):
    """For example a dataset that was copied by hand, without a network connection."""

    def no_connection(name):
        raise datasets.DatasetError("Could not download the labels")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(datasets, "identify", lambda path: "senate-bills")
    monkeypatch.setattr(datasets, "labels", no_connection)
    files.DATASET.parent.mkdir()
    files.DATASET.write_text("1,2\n3,4\n1,2,3\n")
    scores = Scorer.of_pipeline().score(PARTITION)
    assert (scores["ami"], scores["ari"]) == ("", "")
    assert scores["strict_modularity"] == pytest.approx(5 / 21)
    assert "Could not download the labels" in capsys.readouterr().out
