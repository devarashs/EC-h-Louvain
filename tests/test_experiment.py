import itertools
import random
from collections import Counter

import numpy as np
import pytest

from ec_h_louvain import cli, comparisons, embeddings, experiment, walks
from ec_h_louvain.metrics import Scorer

TIMES = {"embedding_seconds", "clustering_seconds", "algorithm_seconds"}


def planted(groups=4, size=10):
    """Hyperedges inside groups of nodes, and a few between them. Node IDs start at 1."""
    rng = random.Random(1)
    nodes = list(range(1, groups * size + 1))
    hyperedges = [[a, b] for a, b in itertools.pairwise(nodes)]
    for _ in range(30 * groups):
        first = 1 + size * rng.randrange(groups)
        hyperedges.append(rng.sample(range(first, first + size), rng.randint(2, 4)))
    return experiment.clean(hyperedges)


def without_times(rows):
    return [{key: value for key, value in row.items() if key not in TIMES} for row in rows]


@pytest.fixture
def quick(monkeypatch):
    """Short walks, so that the embeddings take no time."""
    for name, function in experiment.EMBEDDINGS.items():
        monkeypatch.setitem(
            experiment.EMBEDDINGS,
            name,
            lambda edges, n, per_node, length, rng, function=function: function(
                edges, n, 10, 10, rng
            ),
        )


def make_runs(run=0, algorithm="louvain"):
    hyperedges = planted()
    starts = experiment.make_starts("toy", hyperedges, run)
    scorer = Scorer("toy", hyperedges, {str(node): (node - 1) // 10 for node in range(1, 41)})
    return starts, experiment.run_arms(algorithm, "toy", hyperedges, scorer, run, starts)


@pytest.mark.parametrize("algorithm", experiment.ALGORITHMS)
def test_the_same_seed_gives_the_same_rows(quick, algorithm):
    first, second = make_runs(0, algorithm), make_runs(0, algorithm)
    for a, b in zip(first, second, strict=True):
        assert without_times(a) == without_times(b)


def test_the_command_offers_every_algorithm():
    assert set(cli.ALGORITHMS) == set(experiment.ALGORITHMS)
    for name, algorithm in experiment.ALGORITHMS.items():
        assert algorithm.primary in experiment.METRICS, name


def test_runs_differ_from_each_other(quick):
    assert without_times(make_runs(0)[0]) != without_times(make_runs(1)[0])


def test_every_arm_of_the_plan_has_one_row(quick):
    _, rows = make_runs()
    expected = {"unseeded"}
    for start in ("deepwalk-silhouette", "hyper2vec-silhouette", "deepwalk-k30", "hyper2vec-k30"):
        expected |= {start, f"{start}-shuffled"}
    assert len(rows) == 9
    assert {row["arm"] for row in rows} == expected
    assert len({row["seed"] for row in rows}) == 9
    assert {row["arm"]: row["start_clusters"] for row in rows}["unseeded"] == 40


def test_shuffling_keeps_the_cluster_sizes_but_moves_the_nodes():
    labels = [0] * 5 + [1] * 10 + [2] * 25
    row = {"embedding": "deepwalk", "k_rule": "k30", "labels": " ".join(map(str, labels))}
    nodes = list(range(1, 41))
    found = {arm: start for arm, start, _ in experiment.arms("toy", nodes, 0, [row])}
    assert found["unseeded"] is None
    assert found["deepwalk-k30"] == dict(zip(nodes, labels))
    shuffled = found["deepwalk-k30-shuffled"]
    assert Counter(shuffled.values()) == Counter(labels)
    assert shuffled != found["deepwalk-k30"]


def test_the_embeddings_find_planted_groups():
    """With the real settings, and nodes in the right order."""
    (row,) = [
        row
        for row in experiment.make_starts("toy", planted(), 0)
        if (row["embedding"], row["k_rule"]) == ("hyper2vec", "silhouette")
    ]
    groups = [(node - 1) // 10 for node in range(1, 41)]
    pairs = set(zip(row["labels"].split(), groups, strict=True))
    assert len(pairs) == len(set(groups)) == 4


# Walks


def frequencies(walked):
    """How often each node follows each other node."""
    pairs = Counter()
    for walk in walked:
        pairs.update(itertools.pairwise(map(int, walk)))
    total = sum(pairs.values())
    return {pair: count / total for pair, count in pairs.items()}


HYPEREDGES = [[0, 1], [0, 1, 2, 3], [2, 3, 4], [4, 5], [0, 2, 5]]


def assert_close(a, b):
    assert set(a) == set(b)
    assert max(abs(a[pair] - b[pair]) for pair in a) < 0.006


def test_hyper2vec_walks_like_the_pipeline():
    np.random.seed(1)
    random.seed(1)
    old = embeddings.Hyper2VecWalker(dict(enumerate(HYPEREDGES))).walks(700, 12)
    new = walks.hyper2vec(HYPEREDGES, 6, 7000, 12, np.random.default_rng(1))
    assert new.shape == (42000, 12)
    assert_close(frequencies(old), frequencies(new))


def test_deepwalk_walks_like_the_pipeline():
    from node2vec import Node2Vec

    from ec_h_louvain.hypergraph import two_section_graph

    graph = two_section_graph(HYPEREDGES, weighted=False)
    old = Node2Vec(graph, walk_length=12, num_walks=2000, p=1, q=1, workers=1, seed=1, quiet=True)
    new = walks.deepwalk(HYPEREDGES, 6, 7000, 12, np.random.default_rng(1))
    assert {len(walk) for walk in old.walks} == {12}
    assert_close(frequencies(old.walks), frequencies(new))


# Statistics


def rng():
    return np.random.default_rng(1)


def test_equal_samples_are_not_different():
    difference, low, high, p = comparisons.compare([0.52] * 30, [0.52] * 30, rng(), paired=False)
    assert (difference, low, high, p) == (0, 0, 0, 1)


def test_p_value_matches_all_permutations():
    a, b = [1, 2, 4, 5, 9], [2, 3, 7, 8, 11]
    observed = abs(np.mean(a) - np.mean(b))
    both = a + b
    splits = list(itertools.combinations(range(10), 5))
    extreme = 0
    for chosen in splits:
        left = sum(both[i] for i in chosen)
        extreme += abs(left - (sum(both) - left)) / 5 >= observed - 1e-9
    assert comparisons.compare(a, b, rng(), paired=False)[3] == pytest.approx(
        extreme / len(splits), abs=0.02
    )
    # Paired: all 32 ways to swap the members of the pairs.
    pairs = np.subtract(a, b)
    exact = np.mean(
        [abs(np.dot(s, pairs)) / 5 >= observed - 1e-9 for s in itertools.product([1, -1], repeat=5)]
    )
    assert comparisons.compare(a, b, rng(), paired=True)[3] == pytest.approx(exact, abs=0.02)


def test_intervals_have_about_the_right_width():
    sample = np.random.default_rng(2).normal(0.5, 0.1, 200)
    mean, low, high = comparisons.mean_interval(sample, rng())
    expected = 1.96 * sample.std() / 200**0.5
    assert (high - mean, mean - low) == pytest.approx((expected, expected), rel=0.05)


def test_holm_by_hand():
    assert comparisons.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert comparisons.holm([0.5, 0.9]) == pytest.approx([1, 1])


@pytest.mark.parametrize(
    "result, expected",
    [
        ((0.001, 0.0005, 0.0015, 0.001), "no meaningful difference"),
        ((0.02, 0.01, 0.03, 0.001), "higher"),
        ((-0.02, -0.03, -0.01, 0.001), "lower"),
        ((0.02, -0.01, 0.05, 0.3), "unclear"),
    ],
)
def test_verdicts(result, expected):
    assert comparisons.verdict("weighted_modularity", *result) == expected


def test_summary_makes_the_planned_comparisons(quick):
    rows = [row for run in range(2) for row in make_runs(run)[1]]
    summary, results = experiment.summarise(rows)
    assert len(summary) == 9 * (len(experiment.METRICS) + len(TIMES))
    groups = Counter((row["metric"], row["group"]) for row in results)
    # Per dataset: 2 main and 6 other comparisons.
    assert groups == {
        ("weighted_modularity", "main"): 2,
        ("weighted_modularity", "other"): 6,
        ("ami", "main"): 2,
        ("ami", "other"): 6,
    }
    assert {row["against"] for row in results if row["group"] == "main"} == {"unseeded"}
    assert (summary, results) == experiment.summarise(rows)


def test_unplanned_checks_are_seeded_and_compared_with_no_start():
    hyperedges = planted()
    scorer = Scorer("toy", hyperedges)
    first, second = (experiment.run_unplanned("toy", hyperedges, scorer, 0) for _ in range(2))
    ignored = TIMES | {"start_seconds"}
    for a, b in zip(first, second, strict=True):
        assert {k: v for k, v in a.items() if k not in ignored} == {
            k: v for k, v in b.items() if k not in ignored
        }
    assert len(first) == 4
    assert {row["start_clusters"] < 40 for row in first if "level-1" in row["arm"]} == {True}
    planned = [{**row, "arm": "unseeded"} for row in first if "alpha" in row["arm"]]
    summary = experiment.summarise_unplanned(first, planned)
    assert len(summary) == 4
    assert [row["difference"] for row in summary if "alpha" in row["arm"]] == ["0.000000"] * 2


def test_rows_survive_the_files(quick, tmp_path):
    _, rows = make_runs()
    experiment._write(tmp_path / "louvain" / "runs.csv", rows)
    read = experiment._read(tmp_path / "louvain" / "runs.csv")
    assert read == [{key: str(value) for key, value in row.items()} for row in rows]
    with open(tmp_path / "louvain" / "runs.csv", newline="") as f:
        assert "\r" not in f.read()
