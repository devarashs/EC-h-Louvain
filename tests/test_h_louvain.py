import itertools
import random
from math import comb

import networkx as nx
import numpy as np
import pytest

from ec_h_louvain.h_louvain import HLouvain, Level, State, _add_columns, _numbered, alpha_for
from ec_h_louvain.metrics import WEIGHTS, hypergraph_modularity


def random_hypergraph(seed, num_nodes=8, num_edges=14, largest=6):
    rng = random.Random(seed)
    nodes = list(range(1, num_nodes + 1))
    hyperedges = [rng.sample(nodes, rng.randint(2, largest)) for _ in range(num_edges)]
    # Equal hyperedges are stored once, with a weight.
    return hyperedges + [list(reversed(hyperedges[0]))]


def objective(hyperedges, partition, variant, alpha):
    """Equation 3 of the paper, computed from scratch."""
    graph = nx.Graph()
    for nodes in hyperedges:
        for i, a in enumerate(nodes):
            for b in nodes[:i]:
                weight = graph.get_edge_data(a, b, {"weight": 0})["weight"]
                graph.add_edge(a, b, weight=weight + 1 / comb(len(nodes), 2))
    communities = [
        {node for node in partition if partition[node] == label}
        for label in set(partition.values())
    ]
    of_graph = nx.community.modularity(graph, communities)
    return alpha * hypergraph_modularity(partition, hyperedges, variant) + (1 - alpha) * of_graph


@pytest.mark.parametrize("variant", WEIGHTS)
@pytest.mark.parametrize("alpha", [0, 0.3, 1])
@pytest.mark.parametrize("seed", range(4))
def test_gains_equal_a_full_recomputation(seed, alpha, variant):
    hyperedges = random_hypergraph(seed)
    method = HLouvain(hyperedges, variant)
    method.objective.set_alpha(alpha)
    rng = np.random.default_rng(seed)

    # Once with single nodes, and once with nodes that stand for several.
    merged = _numbered(rng.integers(0, 5, len(method.nodes)))
    counts = _add_columns(method.level.counts, merged, merged.max() + 1)
    small = Level(counts, method.level.sizes, method.level.weights, method.objective)
    for level, node_of in ((method.level, np.arange(len(method.nodes))), (small, merged)):
        state = State(level, _numbered(rng.integers(0, 4, level.num_nodes)))

        def score(labels, node_of=node_of):
            partition = dict(zip(method.nodes, labels[node_of].tolist()))
            return objective(hyperedges, partition, variant, alpha)

        checked = 0
        # The state is updated after each move, so later rounds check the updates too.
        for node in [*range(level.num_nodes)] * 2:
            before = score(state.labels)
            communities, gains = state.gains(node)
            for community, gain in zip(communities, gains):
                after = state.labels.copy()
                after[node] = community
                assert gain == pytest.approx(score(after) - before, abs=1e-12)
                checked += 1
            if len(communities):
                state.move(node, rng.choice(communities))
            assert state.num_communities == len(set(state.labels.tolist()))
        assert checked > 0


def partitions(nodes):
    """Every partition of the nodes."""
    if not nodes:
        yield {}
        return
    for rest in partitions(nodes[1:]):
        for label in range(len(set(rest.values())) + 1):
            yield {nodes[0]: label, **rest}


@pytest.mark.parametrize("variant", WEIGHTS)
def test_against_every_partition_of_small_hypergraphs(variant):
    # Two groups, {1, 2, 3} and {4, 5, 6, 7}, with all their pairs and one pair between them.
    groups = [[1, 2, 3], [4, 5, 6, 7]]
    clear = [*groups, [3, 4], *(pair for g in groups for pair in itertools.combinations(g, 2))]
    for hyperedges in (clear, *(random_hypergraph(seed, 7, 9, 4) for seed in range(3))):
        method = HLouvain(hyperedges, variant)
        every = [hypergraph_modularity(p, hyperedges, variant) for p in partitions(method.nodes)]
        assert len(every) == 877  # The number of partitions of 7 nodes
        found = [
            hypergraph_modularity(method.run(seed=seed), hyperedges, variant) for seed in range(20)
        ]
        # A run on random hyperedges can end in a local optimum, but never above the best.
        assert max(found) <= max(every) + 1e-12
        if hyperedges is clear:
            assert found == pytest.approx([max(every)] * 20, abs=1e-12)


@pytest.mark.parametrize("variant", WEIGHTS)
@pytest.mark.parametrize("seed", range(5))
def test_merging_two_communities_never_improves_the_result(seed, variant):
    hyperedges = random_hypergraph(seed, num_nodes=20, num_edges=40)
    method = HLouvain(hyperedges, variant)

    def score(partition):
        return hypergraph_modularity(partition, hyperedges, variant)

    start = {node: node % 6 for node in method.nodes}
    for result in (method.run(seed=seed), method.run(start, seed=seed)):
        assert method.objective.alpha == 1
        for a, b in itertools.combinations(set(result.values()), 2):
            merged = {node: a if label == b else label for node, label in result.items()}
            assert score(merged) <= score(result) + 1e-9


def planted(sizes, groups=5, size=12, noise=0.1):
    rng = random.Random(3)
    nodes = list(range(1, groups * size + 1))
    hyperedges = []
    for _ in range(60 * groups):
        d = rng.choice(sizes)
        first = 1 + size * rng.randrange(groups)
        inside = range(first, first + size)
        hyperedges.append(rng.sample(nodes if rng.random() < noise else inside, d))
    return hyperedges, {node: (node - 1) // size for node in nodes}


def same_groups(a, b):
    return len({(a[node], b[node]) for node in a}) == len(set(a.values())) == len(set(b.values()))


@pytest.mark.parametrize("variant", WEIGHTS)
# With hyperedges of 4 or more nodes, no first move improves hypergraph modularity.
@pytest.mark.parametrize("sizes", [(2, 3, 4), (4, 5, 6)])
def test_recovers_planted_communities(sizes, variant):
    hyperedges, truth = planted(sizes)
    method = HLouvain(hyperedges, variant)
    # Without a start, and from a wrong start with enough communities.
    for start in (None, {node: node % 15 for node in truth}):
        found = method.run(start, seed=1)
        if variant == "majority":
            # Its best partitions split the planted communities.
            best = hypergraph_modularity(truth, hyperedges, variant)
            assert hypergraph_modularity(found, hyperedges, variant) > best
        else:
            assert same_groups(found, truth)


@pytest.mark.parametrize("seed", range(5))
def test_starting_from_single_nodes_equals_no_start(seed):
    hyperedges, truth = planted((2, 3, 4), noise=0.5)
    method = HLouvain(hyperedges)
    singletons = {node: f"community of {node}" for node in truth}
    assert method.run(singletons, seed=seed) == method.run(seed=seed)


def test_the_same_seed_gives_the_same_partition():
    hyperedges, _ = planted((2, 3, 4), noise=0.6)
    method = HLouvain(hyperedges)
    results = [method.run(seed=seed) for seed in range(6)]
    assert results == [HLouvain(hyperedges).run(seed=seed) for seed in range(6)]
    assert any(result != results[0] for result in results)


def test_the_start_limits_the_number_of_communities():
    hyperedges, truth = planted((2, 3, 4))
    assert set(HLouvain(hyperedges).run(dict.fromkeys(truth, 7), seed=1).values()) == {0}
    halves = HLouvain(hyperedges).run({node: node % 2 for node in truth}, seed=1)
    assert len(set(halves.values())) <= 2


def test_min_alpha_lasts_for_one_run(monkeypatch):
    hyperedges, _ = planted((2, 3, 4))
    method, alphas = HLouvain(hyperedges), []
    real = method.objective.set_alpha
    monkeypatch.setattr(method.objective, "set_alpha", lambda a: (alphas.append(a), real(a)))
    method.run(seed=1, min_alpha=0.875)
    assert alphas[1] == 0.875  # After the reset to 0
    assert alphas[1:] == sorted(alphas[1:])
    alphas.clear()
    method.run(seed=1)
    assert alphas[1] == 0


def test_a_start_for_other_nodes_is_refused():
    with pytest.raises(ValueError, match="exactly the nodes"):
        HLouvain([[1, 2], [2, 3]]).run({1: 0, 2: 0})


def test_alpha_by_hand():
    # With p_c = 0.5, alpha rises when 100 nodes are in 50, 25, ... communities.
    found = [alpha_for(n, 100, 0.5, 0.5) for n in (100, 51, 50, 26, 25, 1)]
    assert found == [0, 0, 0.5, 0.5, 0.75, 1 - 0.5**6]
    assert alpha_for(1, 100, 0, 0.5) == 0
    assert alpha_for(50, 100, 1, 0.5) == 1
