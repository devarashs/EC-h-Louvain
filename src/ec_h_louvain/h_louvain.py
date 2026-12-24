"""h-Louvain: find communities that maximise hypergraph modularity.

Written from the paper only: B. Kaminski, P. Misiorek, P. Pralat and F. Theberge,
"Modularity based community detection in hypergraphs", Journal of Complex Networks 12(5),
2024, https://doi.org/10.1093/comnet/cnae041, read as https://arxiv.org/abs/2406.17556v1.
The authors' package has no licence. Its code was not read or used, and results may differ.

What comes from the paper:

- section 2: the modularity functions, and the 2-section graph in which a hyperedge of
  size d gives each of its pairs the weight 1 / (d choose 2);
- section 4.3: the objective, alpha * hypergraph modularity + (1 - alpha) * modularity of
  the 2-section graph, and how alpha grows from 0 as the number of communities falls;
- appendix A: the order of the steps (algorithms 1 and 2).

What the paper does not settle, and what this code does:

- Starting partition (not in the paper): single nodes can leave their starting community
  first, and then whole communities are merged, as in python-louvain. Alpha starts at the
  value that belongs to the number of starting communities, which is 0 for single nodes.
  A start with few communities therefore skips the phase that follows the graph: with
  p_b = p_c = 0.5, alpha starts at 0.875 for 30 communities of 294 nodes.
- The best move is the one with the largest gain. Of equal gains, the community with the
  lowest number wins. Gains below 1e-12 are treated as rounding errors.
- When nothing improves, alpha becomes 1 and the search goes on from the original nodes.
  This is the "local optimization" ending of section 4.3; the default there only undoes
  the last merge. Communities are then merged again until that changes nothing.
- p_b and p_c are arguments. The Bayesian search for them in section 4.5 is left out.
"""

from collections import Counter
from math import comb

import numpy as np

from ec_h_louvain.metrics import WEIGHTS

EPSILON = 1e-12


def alpha_for(num_communities, num_nodes, p_b, p_c):
    """Algorithm 2: how much the hypergraph modularity counts."""
    j = 0
    while num_communities <= num_nodes * p_c ** (j + 1):
        j += 1
    return 1 - (1 - p_b) ** j


class Objective:
    """What a hyperedge adds, and what a community of a given volume costs.

    A hyperedge of size d with c nodes in a community adds `self.edge[start of d + c]`.
    Everything is divided by the number of hyperedges, which is also the total weight of
    the 2-section graph.
    """

    def __init__(self, sizes, variant):
        """`sizes` counts the hyperedges of each size."""
        self.total = sum(sizes.values())
        self.volume = sum(d * count for d, count in sizes.items())
        self.start, hypergraph, graph = {}, [], []
        terms = []
        for d, count in sorted(sizes.items()):
            self.start[d] = len(hypergraph)
            for c in range(d + 1):
                weight = WEIGHTS[variant](c, d) if 2 * c > d else 0.0
                hypergraph.append(weight / self.total)
                graph.append(comb(c, 2) / comb(d, 2) / self.total)
                if weight:
                    terms.append((d, c, count * weight / self.total * comb(d, c)))
        self._hypergraph, self._graph = np.array(hypergraph), np.array(graph)
        self._d, self._c, self._factor = (np.array(column) for column in zip(*terms))
        # The expected share of hyperedges depends only on the volume, a whole number.
        self._expected = np.full(self.volume + 1, np.nan)
        self.set_alpha(0.0)

    def set_alpha(self, alpha):
        self.alpha = alpha
        self.edge = alpha * self._hypergraph + (1 - alpha) * self._graph

    def expected(self, volumes):
        """The hypergraph modularity's null model, for communities of these volumes."""
        unknown = np.unique(volumes[np.isnan(self._expected[volumes])])
        if len(unknown):
            p = (unknown / self.volume)[:, None]
            inside, outside = p**self._c, (1 - p) ** (self._d - self._c)
            self._expected[unknown] = (inside * outside) @ self._factor
        return self._expected[volumes]

    def cost(self, volumes, strengths):
        """Strength is the degree in the 2-section graph, as a share of the total."""
        return self.alpha * self.expected(volumes) + (1 - self.alpha) * strengths**2


class Level:
    """A hypergraph whose nodes may stand for several original nodes.

    A hyperedge is a row of `counts`: how many of its members each node stands for.
    Equal hyperedges are one row with a weight.
    """

    def __init__(self, counts, sizes, weights, objective):
        """`sizes` and `weights` are those of the hyperedges."""
        rows, inverse = np.unique(np.column_stack([sizes, counts]), axis=0, return_inverse=True)
        self.sizes, self.counts = rows[:, 0], rows[:, 1:]
        self.weights = np.bincount(inverse.ravel(), weights)
        self.objective = objective
        self.offsets = np.array([objective.start[d] for d in self.sizes.tolist()])
        self.num_nodes = self.counts.shape[1]
        weighted = self.counts * self.weights[:, None]
        self.volumes = weighted.sum(axis=0).round().astype(np.int64)
        # In the 2-section graph, each member of a hyperedge gets 2/d of the total 2.
        self.strengths = (weighted / self.sizes[:, None]).sum(axis=0) / objective.total
        self.edges_of = [np.flatnonzero(column) for column in self.counts.T]
        self.members_of = [self.counts[e, v] for v, e in enumerate(self.edges_of)]


class State:
    """A partition of the nodes of a level, with what is needed to move them quickly."""

    def __init__(self, level, labels):
        self.level, self.labels = level, np.array(labels)
        size = self.labels.max() + 1
        self.counts = _add_columns(level.counts, self.labels, size)
        self.volumes = np.zeros(size, dtype=np.int64)
        np.add.at(self.volumes, self.labels, level.volumes)
        self.strengths = np.bincount(self.labels, level.strengths, size)
        self.num_communities = len(np.unique(self.labels))

    def gains(self, node):
        """The neighbouring communities, and the gain of moving the node to each."""
        level, objective = self.level, self.level.objective
        edges, members = level.edges_of[node], level.members_of[node]
        weights, offsets = level.weights[edges], level.offsets[edges]
        home, near = self.labels[node], self.counts[edges]
        others = near.any(axis=0)
        others[home] = False
        others = np.flatnonzero(others)

        edge = objective.edge
        now = near[:, others] + offsets[:, None]
        joined = weights @ (edge[now + members[:, None]] - edge[now])
        now = near[:, home] + offsets
        left = weights @ (edge[now] - edge[now - members])

        volume, strength = level.volumes[node], level.strengths[node]
        # The first entry is the community that the node leaves.
        v = np.concatenate([[self.volumes[home] - volume], self.volumes[others]])
        s = np.concatenate([[self.strengths[home] - strength], self.strengths[others]])
        costs = objective.cost(v + volume, s + strength) - objective.cost(v, s)
        return others, joined - left - (costs[1:] - costs[0])

    def move(self, node, target):
        level, home = self.level, self.labels[node]
        edges, members = level.edges_of[node], level.members_of[node]
        self.counts[edges, home] -= members
        self.counts[edges, target] += members
        for values, change in (
            (self.volumes, level.volumes[node]),
            (self.strengths, level.strengths[node]),
        ):
            values[home] -= change
            values[target] += change
        self.labels[node] = target
        self.num_communities -= not (self.labels == home).any()


def _add_columns(counts, labels, size):
    """Add up the columns that have the same label."""
    result = np.zeros((len(counts), size), dtype=counts.dtype)
    np.add.at(result.T, labels, counts.T)
    return result


def _move_nodes(state, update_alpha, rng):
    """Move single nodes until none of them gains."""
    improved = True
    while improved:
        improved = False
        for node in rng.permutation(state.level.num_nodes):
            communities, gains = state.gains(node)
            if len(gains) and gains.max() > EPSILON:
                state.move(node, communities[gains.argmax()])
                update_alpha(state.num_communities)
                improved = True


def _numbered(labels):
    """The same partition, numbered from 0 in order of appearance."""
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inverse.ravel()]


class HLouvain:
    """h-Louvain on one hypergraph. Can be run many times."""

    def __init__(self, hyperedges, variant="strict", p_b=0.5, p_c=0.5):
        """`hyperedges` are collections of different nodes, each of size 2 or more."""
        if not (0 <= p_b <= 1 and 0 < p_c < 1):
            raise ValueError("p_b must be from 0 to 1, and p_c between 0 and 1")
        self.p_b, self.p_c = p_b, p_c
        self.nodes = sorted({node for edge in hyperedges for node in edge})
        number = {node: i for i, node in enumerate(self.nodes)}
        counts = np.zeros((len(hyperedges), len(self.nodes)), dtype=np.int32)
        for row, edge in zip(counts, hyperedges):
            row[[number[node] for node in edge]] = 1
        sizes = np.array([len(edge) for edge in hyperedges])
        self.objective = Objective(Counter(sizes.tolist()), variant)
        self.level = Level(counts, sizes, np.ones(len(sizes)), self.objective)

    def _update_alpha(self, num_communities):
        if self.objective.alpha < 1:
            alpha = alpha_for(num_communities, len(self.nodes), self.p_b, self.p_c)
            self.objective.set_alpha(max(alpha, self.min_alpha))

    def run(self, start=None, seed=None, min_alpha=0.0):
        """Return the community of every node. `start` gives each node a first community.

        `min_alpha` is not in the paper. It is for testing what a high first alpha does.
        """
        self.min_alpha = min_alpha
        rng = np.random.default_rng(seed)
        if start is None:
            partition = np.arange(len(self.nodes))
        else:
            if set(start) != set(self.nodes):
                raise ValueError(
                    "The starting partition must have exactly the nodes of the hypergraph"
                )
            partition = _numbered([start[node] for node in self.nodes])

        self.objective.set_alpha(0.0)
        self._update_alpha(partition.max() + 1)
        # `partition` holds the community of the original nodes, and `labels` that of the
        # nodes of the level, which are numbered in `node_of`.
        level, labels, node_of = self.level, partition, np.arange(len(self.nodes))
        while True:
            state = State(level, labels)
            _move_nodes(state, self._update_alpha, rng)
            labels = _numbered(state.labels)
            partition = labels[node_of]
            size = labels.max() + 1
            if size < level.num_nodes:
                counts = _add_columns(level.counts, labels, size)
                level = Level(counts, level.sizes, level.weights, self.objective)
                labels, node_of = np.arange(size), partition
            elif self.objective.alpha < 1:
                self.objective.set_alpha(1.0)
                level, labels, node_of = self.level, partition, np.arange(len(self.nodes))
            else:
                return dict(zip(self.nodes, partition.tolist()))
