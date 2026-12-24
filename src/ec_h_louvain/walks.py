"""Random walks for the experiment: seeded, and advanced all at once with numpy.

They follow the same rules as the walks in embeddings.py, one step of every walk at a
time, because walking one by one is too slow for hundreds of embeddings.
"""

import numpy as np


class _Chooser:
    """Picks a random item from one of many lists, in proportion to the item's weight."""

    def __init__(self, lists, weights):
        self.items = np.concatenate(lists)
        self.weights = weights
        self.ends = np.cumsum([len(items) for items in lists])
        self.starts = self.ends - [len(items) for items in lists]
        self.cumulative = np.concatenate([[0.0], np.cumsum(weights[self.items])])

    def choose(self, rows, rng):
        low, high = self.cumulative[self.starts[rows]], self.cumulative[self.ends[rows]]
        points = low + rng.random(len(rows)) * (high - low)
        positions = np.searchsorted(self.cumulative, points, side="right") - 1
        # Rounding may put a point just outside its list.
        return self.items[np.clip(positions, self.starts[rows], self.ends[rows] - 1)]

    def choose_with_previous(self, rows, previous, rng):
        """The same, but the previous item, which must be in the list, has weight 1."""
        totals = self.cumulative[self.ends[rows]] - self.cumulative[self.starts[rows]]
        others = totals - self.weights[previous]
        alone = self.ends[rows] - self.starts[rows] == 1
        stay = alone | (rng.random(len(rows)) * (1 + others) < 1)
        chosen = previous.copy()
        moving = np.flatnonzero(~stay)
        while len(moving):
            chosen[moving] = self.choose(rows[moving], rng)
            moving = moving[chosen[moving] == previous[moving]]
        return chosen


def _starts(num_nodes, per_node, rng):
    return np.concatenate([rng.permutation(num_nodes) for _ in range(per_node)])


def deepwalk(hyperedges, num_nodes, per_node, length, rng):
    """Walks on the unweighted 2-section graph, as the node2vec library does for p = q = 1.

    `hyperedges` are lists of node numbers from 0. Returns one walk per row.
    """
    neighbours = [set() for _ in range(num_nodes)]
    for nodes in hyperedges:
        for node in nodes:
            neighbours[node].update(nodes)
    lists = [np.array(sorted(found - {node})) for node, found in enumerate(neighbours)]
    chooser = _Chooser(lists, np.ones(num_nodes))
    walks = [_starts(num_nodes, per_node, rng)]
    for _ in range(length - 1):
        walks.append(chooser.choose(walks[-1], rng))
    return np.column_stack(walks)


def hyper2vec(hyperedges, num_nodes, per_node, length, rng, beta=0.5):
    """The walks of embeddings.Hyper2VecWalker for p = q = 1."""
    hyperedges_of = [[] for _ in range(num_nodes)]
    for number, nodes in enumerate(hyperedges):
        for node in nodes:
            hyperedges_of[node].append(number)
    sizes = np.array([len(nodes) for nodes in hyperedges], dtype=float)
    degrees = np.array([len(numbers) for numbers in hyperedges_of], dtype=float)
    first = _Chooser([np.array(numbers) for numbers in hyperedges_of], np.ones(len(hyperedges)))
    next_hyperedge = _Chooser([np.array(numbers) for numbers in hyperedges_of], sizes**beta)
    next_node = _Chooser([np.array(nodes) for nodes in hyperedges], degrees**beta)

    walks, current = [_starts(num_nodes, per_node, rng)], None
    for _ in range(length - 1):
        node = walks[-1]
        if current is None:
            current = first.choose(node, rng)
        else:
            current = next_hyperedge.choose_with_previous(node, current, rng)
        walks.append(next_node.choose_with_previous(current, node, rng))
    return np.column_stack(walks)
