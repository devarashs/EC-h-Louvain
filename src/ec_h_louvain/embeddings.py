"""Turn the nodes into vectors with random walks and Word2Vec."""

import random
from collections import defaultdict

import numpy as np

from ec_h_louvain import files

DIMENSIONS = 128
WALK_LENGTH = 30
WALKS_PER_NODE = 200
WINDOW = 10
WORKERS = 4


class Hyper2VecWalker:
    """Random walks that step from node to hyperedge to node.

    Inspired by Hyper2vec (Huang et al., 2019), but not checked against the paper.
    """

    def __init__(self, hypergraph, p=1.0, q=1.0, beta=0.5):
        self.p, self.q, self.beta = p, q, beta
        self.members = {str(edge): {str(n) for n in nodes} for edge, nodes in hypergraph.items()}
        self.nodes = set()
        self.hyperedges_of = defaultdict(set)
        for edge, nodes in self.members.items():
            self.nodes.update(nodes)
            for node in nodes:
                self.hyperedges_of[node].add(edge)

    def _choose(self, options, previous, size):
        """Prefer large options. `p` controls staying at the previous one."""
        weights = [
            1.0 / self.p if option == previous else (1.0 / self.q) * size(option) ** self.beta
            for option in options
        ]
        total = sum(weights)
        return np.random.choice(options, p=[weight / total for weight in weights])

    def _next_hyperedge(self, node, previous):
        options = list(self.hyperedges_of[node])
        if previous is None or len(options) == 1:
            return random.choice(options)
        return self._choose(options, previous, lambda edge: len(self.members[edge]))

    def _next_node(self, hyperedge, current):
        # `current` takes the place of the node before it, so p makes the walk
        # stay where it is instead of going back.
        options = list(self.members[hyperedge])
        return self._choose(options, current, lambda node: len(self.hyperedges_of[node]))

    def walk(self, start, length):
        walk, hyperedge = [start], None
        for _ in range(length - 1):
            hyperedge = self._next_hyperedge(walk[-1], hyperedge)
            walk.append(self._next_node(hyperedge, walk[-1]))
        return walk

    def walks(self, per_node, length):
        nodes, walks = list(self.nodes), []
        for _ in range(per_node):
            random.shuffle(nodes)
            walks += [self.walk(node, length) for node in nodes]
        return walks


def train_hyper2vec():
    from gensim.models import Word2Vec

    walker = Hyper2VecWalker(files.load_pickle(files.HYPERGRAPH))
    model = Word2Vec(
        walker.walks(WALKS_PER_NODE, WALK_LENGTH),
        vector_size=DIMENSIONS,
        window=WINDOW,
        min_count=1,
        workers=WORKERS,
        sg=1,  # skip-gram
        hs=0,  # negative sampling instead of hierarchical softmax
        negative=5,
        alpha=0.025,
        epochs=5,
    )
    return model, walker.nodes


def train_on_two_section_graph():
    """DeepWalk. The "node2vec" method uses it too, because it never set p and q."""
    from node2vec import Node2Vec

    graph = files.load_pickle(files.TWO_SECTION_GRAPH)
    walks = Node2Vec(
        graph,
        dimensions=DIMENSIONS,
        walk_length=WALK_LENGTH,
        num_walks=WALKS_PER_NODE,
        workers=WORKERS,
        p=1,
        q=1,
    )
    model = walks.fit(window=WINDOW, min_count=1, batch_words=4)
    return model, [str(node) for node in graph]


def embed(method):
    model, nodes = train_hyper2vec() if method == "hyper2vec" else train_on_two_section_graph()
    path = files.embeddings_path(method)
    files.save_pickle({node: model.wv[node] for node in nodes if node in model.wv}, path)
    if method != "deepwalk":
        model.save(str(path.with_name(f"{method}_model.model")))
    print(f"Saved embeddings of {len(nodes)} nodes to {path}")
