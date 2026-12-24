"""Run one pipeline step with everything random or slow replaced from outside.

Usage: python run_step.py MODULE [ARGUMENTS...]

The step runs in the current directory. Calls to Louvain and to the embedding
libraries are written to calls.json, so that a test can compare them.
"""

import hashlib
import inspect
import json
import random
import runpy
import sys
from pathlib import Path

import community
import gensim.models
import matplotlib.figure
import node2vec
import numpy as np

calls = []


def plain(value):
    """Convert numpy values and dict keys to what JSON can hold, keeping the order."""
    if isinstance(value, dict):
        return [[plain(k), plain(v)] for k, v in value.items()]
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def digest(value):
    return hashlib.sha256(json.dumps(plain(value)).encode()).hexdigest()


# Louvain draws from numpy's global state. Seed every call, so that drawing a plot
# in between does not change the result.
real_best_partition = community.best_partition


def best_partition(graph, partition=None):
    result = real_best_partition(graph, partition=partition, random_state=0)
    calls.append(
        {
            "call": "best_partition",
            "graph": digest([list(graph.nodes), list(graph.edges(data=True))]),
            "start": plain(partition),
            "result": plain(result),
        }
    )
    return result


class FakeModel:
    """Stands in for a trained Word2Vec model, whose vectors differ per platform."""

    def __init__(self, nodes):
        self.wv = {node: np.full(4, len(node), dtype=np.float32) for node in nodes}

    def save(self, path):
        Path(path).write_text("model")


class FakeWord2Vec(FakeModel):
    def __init__(self, walks, **options):
        calls.append(
            {
                "call": "Word2Vec",
                "walks": len(walks),
                "first_walk": plain(walks[0]),
                "walks_digest": digest(walks),
                "options": options,
            }
        )
        super().__init__({str(node) for walk in walks for node in walk})


RealNode2Vec = node2vec.Node2Vec


class FakeNode2Vec:
    def __init__(self, graph, **options):
        # Include the defaults: leaving out p=1 is the same as passing it.
        bound = inspect.signature(RealNode2Vec).bind(graph, **options)
        bound.apply_defaults()
        arguments = {k: v for k, v in bound.arguments.items() if k != "graph"}
        self.nodes = [str(node) for node in graph]
        calls.append(
            {
                "call": "Node2Vec",
                "graph": digest([list(graph.nodes), list(graph.edges(data=True))]),
                "options": arguments,
            }
        )

    def fit(self, **options):
        calls.append({"call": "Node2Vec.fit", "options": options})
        return FakeModel(self.nodes)


def savefig(self, path, **options):
    Path(path).write_text("plot")


community.best_partition = best_partition
gensim.models.Word2Vec = FakeWord2Vec
node2vec.Node2Vec = FakeNode2Vec
matplotlib.figure.Figure.savefig = savefig

random.seed(0)
np.random.seed(0)
sys.argv = sys.argv[1:]
sys.path.insert(0, "")
try:
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
finally:
    Path("calls.json").write_text(json.dumps(calls))
