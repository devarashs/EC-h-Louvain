"""Stands in for the external h-louvain package, which has no licence to copy."""

import hypernetx as hnx


def load_ABCDH_from_file(path):
    with open(path) as f:
        return hnx.Hypergraph({i: line.strip().split(",") for i, line in enumerate(f)})


class hLouvain:
    def __init__(self, HG, hmod_tau):
        assert hmod_tau == "infinity"
        self.HG = HG

    def h_louvain_community(self, alphas, change_mode, change_frequency):
        nodes = sorted(self.HG.nodes, key=int)
        return [set(nodes[:20]), set(nodes[20:])], 0.25, alphas
