"""Score any partition in the same ways, whichever method found it.

Hypergraph modularity compares, for every community and hyperedge size d, how many
hyperedges have c > d/2 of their nodes in the community with the number expected if
each member were drawn at random, in proportion to node degree. The variants differ
in how much a hyperedge counts:

    strict      1 if all its nodes are in the community, otherwise 0
    majority    1
    linear      c / d
    quadratic   (c / d)^2

Definitions: B. Kaminski, P. Misiorek, P. Pralat and F. Theberge, "Modularity based
community detection in hypergraphs", Journal of Complex Networks 12(5), 2024,
https://doi.org/10.1093/comnet/cnae041. The strict variant was introduced in
B. Kaminski et al., "Clustering via hypergraph modularity", PLoS ONE 14(11), 2019,
https://doi.org/10.1371/journal.pone.0224307.
"""

from collections import Counter
from math import comb

import community as community_louvain
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from ec_h_louvain import datasets, files
from ec_h_louvain.hypergraph import parse, two_section_graph

VARIANTS = {
    "strict": lambda c, d: float(c == d),
    "majority": lambda c, d: 1.0,
    "linear": lambda c, d: c / d,
}
# Not in metrics.csv, which keeps its columns. The experiment uses it, though.
WEIGHTS = VARIANTS | {"quadratic": lambda c, d: (c / d) ** 2}


def hypergraph_modularity(partition, hyperedges, variant):
    """`hyperedges` are collections of different nodes, each of size 2 or more."""
    weight = WEIGHTS[variant]
    volume, sizes = Counter(), Counter()
    observed = 0.0
    for nodes in hyperedges:
        d = len(nodes)
        sizes[d] += 1
        members = Counter(partition[node] for node in nodes)
        volume.update(members)
        c = max(members.values())
        if 2 * c > d:
            observed += weight(c, d)

    total = sum(volume.values())
    expected = 0.0
    for part in volume.values():
        p = part / total
        for d, count in sizes.items():
            for c in range(d // 2 + 1, d + 1):
                expected += count * weight(c, d) * comb(d, c) * p**c * (1 - p) ** (d - c)
    return (observed - expected) / sum(sizes.values())


class Scorer:
    """Scores partitions of one hypergraph on all metrics."""

    def __init__(self, dataset, hyperedges, labels=None):
        """`labels` maps every node to its known community, if there are any."""
        self.dataset = dataset
        members = [{str(node) for node in nodes} for nodes in hyperedges]
        self.known_nodes = set().union(*members)
        # A hyperedge with one node says nothing about communities.
        self.hyperedges = [nodes for nodes in members if len(nodes) > 1]
        self.nodes = sorted(set().union(*self.hyperedges))
        self.labels = labels
        self.graphs = {
            "weighted_modularity": two_section_graph(self.hyperedges, weighted=True),
            "unweighted_modularity": two_section_graph(self.hyperedges, weighted=False),
        }

    @classmethod
    def of_dataset(cls, name):
        return cls(name, parse(datasets.dataset_path(name)), datasets.labels(name))

    @classmethod
    def of_pipeline(cls):
        """For the dataset that the pipeline is working on."""
        name, labels = datasets.identify(files.DATASET), None
        if name:
            try:
                labels = datasets.labels(name)
            except datasets.DatasetError as error:
                print(f"Warning: no AMI and ARI, because there are no labels. {error}")
        return cls(name or "custom", parse(files.DATASET), labels)

    def score(self, partition):
        partition = {str(node): community for node, community in partition.items()}
        missing, unknown = set(self.nodes) - set(partition), set(partition) - self.known_nodes
        if missing or unknown:
            raise ValueError(
                f"This is not a partition of {self.dataset}: "
                f"{len(missing)} nodes are missing and {len(unknown)} are unknown"
            )
        partition = {node: partition[node] for node in self.nodes}
        scores = {"num_clusters": len(set(partition.values()))}
        for name, graph in self.graphs.items():
            scores[name] = community_louvain.modularity(partition, graph)
        for variant in VARIANTS:
            scores[f"{variant}_modularity"] = hypergraph_modularity(
                partition, self.hyperedges, variant
            )
        for name, function in (("ami", adjusted_mutual_info_score), ("ari", adjusted_rand_score)):
            scores[name] = ""
            if self.labels:
                truth = [self.labels[node] for node in self.nodes]
                scores[name] = function(truth, list(partition.values()))
        return scores

    def record(self, name, partition, output="metrics.csv"):
        """Add the scores of a partition to a CSV file in results/."""
        row = {"dataset": self.dataset, "partition": name, **self.score(partition)}
        files.append_result(output, row)
