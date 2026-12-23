"""Read hypergraphs and turn them into graphs."""

from itertools import combinations
from pathlib import Path

import networkx as nx

from ec_h_louvain import files, plots


def parse(path):
    """Read one hyperedge per line, as comma-separated node IDs.

    A node that is listed twice in a line is kept twice.
    """
    hyperedges = []
    for line in Path(path).read_text().splitlines():
        if line.strip().startswith("//"):
            continue
        nodes = [int(node) for node in line.split(",") if node.strip()]
        if nodes:
            hyperedges.append(nodes)
    return hyperedges


def create(hyperedges):
    import hypernetx as hnx

    return hnx.Hypergraph({f"e{i}": set(edge) for i, edge in enumerate(hyperedges)})


def two_section_graph(hyperedges, *, weighted):
    """Join every two nodes that share a hyperedge.

    If `weighted`, the weight of an edge is the number of hyperedges they share.
    """
    graph = nx.Graph()
    for nodes in hyperedges:
        for a, b in combinations(nodes, 2):
            if not weighted:
                graph.add_edge(a, b)
            elif graph.has_edge(a, b):
                graph[a][b]["weight"] += 1
            else:
                graph.add_edge(a, b, weight=1)
    return graph


def build_hypergraph(input_path):
    hypergraph = create(parse(input_path))
    # HyperNetX sorts the hyperedges. Later steps depend on that order.
    files.save_pickle(hypergraph.incidence_dict, files.HYPERGRAPH)
    plots.draw_bipartite(hypergraph, files.HYPERGRAPH.with_name("hypergraph_bipartite.png"))
    plots.draw_connectivity(hypergraph, files.HYPERGRAPH.with_name("hypergraph_connectivity.png"))
    print(f"Hypergraph: {len(hypergraph.nodes)} nodes, {len(hypergraph.edges)} hyperedges")


def build_two_section_graph():
    hypergraph = files.load_pickle(files.HYPERGRAPH)
    graph = two_section_graph(hypergraph.values(), weighted=False)
    files.save_pickle(graph, files.TWO_SECTION_GRAPH)
    print(f"2-section graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
