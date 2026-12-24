"""Pictures to look at. No later step reads them."""

import matplotlib.pyplot as plt
import networkx as nx

MAX_NODES = 1000


def save(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def draw_partition(graph, partition, path, title):
    if graph.number_of_nodes() > MAX_NODES:
        print(f"Skipped {path}: more than {MAX_NODES} nodes")
        return
    communities = sorted(set(partition.values()))
    plt.figure(figsize=(12, 12))
    positions = nx.spring_layout(graph, seed=42)
    nx.draw_networkx_edges(graph, positions, alpha=0.2, width=0.5, edge_color="gray")
    nx.draw_networkx_nodes(
        graph,
        positions,
        node_color=[communities.index(partition[node]) for node in graph],
        cmap="tab20" if len(communities) <= 20 else "rainbow",
        node_size=60,
        alpha=0.8,
    )
    plt.title(f"{title}\n{len(communities)} communities, {graph.number_of_nodes()} nodes")
    plt.axis("off")
    save(path)


def draw_k_selection(ks, inertias, silhouettes, chosen, elbow, path):
    _, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, values, label in zip(axes, (inertias, silhouettes), ("Inertia", "Silhouette score")):
        ax.plot(ks, values, "o-")
        ax.axvline(chosen, color="red", linestyle="--", label=f"Chosen k={chosen}")
        ax.set_xlabel("Number of clusters (k)")
        ax.set_ylabel(label)
    if elbow is not None:
        axes[0].axvline(elbow, color="gray", linestyle=":", label=f"Elbow at k={elbow}")
    for ax in axes:
        ax.legend()
    save(path)


def draw_bipartite(hypergraph, path):
    graph = hypergraph.bipartite()
    is_hyperedge = nx.get_node_attributes(graph, "bipartite")
    top = [node for node in graph if is_hyperedge[node] == 0]
    plt.figure(figsize=(16, 12))
    nx.draw(
        graph,
        nx.bipartite_layout(graph, top),
        node_color=["lightblue" if is_hyperedge[node] else "orange" for node in graph],
        node_size=100,
        width=0.5,
        alpha=0.5,
    )
    plt.title(f"{len(hypergraph.nodes)} nodes (orange), {len(hypergraph.edges)} hyperedges (blue)")
    save(path)


def draw_connectivity(hypergraph, path):
    counts = sorted((len(edges) for edges in hypergraph.nodes.memberships.values()), reverse=True)
    plt.figure(figsize=(12, 8))
    plt.bar(range(len(counts)), counts, color="steelblue")
    plt.xlabel("Node (sorted by connectivity)")
    plt.ylabel("Number of hyperedges")
    save(path)


def draw_hypergraph(hypergraph, communities, path):
    import hypernetx as hnx

    colours = plt.get_cmap("viridis", max(1, len(communities)))
    community_of = {node: i for i, nodes in enumerate(communities) for node in nodes}
    plt.figure(figsize=(12, 10))
    hnx.draw(
        hypergraph,
        with_edge_labels=False,
        nodes_kwargs={"facecolors": {node: colours(i) for node, i in community_of.items()}}
        if communities
        else {},
    )
    save(path)
