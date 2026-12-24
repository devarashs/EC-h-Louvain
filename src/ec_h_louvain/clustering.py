"""Cluster the embeddings with k-means."""

import time

import community as community_louvain
import networkx as nx
import numpy as np
from kneed import KneeLocator
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from ec_h_louvain import files, plots
from ec_h_louvain.metrics import Scorer

MAX_K = 20


def fit(vectors, k):
    return KMeans(n_clusters=k, random_state=42, n_init=10).fit(vectors)


def choose_k(vectors, method, plot_path):
    """Return the k with the best silhouette score."""
    limit = len(vectors) - 1 if method == "hyper2vec" else len(vectors) // 2
    ks = range(2, min(MAX_K, limit) + 1)
    models = [fit(vectors, k) for k in ks]
    inertias = [model.inertia_ for model in models]
    silhouettes = [silhouette_score(vectors, model.labels_) for model in models]

    best = int(np.argmax(silhouettes))
    if method == "node2vec":
        best += 1  # Known bug, see #5: one more cluster than the best score suggests.
    elbow = None
    if method != "hyper2vec":
        elbow = KneeLocator(list(ks), inertias, curve="convex", direction="decreasing").elbow
    plots.draw_k_selection(ks, inertias, silhouettes, ks[best], elbow, plot_path)
    return ks[best]


def neighbour_graph(nodes, vectors):
    """Join every node to its nine nearest neighbours in the embedding."""
    _, indices = NearestNeighbors(n_neighbors=10).fit(vectors).kneighbors(vectors)
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    for i, neighbours in enumerate(indices):
        graph.add_edges_from((nodes[i], nodes[j]) for j in neighbours[1:])
    return graph


def cluster(method):
    started = time.time()
    folder = files.KMEANS_FOLDERS[method]
    folder.mkdir(parents=True, exist_ok=True)
    embeddings = files.load_pickle(files.embeddings_path(method))
    nodes, vectors = list(embeddings), np.array(list(embeddings.values()))

    plot_name = "clustering_metrics.png" if method == "hyper2vec" else "elbow_plot.png"
    k = choose_k(vectors, method, folder / plot_name)
    clustering_started = time.time()
    model = fit(vectors, k)
    clustering_time = time.time() - clustering_started
    partition = {node: int(label) for node, label in zip(nodes, model.labels_)}
    Scorer.of_pipeline().record(f"kmeans {method}", partition)
    sizes = {label: int((model.labels_ == label).sum()) for label in partition.values()}

    if method == "hyper2vec":
        # Earlier files stay in the folder, and all of them become seeds. See #5.
        now = files.timestamp()
        files.save_json(partition, folder / f"hyper2vec_kmeans_partition_{now}.json")
        metadata = {
            "inertia": model.inertia_,
            "silhouette_score": silhouette_score(vectors, model.labels_),
            "cluster_sizes": sizes,
            "num_clusters": k,
            "method": "hyper2vec_kmeans",
            "embedding_method": "hyper2vec",
            "clustering_method": "kmeans",
            "optimal_k": k,
            "total_nodes": len(nodes),
            "embedding_dimension": vectors.shape[1],
        }
        files.save_json(metadata, folder / f"hyper2vec_kmeans_metadata_{now}.json")
    else:
        files.save_json(partition, folder / "partition.json", indent=None)
        # The labels are in the order of the embeddings, without node IDs. See #5.
        np.save(folder / "cluster_labels.npy", model.labels_)
        summary = {"num_clusters": k, "cluster_sizes": sizes, "total_nodes": len(nodes)}
        files.save_json(summary, folder / "cluster_summary.json")
        # This scores the clusters on a graph made from the same embeddings, so it
        # says nothing about the hypergraph.
        graph = neighbour_graph(nodes, vectors)
        plots.draw_partition(
            graph, partition, folder / "cluster_visualization.png", f"k-means, {method}"
        )
        files.append_result(
            "partitions_scores.csv",
            {
                "algorithm": "kmeans" if method == "node2vec" else "deepwalk-kmeans",
                "dataset": files.embeddings_path(method).name,
                "num_clusters": k,
                "modularity": community_louvain.modularity(partition, graph),
                "ami": -1,  # Not computed here. See metrics.csv.
                "clustering_time": clustering_time,
                "total_runtime": time.time() - started,
                "num_nodes": graph.number_of_nodes(),
                "num_edges": graph.number_of_edges(),
                **files.date_and_time(),
            },
        )
    print(f"Clustered {len(nodes)} nodes into {k} clusters")
