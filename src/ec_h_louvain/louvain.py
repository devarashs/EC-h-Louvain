"""Find communities with Louvain, with and without a starting partition."""

import json
import sys
import time

import community as community_louvain
import networkx as nx
import numpy as np

from ec_h_louvain import files, plots
from ec_h_louvain.hypergraph import parse, two_section_graph
from ec_h_louvain.metrics import Scorer


def weighted_modularity(partition, hypergraph):
    """Modularity of the weighted 2-section graph, computed from the hyperedges.

    The results call this "hypergraph modularity", but it equals graph modularity.
    """
    communities = set(partition.values())
    internal = dict.fromkeys(communities, 0)
    degree = dict.fromkeys(communities, 0)
    total = 0
    for nodes in hypergraph.values():
        if len(nodes) < 2:
            continue
        total += len(nodes) * (len(nodes) - 1)
        labels = [partition[str(node)] for node in nodes]
        for label in set(labels):
            count = labels.count(label)
            internal[label] += count * (count - 1)
            degree[label] += count * (len(nodes) - 1)
    modularity = 0
    for c in communities:
        modularity += internal[c] - degree[c] ** 2 / total
    return modularity / total


def load_seeds(folder, node_type):
    """Yield the name and content of every partition file in a k-means folder.

    Known bugs, see #5: files from earlier runs and other datasets are included,
    and .npy labels are given to nodes 0, 1, 2... instead of the nodes they are for.
    """
    for path in sorted(folder.iterdir()):
        if "summary" in path.name or "metadata" in path.name:
            continue
        if path.suffix == ".npy":
            yield path.name, {i: int(label) for i, label in enumerate(np.load(path))}
        elif path.suffix == ".json":
            partition = json.loads(path.read_text())
            yield path.name, {node_type(node): label for node, label in partition.items()}


def leaderboard(algorithm, is_partition, nodes, edges, modularity, **extra):
    row = {
        "Algorithm": algorithm,
        "isPartition": is_partition,
        "Nodes": nodes,
        "Edges": edges,
        # Not comparable between methods: each uses its own graph. metrics.csv is.
        "Modularity": modularity,
    }
    files.append_result("leaderboard.csv", row | extra)


def run_seeded(method):
    """Run Louvain once from every k-means partition of a method."""
    started = time.time()
    if method == "hyper2vec":
        hypergraph = files.load_pickle(files.HYPERGRAPH)
        hyperedges = ([str(node) for node in nodes] for nodes in hypergraph.values())
        graph, node_type = two_section_graph(hyperedges, weighted=True), str
    else:
        graph, node_type = files.load_pickle(files.TWO_SECTION_GRAPH), int
    nodes, edges = graph.number_of_nodes(), graph.number_of_edges()
    plot_folder = files.PLOTS / f"ec_louvain_{method}"

    scorer = Scorer.of_pipeline()
    best, best_score = None, -1
    for seed_name, seed in load_seeds(files.KMEANS_FOLDERS[method], node_type):
        for node in graph:
            seed.setdefault(node, 0)  # Hides seeds that belong to other nodes, see #5.
        clustering_started = time.time()
        partition = community_louvain.best_partition(graph, partition=seed)
        clustering_time = time.time() - clustering_started
        score = modularity = community_louvain.modularity(partition, graph)

        now = files.timestamp()
        num_clusters = len(set(partition.values()))
        if method == "hyper2vec":
            # The seed's name keeps runs within the same second apart.
            name = f"ec_louvain_hyper2vec_result_{seed_name}_{now}"
            files.save_json(partition, files.PARTITIONS / f"{name}.json")
            plots.draw_partition(graph, partition, plot_folder / f"{name}.png", seed_name)
            score = weighted_modularity(partition, hypergraph)
            algorithm = f"ec_louvain_hyper2vec_{seed_name}"
            # One column more than the other rows of the leaderboard have.
            leaderboard(algorithm, "Yes", nodes, edges, modularity, Hypergraph_Modularity=score)
            files.append_result(
                "hyper2vec_ec_louvain_detailed.csv",
                {
                    "algorithm": algorithm,
                    "dataset": files.HYPERGRAPH.name,
                    "num_clusters": num_clusters,
                    "graph_modularity": modularity,
                    "hypergraph_modularity": score,
                    "clustering_time": clustering_time,
                    "total_runtime": time.time() - started,
                    "num_nodes": nodes,
                    "num_edges": edges,
                    "num_hyperedges": len(hypergraph),
                    "initial_partition": seed_name,
                    **files.date_and_time(),
                },
            )
        else:
            files.save_json(partition, files.PARTITIONS / f"ec_louvain_result_{seed_name}_{now}.json")
            label = {"node2vec": "Node2Vec+kmeans", "deepwalk": "deepwalk+kmeans"}[method]
            leaderboard("EC-Louvain", label, nodes, edges, modularity)
            files.append_result(
                "louvain_scores.csv",
                {
                    "algorithm": f"ec_louvain_{seed_name}-{method}",
                    "dataset": files.TWO_SECTION_GRAPH.name,
                    "num_clusters": num_clusters,
                    "modularity": modularity,
                    "clustering_time": clustering_time,
                    "total_runtime": time.time() - started,
                    "num_nodes": nodes,
                    "num_edges": edges,
                    "initial_partition": seed_name,
                    **files.date_and_time(),
                },
            )
        scorer.record(f"ec-louvain {method} from {seed_name}", partition)
        print(f"{seed_name}: {num_clusters} communities, modularity {modularity:.4f}")
        if score > best_score:
            best, best_score = partition, score

    if best is None:
        sys.exit(f"Error: no partitions in {files.KMEANS_FOLDERS[method]}. Run kmeans first.")
    if method == "hyper2vec":
        files.save_json(best, files.PARTITIONS / "ec_louvain_hyper2vec_best_partition.json")
    else:
        plots.draw_partition(
            graph, best, plot_folder / f"ec_louvain_best_{files.timestamp()}.png", f"EC-Louvain, {method}"
        )


def run_unseeded():
    """Run Louvain on the 2-section graph without a starting partition."""
    # A node that is listed twice in a hyperedge gets an edge to itself here, but
    # not in the other steps, which read the hypergraph after removing repeats.
    graph = two_section_graph(parse(files.DATASET), weighted=False)
    folder = files.PLOTS / "pure_louvin"
    folder.mkdir(parents=True, exist_ok=True)
    nx.write_edgelist(graph, folder / "projected_graph.edgelist", data=False)
    nx.write_graphml(graph, folder / "projected_graph.graphml")

    partition = community_louvain.best_partition(graph)
    modularity = community_louvain.modularity(partition, graph)
    plots.draw_partition(graph, partition, folder / "communities.png", "Louvain")
    Scorer.of_pipeline().record("louvain", partition)
    files.append_result("pure_louvain_scores.csv", {"Modularity_qC": modularity})
    leaderboard("pure_louvain", "-1", graph.number_of_nodes(), graph.number_of_edges(), modularity)
    print(f"{len(set(partition.values()))} communities, modularity {modularity:.4f}")


def run_h_louvain():
    """Run the external h-louvain package, without a starting partition."""
    sys.path.append("h-louvain")
    try:
        from h_louvain import hLouvain, load_ABCDH_from_file
    except ModuleNotFoundError as error:
        sys.exit(f"Error: {error}. See usage.md for how to get h-louvain.")

    hypergraph = load_ABCDH_from_file(files.DATASET)
    alphas = [0.5, 1, 0.5, 0.7, 0.8, 1]
    options = {"change_mode": "communities", "change_frequency": 0.5}
    communities, modularity, alphas_out = hLouvain(
        hypergraph, hmod_tau="infinity"
    ).h_louvain_community(alphas=alphas, **options)

    partition = {node: i for i, nodes in enumerate(communities) for node in nodes}
    Scorer.of_pipeline().record("h-louvain", partition)
    nodes, edges = len(list(hypergraph.nodes())), len(list(hypergraph.edges()))
    leaderboard("hLouvain", "-1", nodes, edges, modularity)
    files.append_result(
        "hLouvain_scores.csv",
        {
            "Modularity_qC": modularity,
            "Output_Alphas": str(alphas_out),
            "Alphas_Config": str(alphas),
            "Change_Mode": options["change_mode"],
            "Change_Frequency": options["change_frequency"],
        },
    )
    folder = files.PLOTS / "h_louvain_pure"
    plots.draw_hypergraph(hypergraph, [], folder / "hypergraph_structure.png")
    plots.draw_hypergraph(hypergraph, communities, folder / "hypergraph_communities.png")
    print(f"{len(communities)} communities, modularity {modularity:.4f}")
