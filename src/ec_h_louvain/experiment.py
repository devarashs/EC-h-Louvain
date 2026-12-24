"""The experiment of experiments/PLAN.md: seeded runs of every arm, and their summary.

The starting partitions are made once and kept in starts.csv, so that every algorithm
starts from the same ones. The same seeds give the same rows, apart from the times.
"""

import csv
import hashlib
import multiprocessing
import os
import time
from collections import defaultdict

import community as community_louvain
import numpy as np

from ec_h_louvain import comparisons, datasets, walks
from ec_h_louvain.h_louvain import HLouvain
from ec_h_louvain.hypergraph import parse, two_section_graph
from ec_h_louvain.metrics import Scorer, hypergraph_modularity

MASTER_SEED = 2024
RUNS = 30
PROCESSES = 4

EMBEDDINGS = {"deepwalk": walks.deepwalk, "hyper2vec": walks.hyper2vec}
SILHOUETTE_KS = range(2, 21)
FIXED_K = 30

METRICS = [
    "num_clusters",
    "weighted_modularity",
    "unweighted_modularity",
    "strict_modularity",
    "majority_modularity",
    "linear_modularity",
    "quadratic_modularity",
    "ami",
    "ari",
]


def seed_for(*step):
    """An independent seed for a random step, for example (dataset, run, "word2vec")."""
    text = "/".join(map(str, (MASTER_SEED, *step)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def rng_for(*step):
    return np.random.default_rng(seed_for(*step))


def clean(hyperedges):
    """Sorted hyperedges without repeated nodes, and without those of a single node."""
    return [nodes for nodes in (sorted(set(edge)) for edge in hyperedges) if len(nodes) > 1]


# Starting partitions


def embed(method, hyperedges, num_nodes, step, per_node=200, length=30):
    """One vector per node. `hyperedges` hold node numbers from 0."""
    from gensim.models import Word2Vec

    walked = EMBEDDINGS[method](hyperedges, num_nodes, per_node, length, rng_for(*step, "walks"))
    model = Word2Vec(
        [list(map(str, walk)) for walk in walked.tolist()],
        vector_size=128,
        window=10,
        min_count=1,
        workers=1,
        sg=1,
        hs=0,
        negative=5,
        epochs=5,
        seed=seed_for(*step, "word2vec"),
    )
    return np.array([model.wv[str(node)] for node in range(num_nodes)])


def cluster(vectors, step):
    """k-means labels for each rule to choose k, with the time each one took."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    def fit(k):
        return KMeans(k, n_init=10, random_state=seed_for(*step, "kmeans", k)).fit(vectors).labels_

    started = time.perf_counter()
    candidates = [fit(k) for k in SILHOUETTE_KS if k < len(vectors)]
    best = max(candidates, key=lambda labels: silhouette_score(vectors, labels))
    chosen = time.perf_counter()
    fixed = fit(min(FIXED_K, len(vectors)))
    return {
        "silhouette": (best, chosen - started),
        f"k{FIXED_K}": (fixed, time.perf_counter() - chosen),
    }


def make_starts(name, hyperedges, run):
    """The rows of starts.csv for one run. Labels are in order of node ID."""
    nodes = sorted({node for edge in hyperedges for node in edge})
    number = {node: i for i, node in enumerate(nodes)}
    numbered = [[number[node] for node in edge] for edge in hyperedges]
    rows = []
    for method in EMBEDDINGS:
        step = (name, run, method)
        started = time.perf_counter()
        vectors = embed(method, numbered, len(nodes), step)
        embedding_seconds = time.perf_counter() - started
        for rule, (labels, seconds) in cluster(vectors, step).items():
            rows.append(
                {
                    "dataset": name,
                    "run": run,
                    "embedding": method,
                    "k_rule": rule,
                    "embedding_seconds": round(embedding_seconds, 3),
                    "clustering_seconds": round(seconds, 3),
                    "labels": " ".join(map(str, labels)),
                }
            )
    return rows


# Algorithms


class GraphLouvain:
    """python-louvain on the weighted 2-section graph."""

    primary = "weighted_modularity"

    def __init__(self, hyperedges):
        self.graph = two_section_graph(hyperedges, weighted=True)

    def run(self, start, seed):
        return community_louvain.best_partition(self.graph, partition=start, random_state=seed)


class StrictHLouvain:
    """h-Louvain on the hypergraph, with the settings of the plan."""

    variant = "strict"
    primary = "strict_modularity"

    def __init__(self, hyperedges):
        self.method = HLouvain(hyperedges, self.variant, p_b=0.5, p_c=0.5)

    def run(self, start, seed):
        return self.method.run(start, seed)


class QuadraticHLouvain(StrictHLouvain):
    variant = "quadratic"
    primary = "quadratic_modularity"


ALGORITHMS = {
    "louvain": GraphLouvain,
    "h-louvain-strict": StrictHLouvain,
    "h-louvain-quadratic": QuadraticHLouvain,
}


def arms(name, nodes, run, starts):
    """Every arm of one run: its name, its starting partition and its row of starts.csv, if any."""
    yield "unseeded", None, {}
    for row in starts:
        arm = f"{row['embedding']}-{row['k_rule']}"
        labels = [int(label) for label in row["labels"].split()]
        yield arm, dict(zip(nodes, labels, strict=True)), row
        shuffled = rng_for(name, run, arm, "shuffle").permutation(labels).tolist()
        yield f"{arm}-shuffled", dict(zip(nodes, shuffled, strict=True)), {}


def run_arms(algorithm, name, hyperedges, scorer, run, starts):
    """One row per arm, for one run on one dataset."""
    nodes = sorted({node for edge in hyperedges for node in edge})
    method = ALGORITHMS[algorithm](hyperedges)
    rows = []
    for arm, start, source in arms(name, nodes, run, starts):
        seed = seed_for(name, run, arm, algorithm)
        started = time.perf_counter()
        partition = method.run(start, seed)
        seconds = time.perf_counter() - started
        scores = scorer.score(partition)
        scores["quadratic_modularity"] = hypergraph_modularity(partition, hyperedges, "quadratic")
        rows.append(
            {
                "algorithm": algorithm,
                "dataset": name,
                "run": run,
                "arm": arm,
                "seed": seed,
                "start_clusters": len(set(start.values())) if start else len(nodes),
                # Adding in another order changes the last digits, so leave them out.
                **{metric: _rounded(scores[metric]) for metric in METRICS},
                "embedding_seconds": source.get("embedding_seconds", 0),
                "clustering_seconds": source.get("clustering_seconds", 0),
                "algorithm_seconds": round(seconds, 3),
            }
        )
    return rows


def _rounded(value):
    return round(value, 9) if isinstance(value, float) else value


# Checks that were not in the plan, made after its results were known


def run_unplanned(name, hyperedges, scorer, run):
    """h-Louvain from the first level of graph Louvain, and from single nodes at a high alpha.

    The first shows what a cheap start does. The second shows whether clusters help only
    because h-Louvain then starts at a higher alpha: 0.875 is its value for 30 clusters.
    """
    graph = two_section_graph(hyperedges, weighted=True)
    rows = []
    for algorithm in ("h-louvain-strict", "h-louvain-quadratic"):
        method = ALGORITHMS[algorithm](hyperedges).method
        for arm in ("graph-louvain-level-1", "single-nodes-alpha-0.875"):
            seed = seed_for(name, run, arm, algorithm)
            started, start, min_alpha = time.perf_counter(), None, 0.875
            if arm == "graph-louvain-level-1":
                levels = community_louvain.generate_dendrogram(graph, random_state=seed)
                start, min_alpha = levels[0], 0.0
            start_seconds = time.perf_counter() - started
            partition = method.run(start, seed, min_alpha)
            seconds = time.perf_counter() - started - start_seconds
            scores = scorer.score(partition)
            scores["quadratic_modularity"] = hypergraph_modularity(
                partition, hyperedges, "quadratic"
            )
            rows.append(
                {
                    "algorithm": algorithm,
                    "dataset": name,
                    "run": run,
                    "arm": arm,
                    "seed": seed,
                    "start_clusters": len(set(start.values())) if start else len(graph),
                    **{metric: _rounded(scores[metric]) for metric in METRICS},
                    "start_seconds": round(start_seconds, 3),
                    "algorithm_seconds": round(seconds, 3),
                }
            )
    return rows


def summarise_unplanned(rows, planned):
    """Differences from the planned `unseeded` arm, with intervals but without tests."""
    values = defaultdict(list)
    for row in (*planned, *rows):
        metric = ALGORITHMS[row["algorithm"]].primary
        values[row["algorithm"], row["dataset"], row["arm"]].append(float(row[metric]))
    summary = []
    for key in dict.fromkeys((row["algorithm"], row["dataset"], row["arm"]) for row in rows):
        sample, unseeded = values[key], values[*key[:2], "unseeded"]
        rng = rng_for("unplanned", *key)
        difference, low, high, _ = comparisons.compare(sample, unseeded, rng, paired=False)
        summary.append(
            {
                **dict(zip(("algorithm", "dataset", "arm"), key)),
                "metric": ALGORITHMS[key[0]].primary,
                "runs": len(sample),
                "mean": f"{np.mean(sample):.6f}",
                "unseeded": f"{np.mean(unseeded):.6f}",
                "difference": f"{difference:.6f}",
                "low": f"{low:.6f}",
                "high": f"{high:.6f}",
            }
        )
    return summary


# Files and processes


def _starts_task(task):
    name, run = task
    return make_starts(name, clean(parse(datasets.dataset_path(name))), run)


def _runs_task(task):
    algorithm, name, run, starts = task
    scorer = Scorer.of_dataset(name)
    return run_arms(algorithm, name, clean(parse(datasets.dataset_path(name))), scorer, run, starts)


def _unplanned_task(task):
    name, run = task
    scorer = Scorer.of_dataset(name)
    return run_unplanned(name, clean(parse(datasets.dataset_path(name))), scorer, run)


def _in_parallel(function, tasks):
    # The processes read this when they load numpy. One thread each keeps the load
    # low, and the results the same.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    started, rows = time.perf_counter(), []
    with multiprocessing.get_context("spawn").Pool(PROCESSES) as pool:
        for done, result in enumerate(pool.imap(function, tasks), start=1):
            rows += result
            print(f"{done}/{len(tasks)} after {time.perf_counter() - started:.0f} s", flush=True)
    return rows


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _fetch_datasets():
    for name in datasets.DATASETS:
        datasets.dataset_path(name)
        datasets.labels(name)


def write_starts(folder, runs=RUNS):
    _fetch_datasets()
    tasks = [(name, run) for name in datasets.DATASETS for run in range(runs)]
    _write(folder / "starts.csv", _in_parallel(_starts_task, tasks))


def write_runs(folder, algorithm):
    _fetch_datasets()
    starts = defaultdict(list)
    for row in _read(folder / "starts.csv"):
        starts[row["dataset"], int(row["run"])].append(row)
    tasks = [(algorithm, *key, rows) for key, rows in starts.items()]
    _write(folder / algorithm / "runs.csv", _in_parallel(_runs_task, tasks))
    write_summary(folder, algorithm)


def write_unplanned(folder, runs=RUNS):
    """Needs the runs of both h-Louvain algorithms, to compare with."""
    planned = [
        row
        for algorithm in ("h-louvain-strict", "h-louvain-quadratic")
        for row in _read(folder / algorithm / "runs.csv")
    ]
    _fetch_datasets()
    tasks = [(name, run) for name in datasets.DATASETS for run in range(runs)]
    rows = _in_parallel(_unplanned_task, tasks)
    _write(folder / "unplanned" / "runs.csv", rows)
    _write(folder / "unplanned" / "summary.csv", summarise_unplanned(rows, planned))


# Summary


def _planned_comparisons(arm_names):
    """Pairs of arms, with the group for Holm's correction and whether they are paired."""
    for arm in arm_names:
        if arm == "unseeded" or arm.endswith("-shuffled"):
            continue
        yield ("main" if arm.endswith("-silhouette") else "other"), arm, "unseeded", False
        yield "other", arm, f"{arm}-shuffled", True


def summarise(rows):
    """Return the rows of summary.csv and comparisons.csv."""
    primary = ALGORITHMS[rows[0]["algorithm"]].primary
    values = defaultdict(list)
    for row in sorted(rows, key=lambda row: int(row["run"])):
        for metric in (*METRICS, "embedding_seconds", "clustering_seconds", "algorithm_seconds"):
            values[row["dataset"], row["arm"], metric].append(float(row[metric]))
    names = list(dict.fromkeys(row["dataset"] for row in rows))
    arm_names = list(dict.fromkeys(row["arm"] for row in rows))

    summary = []
    for (name, arm, metric), sample in values.items():
        rng = rng_for("summary", name, arm, metric)
        mean, low, high = comparisons.mean_interval(sample, rng)
        summary.append(
            {
                "dataset": name,
                "arm": arm,
                "metric": metric,
                "runs": len(sample),
                "mean": f"{mean:.6f}",
                "low": f"{low:.6f}",
                "high": f"{high:.6f}",
                "sd": f"{np.std(sample, ddof=1):.6f}",
                "max": f"{max(sample):.6f}",
            }
        )
    order = {metric: i for i, metric in enumerate([primary, "ami"])}
    summary.sort(
        key=lambda row: (names.index(row["dataset"]), order.get(row["metric"], 9), row["metric"])
    )

    results = []
    for metric in (primary, "ami"):
        tests = [
            (group, name, a, b, paired)
            for name in names
            for group, a, b, paired in _planned_comparisons(arm_names)
        ]
        found = [
            comparisons.compare(
                values[name, a, metric],
                values[name, b, metric],
                rng_for("comparison", name, a, b, metric),
                paired=paired,
            )
            for _, name, a, b, paired in tests
        ]
        for wanted in ("main", "other"):
            chosen = [i for i, test in enumerate(tests) if test[0] == wanted]
            corrected = comparisons.holm([found[i][3] for i in chosen])
            for i, p in zip(chosen, corrected):
                difference, low, high, raw = found[i]
                results.append(
                    {
                        "metric": metric,
                        "group": wanted,
                        "dataset": tests[i][1],
                        "arm": tests[i][2],
                        "against": tests[i][3],
                        "difference": f"{difference:.6f}",
                        "low": f"{low:.6f}",
                        "high": f"{high:.6f}",
                        "p": f"{raw:.4f}",
                        "p_holm": f"{p:.4f}",
                        "verdict": comparisons.verdict(metric, difference, low, high, p),
                    }
                )
    return summary, results


def write_summary(folder, algorithm):
    summary, results = summarise(_read(folder / algorithm / "runs.csv"))
    _write(folder / algorithm / "summary.csv", summary)
    _write(folder / algorithm / "comparisons.csv", results)
    for row in results:
        if row["group"] == "main":
            print(
                f"{row['metric']:22} {row['dataset']:23} {row['arm']:22} {row['difference']:>9} "
                f"[{row['low']}, {row['high']}]  p {row['p_holm']}  {row['verdict']}"
            )
