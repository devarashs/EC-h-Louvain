"""Run the whole pipeline, except h-Louvain, on a tiny made-up dataset."""

import csv
import json
import os
import random
import shutil
import subprocess
from pathlib import Path

from sklearn.metrics import adjusted_rand_score

SRC = Path(__file__).resolve().parents[1] / "src"
NODES = range(1, 41)
GROUPS = {str(node): (node - 1) // 10 for node in NODES}

# Python imports a module of this name on startup, also in the worker processes of
# node2vec. Word2Vec trains in several threads, so runs still differ a little.
SEED_EVERY_PROCESS = "import random, numpy\nrandom.seed(0)\nnumpy.random.seed(0)\n"


def write_dataset(path):
    """Four groups of ten nodes, with a few hyperedges between the groups."""
    rng = random.Random(1)
    hyperedges = [
        rng.sample(range(first, first + 10), rng.choice([2, 3, 4]))
        for first in (1, 11, 21, 31)
        for _ in range(60)
    ]
    hyperedges += [rng.sample(NODES, 2) for _ in range(15)]
    path.parent.mkdir(parents=True)
    path.write_text("".join(",".join(map(str, h)) + "\n" for h in hyperedges))


def test_pipeline_runs_end_to_end(tmp_path):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    assert shell, "This test needs PowerShell to run src/run-test.ps1"

    # A copy, so that nothing is appended to the result files in the repository.
    src = tmp_path / "src"
    shutil.copytree(
        SRC, src, ignore=shutil.ignore_patterns("data", "results", "h-louvain", "__pycache__")
    )
    write_dataset(src / "data" / "dataset.txt")
    seeds = tmp_path / "seeds"
    seeds.mkdir()
    (seeds / "sitecustomize.py").write_text(SEED_EVERY_PROCESS)
    run = subprocess.run(
        [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "run-test.ps1"],
        cwd=src,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
        env=os.environ | {"PYTHONPATH": str(seeds), "PYTHONHASHSEED": "0"},
    )
    assert run.returncode == 0, run.stdout[-5000:]
    assert "Skipped: h-louvain" in run.stdout

    # Several scripts print an error and still exit with 0, so check the results.
    with open(src / "results" / "leaderboard.csv", newline="") as f:
        rows = list(csv.reader(f))[1:]
    # Every Louvain arm writes its own rows; Node2Vec and DeepWalk write two each.
    arms = [
        row[1] if row[0] == "EC-Louvain" else row[0].split("_hyper2vec_kmeans")[0]
        for row in rows
    ]
    assert arms == ["Node2Vec+kmeans"] * 2 + ["deepwalk+kmeans"] * 2 + [
        "ec_louvain_hyper2vec",
        "pure_louvain",
    ], run.stdout[-5000:]
    for row in rows:
        assert int(row[2]) == len(NODES)
        assert 0.4 < float(row[4]) < 0.8

    partitions = src / "data" / "partitions"
    best = json.loads((partitions / "ec_louvain_hyper2vec_best_partition.json").read_text())
    assert set(best) == set(GROUPS)

    # Louvain finds the groups even from bad clusters, so check the clusters
    # themselves. The score is 1 for a perfect match and about 0 for chance.
    for method in ("kmeans", "deepwalk_kmeans", "hyper2vec_kmeans"):
        (path,) = (partitions / method).glob("*partition*.json")
        clusters = json.loads(path.read_text())
        assert set(clusters) == set(GROUPS)
        score = adjusted_rand_score([GROUPS[n] for n in clusters], list(clusters.values()))
        print(f"{method}: {score:.2f}")
        assert score > 0.6, f"{method} does not find the groups"
