"""Command line. Run every command from the folder that holds data/ and results/.

The experiment is the exception: run it from the repository folder.
"""

import argparse
import json
import sys
from pathlib import Path

from ec_h_louvain import datasets, files

METHODS = ["node2vec", "deepwalk", "hyper2vec"]
ALGORITHMS = ["louvain", "h-louvain-strict", "h-louvain-quadratic"]


def main():
    parser = argparse.ArgumentParser(prog="ec-h-louvain", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download a dataset to data/dataset.txt")
    download.add_argument("name", choices=datasets.DATASETS)
    commands.add_parser("hypergraph", help="read data/dataset.txt")
    commands.add_parser("two-section", help="build the unweighted 2-section graph")
    for name, text in (
        ("embed", "turn the nodes into vectors"),
        ("kmeans", "cluster the vectors"),
        ("ec-louvain", "run graph Louvain from the clusters"),
    ):
        commands.add_parser(name, help=text).add_argument("method", choices=METHODS)
    commands.add_parser("louvain", help="run graph Louvain without clusters")
    commands.add_parser("h-louvain", help="run the external h-louvain package without clusters")

    score = commands.add_parser("score", help="score saved partitions on all metrics")
    score.add_argument("partitions", nargs="+", type=Path, help="JSON files: node to community")
    score.add_argument(
        "--dataset", choices=datasets.DATASETS, help="use this instead of data/dataset.txt"
    )
    score.add_argument("--output", default="metrics.csv", help="file in results/ to add to")

    experiment = commands.add_parser("experiment", help="run the experiment of experiments/PLAN.md")
    experiment.add_argument(
        "step",
        choices=["starts", "run", "summary", "unplanned"],
        help="make starting partitions, or use them",
    )
    experiment.add_argument("algorithm", nargs="?", choices=ALGORITHMS, default="louvain")
    experiment.add_argument("--folder", type=Path, default=Path("experiments"))
    experiment.add_argument(
        "--runs", type=int, default=30, help="runs per arm, for starts and unplanned"
    )

    arguments = parser.parse_args()
    try:
        run(arguments)
    except FileNotFoundError as error:
        sys.exit(f"Error: {error.filename} not found. Run the earlier steps first, see usage.md.")
    except (datasets.DatasetError, files.StaleFileError, ValueError) as error:
        sys.exit(f"Error: {error}")


def run(arguments):
    # Imported here because some of the libraries take seconds to load.
    match arguments.command:
        case "download":
            datasets.download(arguments.name)
        case "hypergraph" | "two-section":
            from ec_h_louvain import hypergraph

            if arguments.command == "hypergraph":
                hypergraph.build_hypergraph()
            else:
                hypergraph.build_two_section_graph()
        case "embed":
            from ec_h_louvain import embeddings

            embeddings.embed(arguments.method)
        case "kmeans":
            from ec_h_louvain import clustering

            clustering.cluster(arguments.method)
        case "ec-louvain" | "louvain" | "h-louvain":
            from ec_h_louvain import louvain

            if arguments.command == "ec-louvain":
                louvain.run_seeded(arguments.method)
            elif arguments.command == "louvain":
                louvain.run_unseeded()
            else:
                louvain.run_h_louvain()
        case "experiment":
            from ec_h_louvain import experiment

            if arguments.step == "starts":
                experiment.write_starts(arguments.folder, arguments.runs)
            elif arguments.step == "unplanned":
                experiment.write_unplanned(arguments.folder, arguments.runs)
            elif arguments.step == "run":
                experiment.write_runs(arguments.folder, arguments.algorithm)
            else:
                experiment.write_summary(arguments.folder, arguments.algorithm)
        case "score":
            from ec_h_louvain.metrics import Scorer

            name = arguments.dataset
            scorer = Scorer.of_dataset(name) if name else Scorer.of_pipeline()
            for path in arguments.partitions:
                scorer.record(path.name, json.loads(path.read_text()), arguments.output)
