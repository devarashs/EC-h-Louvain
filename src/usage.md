# EC-h-Louvain Usage Guide

This guide explains how to set up your environment and run the pipeline. What it does and does not implement is listed in the [README](../README.md).

## 1. Install the Dependencies

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run this in the repository folder:

```bash
uv sync
```

It creates a `.venv` with Python 3.12, the exact versions from `uv.lock`, and the `ec-h-louvain` command. You can activate that environment, or put `uv run` in front of each command below, for example `uv run ec-h-louvain hypergraph`.

Run every other command in this guide from the `src` folder. The command reads and writes `data/` and `results/` in the folder where you run it. `ec-h-louvain --help` lists all steps.

## 2. Get a Dataset

```bash
ec-h-louvain download contact-primary-school
```

This downloads the dataset and its known labels, checks them, saves the dataset as `src/data/dataset.txt`, and prints its licence and the papers to cite. The other choices are `contact-high-school` and `senate-bills`.

To use your own data, create `src/data/dataset.txt` yourself, with one hyperedge per line, as whole-number node IDs separated by commas.

To switch to another dataset, delete `src/data/dataset.txt`, download the new one, and run all steps again. A step refuses to use files that were made from another dataset.

## 3. Get h-Louvain (Optional)

Only the h-Louvain comparison in section 4.3 needs this. The [h-louvain](https://github.com/pawelwm/h-louvain) repository declares no licence, so its code is not included here. To fetch it yourself, at the commit the datasets also come from:

```bash
git clone https://github.com/pawelwm/h-louvain h-louvain
git -C h-louvain checkout cd68d7915dfb295e8a8ac0ef7c2c09524c3c2d8c
```

## 4. Run the Pipeline

To run every step in this section, in order (this needs [PowerShell](https://learn.microsoft.com/powershell/scripting/install/installing-powershell); on Windows you can use `powershell -ExecutionPolicy Bypass -File run-test.ps1`):

```bash
pwsh run-test.ps1
```

It skips h-Louvain if you did not fetch it. Each run appends rows to the CSV files in `src/results`.

In all three pipelines, "EC-Louvain" is graph Louvain on the 2-section graph, started from the k-means clusters.

### 4.1 Hyper2Vec Pipeline

Hyper2Vec walks on the hypergraph itself, while Node2Vec and DeepWalk walk on the 2-section graph. Its Louvain step also uses edge weights, which the other two do not, so its higher modularity values cannot be compared with theirs.

```bash
ec-h-louvain hypergraph
ec-h-louvain embed hyper2vec
ec-h-louvain kmeans hyper2vec
ec-h-louvain ec-louvain hyper2vec
```

The last step writes six values per row to the five-column `leaderboard.csv`.

### 4.2 Node2Vec and DeepWalk Pipelines

```bash
ec-h-louvain hypergraph
ec-h-louvain two-section
ec-h-louvain embed node2vec
ec-h-louvain kmeans node2vec
ec-h-louvain ec-louvain node2vec
```

For DeepWalk, replace `node2vec` with `deepwalk` in the last three commands.

### 4.3 Comparisons without Embeddings

To run Louvain on the 2-section graph, or h-Louvain (see section 3 first), without a starting partition:

```bash
ec-h-louvain louvain
ec-h-louvain h-louvain
```

## 5. Compare the Results

Use `results/metrics.csv` to compare methods. Every partition gets a row with the same scores, whichever method found it:

| Column | Score |
|---|---|
| `weighted_modularity` | Modularity of the 2-section graph; the weight of an edge is the number of shared hyperedges |
| `unweighted_modularity` | The same without weights |
| `strict_modularity` | Hypergraph modularity that counts a hyperedge if all its nodes are in one community |
| `majority_modularity` | Counts a hyperedge fully if more than half of its nodes are in one community |
| `linear_modularity` | Counts such a hyperedge by the share of its nodes in that community |
| `ami`, `ari` | Agreement with the known labels (classrooms or parties): 1 is perfect, about 0 is chance. Empty for your own data |

Compare within one column, not between columns. The hypergraph scores follow [Kamiński et al., 2024](https://doi.org/10.1093/comnet/cnae041). Do not compare rows of `leaderboard.csv`: each method is scored there on its own graph.

To score saved partitions (JSON files that map nodes to communities):

```bash
ec-h-louvain score data/partitions/kmeans/partition.json
```

`src/results/archive_metrics.csv` holds these scores for the partitions of July 2025 in `archive/`.

## 6. Run the Experiment

The experiment runs every arm 30 times on the three datasets, as laid down in [`experiments/PLAN.md`](../experiments/PLAN.md). It does not use `data/` or `results/`. Run it from the repository folder:

```bash
ec-h-louvain experiment starts       # train the embeddings and cluster them: starts.csv
ec-h-louvain experiment run louvain  # run Louvain from them, and summarise
ec-h-louvain experiment run h-louvain-strict
ec-h-louvain experiment run h-louvain-quadratic
ec-h-louvain experiment unplanned    # two later checks of h-Louvain, not in the plan
```

It uses four processes. The files go to `experiments/`, or to another folder with `--folder`:

| File | Content |
|---|---|
| `starts.csv` | One row per run, embedding and rule for k: the starting clusters, in order of node ID, and the time they took |
| `<algorithm>/runs.csv` | One row per run and arm: seed, scores and times |
| `<algorithm>/summary.csv` | Mean, 95% interval, standard deviation and maximum of each arm |
| `<algorithm>/comparisons.csv` | The planned comparisons, with intervals, p-values and verdicts |

The same seeds give the same files on the same computer, except for the times. On another processor or with other library versions, the embeddings can differ in the last digits, and so can the clusters. `experiment run` can use the committed `starts.csv`, so it does not depend on that. `experiment summary` makes the last two files again from `runs.csv`.

To run this project's h-Louvain on your own hypergraph, use it from Python. The [module](ec_h_louvain/h_louvain.py) says what comes from the paper and what does not:

```python
from ec_h_louvain.h_louvain import HLouvain

method = HLouvain([[1, 2, 3], [2, 3], [4, 5, 6], [5, 6], [3, 4]], variant="quadratic")
method.run(seed=1)  # from single nodes
method.run(start={1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1}, seed=1)
```

## 7. Replacements for the Old Scripts

| Old command, after `python -m scripts.` | New command, after `ec-h-louvain` |
|---|---|
| `download_dataset <name>` | `download <name>` |
| `hypergraph.generate_hypergraph` | `hypergraph` (always reads `data/dataset.txt`; `--input` and `--output-dir` are gone) |
| `hypergraph.generate_2_section_graph` | `two-section` |
| `vector.create_Node2Vec_embeddings` | `embed node2vec` |
| `vector.create_deepwalk_embeddings` | `embed deepwalk` |
| `vector.create_hyper2vec_embeddings` | `embed hyper2vec` |
| `partition.node2vec_kmeans_partition` | `kmeans node2vec` |
| `partition.deepwalk_kmeans_partition` | `kmeans deepwalk` |
| `partition.hyper2vec_kmeans_partition` | `kmeans hyper2vec` |
| `community-detection.run-ec-louvain_node2vec` | `ec-louvain node2vec` |
| `community-detection.run-ec-louvain_deepwalk` | `ec-louvain deepwalk` |
| `community-detection.run-ec-louvain_hyper2vec` | `ec-louvain hyper2vec` |
| `community-detection.run-h-louvain` | `h-louvain` |
| `community-detection.run-louvain` | `louvain` |
| `community-detection.run-louvain_node2vec` and `run-louvain_deepwalk` | `louvain`. They used no embedding: both ran plain Louvain and differed only in a label. The score now goes to `pure_louvain_scores.csv`, not `louvain_scores.csv`. |
