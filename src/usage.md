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

This downloads the dataset, checks it, saves it as `src/data/dataset.txt`, and prints its licence and the papers to cite. The other choices are `contact-high-school` and `senate-bills`.

To use your own data, create `src/data/dataset.txt` yourself, with one hyperedge per line, as whole-number node IDs separated by commas.

When you switch to another dataset, delete the whole `src/data` folder first. The later steps otherwise reuse clusters from the previous dataset.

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

## 5. Replacements for the Old Scripts

| Old command, after `python -m scripts.` | New command, after `ec-h-louvain` |
|---|---|
| `download_dataset <name>` | `download <name>` |
| `hypergraph.generate_hypergraph` | `hypergraph` (`--input` still works; `--output-dir` is gone) |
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
