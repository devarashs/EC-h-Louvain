# EC-h-Louvain Usage Guide

This guide explains how to set up your environment and run the EC-h-Louvain pipeline.

## 1. Install the Dependencies

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run this in the repository folder:

```bash
uv sync
```

It creates a `.venv` with Python 3.12 and the exact versions from `uv.lock`. You can activate that environment, or put `uv run` in front of each command below, for example `uv run python -m scripts.hypergraph.generate_hypergraph`.

Run every other command in this guide from the `src` folder.

## 2. Get a Dataset

```bash
python -m scripts.download_dataset contact-primary-school
```

This downloads the dataset, checks it, saves it as `src/data/dataset.txt`, and prints its licence and the papers to cite. The other choices are `contact-high-school` and `senate-bills`.

To use your own data, create `src/data/dataset.txt` yourself, with one hyperedge per line, as whole-number node IDs separated by commas.

When you switch to another dataset, delete the whole `src/data` folder first. The scripts otherwise reuse clusters from the previous dataset.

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

### 4.1 Hyper2Vec Pipeline (Recommended for Hypergraphs)

**Why Hyper2Vec?** Unlike Node2Vec and DeepWalk which work on 2-section graphs and lose hypergraph structure, Hyper2Vec performs biased random walks directly on the hypergraph, preserving higher-order relationships and typically achieving better modularity.

Execute the following scripts in order to run **Hyper2Vec -> kmeans -> EC-Louvain**:

```bash
python -m scripts.hypergraph.generate_hypergraph
python -m scripts.vector.create_hyper2vec_embeddings
python -m scripts.partition.hyper2vec_kmeans_partition
python -m scripts.community-detection.run-ec-louvain_hyper2vec
```

### 4.2 Alternative Embedding Methods

Execute the following scripts in order to run node2vec -> kmeans -> EC-Louvain:

```bash
python -m scripts.hypergraph.generate_hypergraph
python -m scripts.hypergraph.generate_2_section_graph
python -m scripts.vector.create_Node2Vec_embeddings
python -m scripts.partition.node2vec_kmeans_partition
python -m scripts.community-detection.run-ec-louvain_node2vec
```

Execute the following scripts in order to run deepwalk -> kmeans -> EC-Louvain:

```bash
python -m scripts.hypergraph.generate_hypergraph
python -m scripts.hypergraph.generate_2_section_graph
python -m scripts.vector.create_deepwalk_embeddings
python -m scripts.partition.deepwalk_kmeans_partition
python -m scripts.community-detection.run-ec-louvain_deepwalk
```

Execute the following scripts in order to run **Hyper2Vec -> kmeans -> EC-Louvain** (RECOMMENDED for hypergraphs):

```bash
python -m scripts.hypergraph.generate_hypergraph
python -m scripts.vector.create_hyper2vec_embeddings
python -m scripts.partition.hyper2vec_kmeans_partition
python -m scripts.community-detection.run-ec-louvain_hyper2vec
```

### 4.3 Pure Algorithm Comparisons

Execute the following script to run pure h-louvain on hyperedges (see section 3 first):

```bash
python -m scripts.community-detection.run-h-louvain

```

Execute the following scripts in order to run pure louvain on hyperedges:

```bash
python -m scripts.community-detection.run-louvain

```

Each script performs a step in the EC-h-Louvain workflow.

---

Feel free to modify `dataset.txt` and experiment with your own data.
