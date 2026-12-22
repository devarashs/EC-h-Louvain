# EC-h-Louvain Usage Guide

This guide explains how to set up your environment and run the scripts. What they do and do not implement is listed in the [README](../README.md).

## 1. Create and Activate Conda Environment

```bash
conda create -n cde python=3.12.9
conda activate cde
```

## 2. Install Dependencies

Run every command in this guide from the `src` folder. `requirements.txt` misses two packages and allows versions that no longer work with the scripts, so add these:

```bash
pip install -r requirements.txt kneed seaborn "hypernetx==2.3.5" "pandas<3" "matplotlib<3.9"
```

## 3. Prepare the Dataset

- Create `src/data/dataset.txt`. It is not included; [DATASETS.md](../DATASETS.md) says where to get the datasets.
- Write one hyperedge per line, as whole-number node IDs separated by commas.
- When you switch to another dataset, delete everything else in `src/data` first. The scripts otherwise reuse clusters from the previous dataset.
- Each run appends rows to the CSV files in `src/results`. The Hyper2Vec script writes six values per row to the five-column `leaderboard.csv`.

## 4. Run the Pipeline

In all three pipelines, "EC-Louvain" is graph Louvain on the 2-section graph, started from the k-means clusters. `run-test.ps1` runs everything in this section, but does not stop when a step fails.

### 4.1 Hyper2Vec Pipeline

Hyper2Vec walks on the hypergraph itself, while Node2Vec and DeepWalk walk on the 2-section graph. Its Louvain step also uses edge weights, which the other two do not, so its higher modularity values cannot be compared with theirs.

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

### 4.3 Pure Algorithm Comparisons

To run h-Louvain without a seed, first put a copy of [h-louvain](https://github.com/pawelwm/h-louvain) in `src/h-louvain` and install `partition-igraph`, which it needs:

```bash
python -m scripts.community-detection.run-h-louvain
```

To run Louvain on the 2-section graph without a seed:

```bash
python -m scripts.community-detection.run-louvain
```

---

Feel free to modify `dataset.txt` and experiment with your own data.
