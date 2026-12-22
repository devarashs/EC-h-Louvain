# Results of 6 July 2025

A fixed copy of the result files in `src/results/` and of the partitions behind
them that git history still holds. `tests/test_golden_results.py` rescores the
partitions, so later changes can be compared with a known starting point. Do not
edit these files; put new results somewhere else.

These results are preliminary and have known problems. Most importantly, the
`Modularity` column of `leaderboard.csv` mixes three different scores (the
`graph` field below), so its rows cannot be ranked against each other.

## Contents

| Path | Content |
|---|---|
| `manifest.json` | Source commit and git blob ID of every file, and how each CSV row was checked |
| `results/` | The six CSV files, unchanged |
| `hyperedges/` | The three datasets, one hyperedge per line |
| `partitions/` | Partitions, as node to community |
| `embeddings/` | Two embeddings, needed to rebuild the graphs that the k-means scores used |

Every file is byte-identical to a blob that was already in history, so the
archive adds almost nothing to the size of a clone.

## Graphs

| `graph` | Built by | Used for |
|---|---|---|
| `two-section` | `generate_2_section_graph.py`, `run-louvain.py` | Node2Vec, DeepWalk and unseeded Louvain rows; no edge weights |
| `two-section-weighted` | `run-ec-louvain_hyper2vec.py` | Hyper2Vec rows; weight is the number of shared hyperedges |
| `embedding-10nn` | `*_kmeans_partition.py` | `partitions_scores.csv`; nearest neighbours in the embedding, not the hypergraph |
| `hypergraph` | the external h-louvain package | h-Louvain rows; its own hypergraph modularity |

## What could be checked

| CSV | Rows | `own-output` | `same-score` | `lost` |
|---|---|---|---|---|
| `louvain_scores.csv` | 12 | 8 | 1 | 3 |
| `hyper2vec_ec_louvain_detailed.csv` | 15 | 9 | 0 | 6 |
| `partitions_scores.csv` | 6 | 2 | 0 | 4 |
| `pure_louvain_scores.csv` | 2 | 0 | 2 | 0 |
| `hLouvain_scores.csv` | 2 | 0 | 0 | 2 |
| `leaderboard.csv` (repeats scores from the files above) | 31 | 17 | 3 | 11 |

- `own-output`: the partition that run saved. All of them reproduce the CSV
  score, and the number of communities where the CSV has one, within 1e-12.
- `same-score`: the run's partition was not saved, but a partition from a
  different run gives the same score within 1e-12. This shows that the score is
  attainable on that graph, not that it was the partition the run found.
- `lost`: no saved partition gives this score, so **it is unverified**. These are
  both h-Louvain rows, all contact-high-school rows except DeepWalk with
  `partition.json` and unseeded Louvain, and the k-means rows for
  contact-primary-school and contact-high-school. Where the CSV records graph
  sizes and the graph can be rebuilt, the tests still check those.

The Louvain runs themselves cannot be repeated exactly, because no random seeds
were recorded.
