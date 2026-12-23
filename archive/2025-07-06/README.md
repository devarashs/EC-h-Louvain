# Results of 6 July 2025

A fixed copy of the result files in `src/results/` and of the partitions behind
them that git history still holds. `tests/test_golden_results.py` rescores the
partitions, so later changes can be compared with a known starting point. Do not
edit these files; put new results somewhere else.

Script names in this file refer to the code as it was at commit `41e01fd`, where
the scripts that produced these results are unchanged since July 2025.

These results are preliminary and have known problems. Most importantly, the
`Modularity` column of `leaderboard.csv` mixes three different scores (the
`graph` field below), so its rows cannot be ranked against each other.

## Contents

| Path | Content |
|---|---|
| `manifest.json` | Where every file comes from, with checksums, and how each CSV row was checked |
| `results/` | The six CSV files, unchanged |
| `partitions/` | Partitions, as node to community |
| `embeddings/` | Two senate-bills embeddings, needed to rebuild the graphs that the k-means scores used; converted from pickle to `.npz` with identical values |

Except for the embeddings, every file is byte-identical to a blob that was
already in git history.

## Datasets

The datasets are not stored here. `src/scripts/download_dataset.py` downloads
them from a fixed commit of the
[h-louvain repository](https://github.com/pawelwm/h-louvain/tree/cd68d7915dfb295e8a8ac0ef7c2c09524c3c2d8c/datasets),
checks their SHA-256, and keeps them in `.cache/datasets`, which git ignores. They
have their own terms; this repository's MIT licence covers its code only.

- **contact-primary-school** comes from the
  [SocioPatterns collaboration](http://www.sociopatterns.org) and is licensed
  under [CC BY-NC-SA 3.0](http://creativecommons.org/licenses/by-nc-sa/3.0/)
  ([source and terms](http://www.sociopatterns.org/datasets/primary-school-temporal-network-data/)).
  Please cite Stehlé et al., *PLoS ONE* 6(8), e23176 (2011),
  [doi:10.1371/journal.pone.0023176](https://doi.org/10.1371/journal.pone.0023176),
  and Gemmetto, Barrat and Cattuto, *BMC Infectious Diseases* 14:695 (2014),
  [doi:10.1186/s12879-014-0695-9](https://doi.org/10.1186/s12879-014-0695-9).
- **contact-high-school** also comes from SocioPatterns, under the same licence
  ([source and terms](http://www.sociopatterns.org/datasets/high-school-contact-and-friendship-networks/)).
  Please cite Mastrandrea, Fournet and Barrat, *PLoS ONE* 10(9), e0136497 (2015),
  [doi:10.1371/journal.pone.0136497](https://doi.org/10.1371/journal.pone.0136497).
- **senate-bills** comes from
  [Austin Benson's collection](https://www.cs.cornell.edu/~arb/data/senate-bills/),
  which derived it from James Fowler's cosponsorship data. That page states no
  licence and lists the papers to cite.

We thank the SocioPatterns collaboration for the school contact data. The files
used here are hypergraph versions prepared by
[Chodrow, Veldt and Benson](https://doi.org/10.1126/sciadv.abh1303), not the
original contact records.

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
  attainable on that graph, not that it was the partition the run found. For
  DeepWalk on contact-high-school, the matching partition is not Louvain output
  at all: it is a k-means clustering from 11 May 2025. The two unseeded Louvain
  scores match partitions from seeded Louvain runs.
- `lost`: no saved partition gives this score, so **it is unverified**. These are
  both h-Louvain rows, all contact-high-school rows except DeepWalk with
  `partition.json` and unseeded Louvain, and the k-means rows for
  contact-primary-school and contact-high-school. Where the CSV records graph
  sizes and the graph can be rebuilt, the tests still check those.

The Louvain runs themselves cannot be repeated exactly, because no random seeds
were recorded.
