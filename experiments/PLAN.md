# Experiment plan

Question: does starting Louvain from clusters of node embeddings give better communities than starting it from single nodes?

This plan was written before the experiment was run. Any later change is listed at the end, with the reason. It is not a blind test: [earlier single runs and a small check](../README.md#results) had already suggested that the answer is no for graph Louvain. For h-Louvain nothing was known when this was written.

## Runs

- **Datasets**: contact-primary-school, contact-high-school and senate-bills. Hyperedges with one node are left out.
- **Runs**: 30 per arm and dataset, numbered 0 to 29. Every run trains its own embeddings, so the results include the randomness of the embeddings, not only that of Louvain.
- **Seeds**: each random step gets its own seed, derived from the master seed 2024, the dataset, the run and the name of the step. Word2Vec uses one thread, because more threads make it random.

| Arm | Starting partition |
|---|---|
| `unseeded` | Every node on its own |
| `deepwalk-silhouette`, `hyper2vec-silhouette` | k-means clusters of the embedding, with k from 2 to 20 chosen by silhouette score. This is the project's method |
| `deepwalk-k30`, `hyper2vec-k30` | The same with k = 30. Louvain can merge starting clusters but not add any, so a small k limits it. This arm removes most of that limit |
| each of these four with `-shuffled` | The same clusters, with the labels shuffled between the nodes. The cluster sizes stay the same but the information from the embedding is gone |

There is no Node2Vec arm: the project runs it with p = q = 1, which is DeepWalk. Embedding settings are those of the pipeline: 200 walks of 30 nodes per node, window 10, 128 dimensions, 5 epochs. The walks follow the same rules but are advanced together with numpy, for speed.

## Algorithms and primary metric

The primary metric is always the score that the algorithm optimises, on the same graph or hypergraph for all arms.

| Experiment | Algorithm | Primary metric |
|---|---|---|
| Graph Louvain ([#7](https://github.com/devarashs/EC-h-Louvain/issues/7)) | python-louvain on the weighted 2-section graph | `weighted_modularity` |
| h-Louvain ([#8](https://github.com/devarashs/EC-h-Louvain/issues/8)), main | Seeded h-Louvain, optimising strict modularity (as the archived h-Louvain runs did) | `strict_modularity` |
| h-Louvain, second objective | The same, optimising quadratic modularity (which the h-Louvain paper suggests when there is no preference) | `quadratic_modularity` |

h-Louvain has two parameters that control how fast it moves from graph to hypergraph modularity. They are fixed at p_b = p_c = 0.5 for all arms, and not tuned, because the paper finds that p_b + p_c close to 1 often works best. Both experiments use the same starting partitions.

The secondary metric is AMI with the known labels. All other scores are reported without tests.

## Comparisons

- **Main comparisons**, 6 per experiment: each `-silhouette` arm against `unseeded`, on each dataset.
- **Other comparisons**, 18 per experiment: each `-k30` arm against `unseeded`, and each seeded arm against its `-shuffled` control. If a seeded arm beats `unseeded` but not its control, the gain comes from the number and sizes of the starting clusters, not from the embedding.

For each comparison:

- the difference of the means, with a 95% bootstrap interval (percentile, 10,000 samples);
- a two-sided permutation test on the difference of the means (10,000 permutations). A seeded arm and its control share an embedding, so that test is paired; the others are not;
- Holm's correction, separately for the main and the other comparisons, and for each metric. The intervals are not corrected.

Differences below 0.005 in modularity or 0.02 in AMI are treated as too small to matter. The verdict is, in this order:

1. **no meaningful difference**, if the whole interval is within that margin;
2. **higher** or **lower**, if the corrected p-value is below 0.05;
3. **unclear**, otherwise.

The best of the 30 runs of each arm is reported too, because in practice one keeps the best run. The time of the embedding, of k-means and of Louvain is measured separately.

## Limits

- The tests cover the randomness of the algorithms on these three datasets. They say nothing about other datasets.
- The budget is 4 processes with one thread each, and about 30 minutes for everything. A timing check, with other seeds and without looking at any score, suggests that 30 runs fit without reducing the settings. If h-Louvain is slower than expected, the second objective is dropped first.
- Times are measured while four processes run, so they are only useful to compare orders of magnitude.

## Changes to the plan

None to the planned runs. Two checks were added after the results were known, and are kept apart in `unplanned/`: h-Louvain from the first level of graph Louvain, and from single nodes with alpha starting at 0.875. They have intervals but no tests.
