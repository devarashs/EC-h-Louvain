# EC-h-Louvain: Embedding-Seeded Louvain on Hypergraphs

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![License](https://img.shields.io/github/license/devarashs/EC-h-Louvain?style=flat-square)

Experiments in finding communities in hypergraphs: embed the nodes, cluster the embeddings with k-means, and use the clusters as the starting point for Louvain. This is a personal project for fun, not published research.

> **Status: the idea was tested, and mostly does not work.** Starting Louvain or h-Louvain from embedding clusters, the way this project does it, usually gives lower modularity than starting from single nodes. With more starting clusters it helps h-Louvain on one of three datasets, but a much cheaper start does about as well there. See the [results](#results).

## What is implemented

| Part | What the code does |
|---|---|
| Embeddings | Node2Vec and DeepWalk on the 2-section graph (every pair of nodes that share a hyperedge is joined), and a Hyper2Vec-style random walk on the hypergraph itself |
| Clustering | k-means, with the number of clusters chosen by silhouette score |
| Seeded Louvain, called "EC-Louvain" here | Ordinary graph Louvain from [python-louvain](https://github.com/taynaud/python-louvain) on the 2-section graph, started from the k-means clusters |
| Seeded h-Louvain | [Our own h-Louvain](src/ec_h_louvain/h_louvain.py), written from the [paper](https://doi.org/10.1093/comnet/cnae041), which can start from a given partition. Used by the experiment |
| Louvain baseline | The same library on the 2-section graph, without a seed |
| h-Louvain baseline | A command that calls an external copy of [h-louvain](https://github.com/pawelwm/h-louvain), without a seed |
| Scores | Weighted and unweighted graph modularity, strict, majority and linear hypergraph modularity, and agreement with the known labels (AMI and ARI), for every partition |

## What is not implemented

- **Seeded h-Louvain as a pipeline step.** The `h-louvain` command still calls the external package, without a starting partition. The project's own version runs in the experiment, or [from Python](src/usage.md#6-run-the-experiment).
- **The search for h-Louvain's parameters.** The paper tunes p_b and p_c for each hypergraph. Here they are fixed at 0.5.
- **Convergence measurements.** Only running times are recorded. In the pipeline they leave out the embedding step; the experiment measures it separately.
- **Fixed seeds in the pipeline.** Each pipeline result is a single run, and Louvain and the random walks have no fixed seed there. The experiment has them.

## Results

### Does starting graph Louvain from the clusters help?

**No. The project's method never scored higher than Louvain without a start, and scored lower in 5 of 6 comparisons.** Each arm ran 30 times on each dataset, following a [plan](experiments/PLAN.md) written before the runs. The table shows the weighted modularity that Louvain optimises: the mean without a start, and the difference that the clusters make, with a 95% interval.

| Dataset | No start | DeepWalk clusters | Hyper2Vec clusters |
|---|---|---|---|
| contact-primary-school | 0.520 | **-0.104** [-0.135, -0.072] | 0.000 [0.000, 0.000] |
| contact-high-school | 0.673 | **-0.052** [-0.057, -0.044] | **-0.027** [-0.036, -0.017] |
| senate-bills | 0.231 | **-0.007** [-0.008, -0.005] | **-0.007** [-0.008, -0.005] |

Bold differences are significant (permutation test with Holm's correction, p < 0.001) and not within the margin of 0.005 that the plan calls too small to matter. Agreement with the known labels (AMI) is lower in the same five cases.

- **The number of clusters is the main problem.** The silhouette score often chooses very few clusters, down to 2, and Louvain can merge them but not add any. With 30 clusters instead, no difference in modularity is larger than 0.004.
- **The embeddings do carry information.** On the two school datasets, their clusters are usually better starts than the same clusters with shuffled nodes. But starting from single nodes is about as good, or better.
- **They cost time.** Training one embedding took 14 to 28 seconds, and one Louvain run about 0.03 to 0.1 seconds.
- **More starts do not help either.** No embedding arm's best of 30 runs beats the best of 30 runs without a start.

This covers three small datasets, one way to choose k and one set of embedding settings. All rows and comparisons are in [`experiments/louvain/`](experiments/louvain).

### Does starting h-Louvain from the clusters help?

This is the method that the project is named after. **As planned, with k chosen by silhouette score: no.** Over both objectives, it scored lower in 8 of 12 comparisons, the same in 2, higher in 1, and 1 is unclear. The table shows the mean over 30 runs of the modularity that h-Louvain optimises, as above. Bold differences are significant (p < 0.01) and not within the margin of 0.005.

| Objective | Dataset | No start | DeepWalk clusters | Hyper2Vec clusters |
|---|---|---|---|---|
| Strict (main) | contact-primary-school | 0.464 | **-0.054** [-0.071, -0.038] | 0.000 [0.000, 0.000] |
| | contact-high-school | 0.663 | **-0.013** [-0.015, -0.012] | **-0.007** [-0.009, -0.004] |
| | senate-bills | 0.294 | **+0.009** [0.003, 0.015] | -0.005 [-0.011, -0.001] |
| Quadratic | contact-primary-school | 0.421 | **-0.084** [-0.110, -0.058] | 0.000 [0.000, 0.000] |
| | contact-high-school | 0.631 | **-0.046** [-0.051, -0.040] | **-0.024** [-0.033, -0.015] |
| | senate-bills | 0.337 | **-0.042** [-0.044, -0.039] | **-0.044** [-0.046, -0.042] |

The one gain does not come from the embedding: the same clusters with shuffled nodes do as well (difference 0.002 [-0.010, 0.016]).

**With 30 starting clusters, it helps on senate-bills only.** This was one of the other planned comparisons, not a main one:

| Objective | senate-bills, no start | DeepWalk, 30 clusters | Hyper2Vec, 30 clusters |
|---|---|---|---|
| Strict | 0.294 | **+0.027** [0.020, 0.034] | **+0.028** [0.021, 0.034] |
| Quadratic | 0.337 | **+0.009** [0.006, 0.012] | **+0.007** [0.003, 0.010] |

- **Here the embedding matters**: these arms also beat their shuffled controls, by 0.08 to 0.09 (strict) and 0.013 (quadratic). On the two school datasets, 30 clusters make no meaningful difference.
- **The best of 30 runs hardly changes**: 0.3289 against 0.3285 (strict), and 0.356 in both cases (quadratic). The clusters make a typical run better, not the best one.
- **The time could be spent otherwise.** One embedding takes as long as 5 to 8 more runs of h-Louvain. Keeping the best of those would give about 0.314 to 0.317 (strict, against 0.322 with clusters) and 0.346 to 0.349 (quadratic, against 0.344 to 0.347). This check was not planned.
- **It does not find the political parties.** The mean AMI on senate-bills is 0.07 or less in every arm. On no dataset does a start from clusters raise the mean AMI by more than about 0.01, which is within the plan's margin of 0.02.

**A cheap start does about as well.** This check was not planned: it was suggested in review, after the results were known. Starting h-Louvain from the first level of graph Louvain takes about 0.1 seconds instead of an embedding. On senate-bills it scores 0.319 (strict, +0.025 [0.019, 0.030] over no start) and 0.344 (quadratic, +0.007 [0.004, 0.010]). The arms with 30 embedding clusters score 0.322 and 0.344 to 0.347. So a good start helps there, but it does not have to come from an embedding.

**Why the clusters lower the score is not shown for h-Louvain.** Too few starting clusters is a plausible reason, as for graph Louvain. But a start from clusters also changes how h-Louvain works. Its weight alpha moves from graph to hypergraph modularity as the number of communities falls, so it begins at 0 for single nodes, at 0.875 for 30 clusters and at 0.98 or more for 2. Starts from clusters skip most of the phase that follows the graph. A higher alpha alone does not explain the gain on senate-bills: single nodes with alpha starting at 0.875 score 0.283 there (strict), lower than the usual 0.294. This check was not planned either. The rows of both are in [`unplanned/`](experiments/unplanned).

Limits: the same as above, and p_b and p_c were not tuned.

**Compared with the July 2025 runs** of the authors' package, which optimised strict modularity too: contact-primary-school scores 0.464098 in both, and contact-high-school 0.663266 here against 0.663249 there. Those runs used a hand-picked list of values for alpha, and their partitions were not saved, so this only shows that the scores are alike. There is no old h-Louvain run of senate-bills. All rows are in [`h-louvain-strict/`](experiments/h-louvain-strict) and [`h-louvain-quadratic/`](experiments/h-louvain-quadratic).

### Earlier single runs

New pipeline runs score every partition in the same ways in `results/metrics.csv`; compare methods there. [`archive_metrics.csv`](src/results/archive_metrics.csv) has those scores for the saved partitions of July 2025.

The other files in [`src/results/`](src/results) come from single runs on 6 July 2025 on the datasets in [`DATASETS.md`](DATASETS.md). They were made before several bugs were fixed. Known problems:

- **Scores in `leaderboard.csv` cannot be compared across methods.** Its `Modularity` column mixes three scores: modularity of the unweighted 2-section graph (Node2Vec, DeepWalk, Louvain), of the weighted 2-section graph (Hyper2Vec), and h-Louvain's own hypergraph modularity.
- **The `hypergraph_modularity` column of the Hyper2Vec results is misnamed.** It is ordinary modularity of the weighted 2-section graph.
- **Seeding shows no gain where it can be compared.** On the unweighted graph, plain Louvain equals the best seeded run on contact-primary-school (0.284) and beats it on contact-high-school (0.582 against 0.576). There is no unseeded run for senate-bills.
- **Some seeds were wrong.** Several Hyper2Vec rows started from clusters computed for a different dataset, the `cluster_labels.npy` rows gave clusters to the wrong nodes, and Node2Vec used one cluster too many. The code no longer does this ([#5](https://github.com/devarashs/EC-h-Louvain/issues/5)).
- **The Node2Vec arm is close to a second DeepWalk run.** It uses the default p = q = 1, which is DeepWalk's setting.

## Running it

See [`src/usage.md`](src/usage.md). You need to add a dataset first, except for the experiment, which downloads its own.

## References

Methods used or called by the code:

- **Louvain**: V. D. Blondel, J.-L. Guillaume, R. Lambiotte and E. Lefebvre, "Fast unfolding of communities in large networks", *Journal of Statistical Mechanics*, 2008. [doi:10.1088/1742-5468/2008/10/P10008](https://doi.org/10.1088/1742-5468/2008/10/P10008)
- **EC-Louvain and EC-Leiden**: B. Pankratz, B. Kamiński and P. Prałat, "Performance of community detection algorithms supported by node embeddings", *Journal of Complex Networks* 12(4), 2024. [doi:10.1093/comnet/cnae035](https://doi.org/10.1093/comnet/cnae035). EC stands for Embedding - Clustering; the authors' code is [ECCD](https://github.com/bartoszpankratz/ECCD).
- **h-Louvain**: B. Kamiński, P. Misiorek, P. Prałat and F. Théberge, "Modularity based community detection in hypergraphs", *Journal of Complex Networks* 12(5), 2024. [doi:10.1093/comnet/cnae041](https://doi.org/10.1093/comnet/cnae041)
- **node2vec**: A. Grover and J. Leskovec, "node2vec: Scalable Feature Learning for Networks", KDD 2016. [doi:10.1145/2939672.2939754](https://doi.org/10.1145/2939672.2939754)
- **DeepWalk**: B. Perozzi, R. Al-Rfou and S. Skiena, "DeepWalk: Online Learning of Social Representations", KDD 2014. [doi:10.1145/2623330.2623732](https://doi.org/10.1145/2623330.2623732)
- **Hyper2vec**: J. Huang, C. Chen, F. Ye, J. Wu, Z. Zheng and G. Ling, "Hyper2vec: Biased Random Walk for Hyper-network Embedding", DASFAA 2019. [doi:10.1007/978-3-030-18590-9_27](https://doi.org/10.1007/978-3-030-18590-9_27). The code here is inspired by it and has not been checked against the paper.

Background reading, not used by the code:

- P. Wang, S. Yang, Y. Liu, Z. Wang and P. Li, "Equivariant Hypergraph Diffusion Neural Operators", 2022. [arXiv:2207.06680](https://arxiv.org/abs/2207.06680)

## License

The code is under the [MIT licence](LICENSE). The datasets are not covered by it: the two school contact datasets, from the [SocioPatterns collaboration](http://www.sociopatterns.org), are licensed for non-commercial use only. See [`DATASETS.md`](DATASETS.md) for the terms, citations and acknowledgement.

The external h-louvain repository declares no licence, so its code is not included here. The version in this repository was written from the paper, without reading that code.
