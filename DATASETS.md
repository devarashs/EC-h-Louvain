# Datasets

The committed results use three datasets. The scripts read one of them at a time from `src/data/dataset.txt`, which you have to add yourself. Get the files from the source pages or from the [`datasets` folder of h-louvain](https://github.com/pawelwm/h-louvain/tree/main/datasets), which has them in the format the scripts read (one hyperedge per line, node IDs separated by commas).

| Dataset | File in h-louvain | Nodes | Hyperedges | 2-section edges | Hyperedge sizes |
|---|---|---|---|---|---|
| [contact-primary-school](https://www.cs.cornell.edu/~arb/data/contact-primary-school-labeled/) | `hyperedges-contact-primary-school.txt` | 242 | 12,704 | 8,317 | 2 to 5 |
| [contact-high-school](https://www.cs.cornell.edu/~arb/data/contact-high-school-labeled/) | `hyperedges-contact-high-school.txt` | 327 | 7,818 | 5,818 | 2 to 5 |
| [senate-bills](https://www.cs.cornell.edu/~arb/data/senate-bills/) | `hyperedges-senate-bills.txt` | 294 | 29,157 | 22,880 | 2 to 99 |

- **contact-primary-school** and **contact-high-school**: people wearing sensors at a school; a hyperedge is a group in face-to-face contact. Each node is labelled with a classroom (or, in the primary school, as a teacher).
- **senate-bills**: members of the US Congress; a hyperedge is the sponsor and co-sponsors of a bill in the Senate. Each node is labelled with a political party.

The labels are not used by any script yet.

The source pages state no licence. They ask users to cite these papers:

- All three: P. S. Chodrow, N. Veldt and A. R. Benson, "Generative hypergraph clustering: From blockmodels to modularity", *Science Advances* 7(28), 2021. [doi:10.1126/sciadv.abh1303](https://doi.org/10.1126/sciadv.abh1303)
- contact-primary-school: J. Stehlé et al., "High-Resolution Measurements of Face-to-Face Contact Patterns in a Primary School", *PLoS ONE* 6(8), 2011. [doi:10.1371/journal.pone.0023176](https://doi.org/10.1371/journal.pone.0023176)
- contact-high-school: R. Mastrandrea, J. Fournet and A. Barrat, "Contact Patterns in a High School: A Comparison between Data Collected Using Wearable Sensors, Contact Diaries and Friendship Surveys", *PLoS ONE* 10(9), 2015. [doi:10.1371/journal.pone.0136497](https://doi.org/10.1371/journal.pone.0136497)
- senate-bills: J. H. Fowler, "Connecting the Congress: A Study of Cosponsorship Networks", *Political Analysis* 14(4), 2006. [doi:10.1093/pan/mpl002](https://doi.org/10.1093/pan/mpl002); and J. H. Fowler, "Legislative cosponsorship networks in the US House and Senate", *Social Networks* 28(4), 2006. [doi:10.1016/j.socnet.2005.11.003](https://doi.org/10.1016/j.socnet.2005.11.003)
