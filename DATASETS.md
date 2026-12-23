# Datasets

The committed results use three datasets. The pipeline reads one of them at a time from `src/data/dataset.txt`, which `ec-h-louvain download <name>` fills in from a fixed commit of the [`datasets` folder of h-louvain](https://github.com/pawelwm/h-louvain/tree/cd68d7915dfb295e8a8ac0ef7c2c09524c3c2d8c/datasets), which has them in the format it reads (one hyperedge per line, node IDs separated by commas).

| Dataset | File in h-louvain | Nodes | Hyperedges | 2-section edges | Hyperedge sizes |
|---|---|---|---|---|---|
| [contact-primary-school](https://www.cs.cornell.edu/~arb/data/contact-primary-school-labeled/) | `hyperedges-contact-primary-school.txt` | 242 | 12,704 | 8,317 | 2 to 5 |
| [contact-high-school](https://www.cs.cornell.edu/~arb/data/contact-high-school-labeled/) | `hyperedges-contact-high-school.txt` | 327 | 7,818 | 5,818 | 2 to 5 |
| [senate-bills](https://www.cs.cornell.edu/~arb/data/senate-bills/) | `hyperedges-senate-bills.txt` | 294 | 29,157 | 22,880 | 2 to 99 |

- **contact-primary-school** and **contact-high-school**: people wearing sensors at a school; a hyperedge is a group in face-to-face contact. Each node is labelled with a classroom (or, in the primary school, as a teacher).
- **senate-bills**: members of the US Congress; a hyperedge is the sponsor and co-sponsors of a bill in the Senate. Each node is labelled with a political party.

The labels are used to score partitions (AMI and ARI). `ec-h-louvain download` fetches them too.

## Origin, terms and citations

The datasets have their own terms. This repository's MIT licence covers its code only.

All three are hypergraph versions published in [Austin Benson's collection](https://www.cs.cornell.edu/~arb/data/), which asks users to cite P. S. Chodrow, N. Veldt and A. R. Benson, "Generative hypergraph clustering: From blockmodels to modularity", *Science Advances* 7(28), 2021. [doi:10.1126/sciadv.abh1303](https://doi.org/10.1126/sciadv.abh1303)

### contact-primary-school

- **Origin**: the [SocioPatterns collaboration](http://www.sociopatterns.org) ([source and terms](http://www.sociopatterns.org/datasets/primary-school-temporal-network-data/)).
- **Licence**: [CC BY-NC-SA 3.0](http://creativecommons.org/licenses/by-nc-sa/3.0/): credit the source, no commercial use, and share adapted versions under the same licence.
- **Cite**:
  - J. Stehlé et al., "High-Resolution Measurements of Face-to-Face Contact Patterns in a Primary School", *PLoS ONE* 6(8), e23176, 2011. [doi:10.1371/journal.pone.0023176](https://doi.org/10.1371/journal.pone.0023176)
  - V. Gemmetto, A. Barrat and C. Cattuto, "Mitigation of infectious disease at school: targeted class closure vs school closure", *BMC Infectious Diseases* 14:695, 2014. [doi:10.1186/s12879-014-0695-9](https://doi.org/10.1186/s12879-014-0695-9)

### contact-high-school

- **Origin**: the [SocioPatterns collaboration](http://www.sociopatterns.org) ([source and terms](http://www.sociopatterns.org/datasets/high-school-contact-and-friendship-networks/)).
- **Licence**: [CC BY-NC-SA 3.0](http://creativecommons.org/licenses/by-nc-sa/3.0/), as above.
- **Cite**: R. Mastrandrea, J. Fournet and A. Barrat, "Contact Patterns in a High School: A Comparison between Data Collected Using Wearable Sensors, Contact Diaries and Friendship Surveys", *PLoS ONE* 10(9), e0136497, 2015. [doi:10.1371/journal.pone.0136497](https://doi.org/10.1371/journal.pone.0136497)

### senate-bills

- **Origin**: derived from James Fowler's cosponsorship data ([source page](https://www.cs.cornell.edu/~arb/data/senate-bills/)).
- **Licence**: the source page states none.
- **Cite**:
  - J. H. Fowler, "Connecting the Congress: A Study of Cosponsorship Networks", *Political Analysis* 14(4), 2006. [doi:10.1093/pan/mpl002](https://doi.org/10.1093/pan/mpl002)
  - J. H. Fowler, "Legislative cosponsorship networks in the US House and Senate", *Social Networks* 28(4), 2006. [doi:10.1016/j.socnet.2005.11.003](https://doi.org/10.1016/j.socnet.2005.11.003)

## Acknowledgement

We thank the SocioPatterns collaboration ([www.sociopatterns.org](http://www.sociopatterns.org)) for the school contact data.
