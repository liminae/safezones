# Safe Zones by Link Removal

Code, data and saved results for M. Lin, L. P. Schaposnik, G. Ravenna, A. Dagam and S. Dagam, *SCOPE: Source-Aware Cut Optimization for Protective Edge Removal* (2026).

**Interactive Companion:** [Safe Zones by Link Removal](https://claude.ai/artifact/2fBHtEWdNSauc64nRok48d) walks through the main results with figures you can explore, all built from the data in this repository.

## Requirements

Python 3.13 and `networkx==3.7`. Only `highschool.py --plot` also needs `matplotlib` and `numpy`.

## Contents

| Folder | What It Holds |
|---|---|
| `code/` | Experiments, exact solvers and the regression suite |
| `data/raw/` | Input data from the original sources |
| `data/results/` | Saved results behind the paper's tables and figures |
| `data/records.json` | Saved reports and checksums for published results |
| `figures/` | Generators for Figures 7 to 9 and their LaTeX output |

## Code

| Script | Purpose |
|---|---|
| `safezones.py` | Spread model, graph families, sequential policies and exact solver |
| `experiments.py`, `randomgraphs.py` | Sequential benchmarks on designed families and random graphs |
| `thresholdsearch.py`, `unicyclelemmas.py`, `cyclesearch.py` | Exact checks of threshold strategies on small, unicyclic and sparse-cycle graphs |
| `competition.py` | Competing-bottleneck experiment |
| `baselines.py` | Betweenness, recomputed betweenness and greedy baselines |
| `air.py`, `commuting.py`, `population.py`, `applicationsweeps.py` | Airport and commuting applications with the exact SCOPE search, population weighting and threshold sweeps |
| `highschool.py`, `hospital.py`, `livestock.py` | High school, hospital ward and livestock trade applications |
| `transmission.py` | Stochastic transmission checks |
| `washington.py`, `valley.py` | Washington airport and San Luis Valley counterfactuals |
| `records.py`, `tests.py` | Saved reports and the regression suite |

## Data Sources

| File in `data/raw/` | Source |
|---|---|
| `t100_domestic_segment_2025.zip` | Bureau of Transportation Statistics, T-100 Domestic Segment, 2025 |
| `table1.xlsx`, `adjacency.txt`, `population.csv` | U.S. Census Bureau: [ACS commuting flows 2016-2020](https://www.census.gov/data/tables/2020/demo/metro-micro/commuting-flows-2020.html), [county adjacency](https://www2.census.gov/geo/docs/reference/county_adjacency/county_adjacency2010.txt), [2020 centers of population](https://www.census.gov/geographies/reference-files/time-series/geo/centers-population.html) |
| `HighSchool2013_*` | SocioPatterns, [high school contacts](https://sociopatterns.org/datasets/high-school-contact-and-friendship-networks/) |
| `hospital_lyon_contacts.dat.gz` | SocioPatterns, [hospital ward contacts](https://sociopatterns.org/datasets/hospital-ward-dynamic-contact-network/); Vanhems et al. (2013) |
| `livestock/` | Valerio et al., [PLOS ONE (2020)](https://doi.org/10.1371/journal.pone.0232681) |
| `contact-*-school-proj-graph.tar.gz` | Projected school contact graphs used by `experiments.py` |

## Reproduction

Run all 23 regression groups (several minutes), or one group by name; `--help` lists them:

```
python -B code/tests.py
python -B code/tests.py air
```

Published results in `data/results/` are never overwritten. Scripts with `--output` write new results to a separate folder, and scripts with `--check` validate the saved results without writing anything:

```
python -B code/air.py --output regenerated
```
