# SCOPE

Code and data for *SCOPE: Source-Aware Cut Optimization for Protective Edge Removal* (2026) by Michelle Lin, Laura P. Schaposnik, Gabriela Ravenna, Ashna Dagam, and Sanjay Dagam.

[Interactive companion](https://claude.ai/artifact/2fBHtEWdNSauc64nRok48d)

## Reproducing the results

Use Python 3.13. From the repository root, install NetworkX and run the tests.

```sh
python -m pip install networkx==3.7
python -B code/tests.py
```

To rerun the airport analysis and save the output separately from the [published results](data/results/), run

```sh
python -B code/air.py --output regenerated
```

The paper links each experiment to its [script](code/). The plotting option in `highschool.py` also requires NumPy and Matplotlib.

The scripts for Figures 9, 10, and 11 are [fig7.py](figures/fig7.py), [fig9.py](figures/fig9.py), and [fig8.py](figures/fig8.py), respectively.

## Data

[Raw data](data/raw/) include 2025 BTS domestic flights, U.S. Census commuting flows and county data, SocioPatterns [school](https://sociopatterns.org/datasets/high-school-contact-and-friendship-networks/) and [hospital](https://sociopatterns.org/datasets/hospital-ward-dynamic-contact-network/) contacts, and West African livestock trade from [Valerio et al. (2020)](https://doi.org/10.1371/journal.pone.0232681).
