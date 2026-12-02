# Generic addition and specific rewiring build the male C. elegans nervous system

Analysis code and processed connectomes for Gemechu Bekele Tolossa, Jerald D. Kralik, Yannis Elrharbi-Fleury and Jaeseung Jeong.

## Reproduce the results

Use Python 3.10–3.12. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

The pipeline writes Figures 1–4 and Supplementary Figures S1–S5 as PNGs in `build/figures/`. Numerical results, tables, and intermediate matrices are written to `build/results/`. Pass `--output PATH` to use another output directory. The run requires no network access after installing the Python packages.

The default uses the saved motif and synthetic null ensembles, the original full-network community assignments used in Figures 2 and 3, and the synthetic partitions and observed values used in Figures 2 and 4. It builds the derived networks, recomputes the other analyses from the packaged matrices and draws each figure.

To regenerate the null ensembles and community partitions, use a separate output directory:

```sh
python run.py --recompute-nulls --recompute-partitions --output build/recomputed
```

Each flag can also be used independently. The null run performs 300 realizations per network and motif null type, and 500 realizations for each stochastic synthetic null. It can take substantially longer than the default. Package versions, numerical libraries, and random stream initialization can affect comparisons with the archived ensembles. The regenerated values describe the supplied implementation. The default preserves the exact archived distributions used for plotting and table summaries.

## Data

- `data/processed/full_cook_*` contains the directed chemical and combined chemical–electrical whole-animal adjacency matrices. Matrix rows are presynaptic and columns are postsynaptic. The analysis omits ADAR, BAGR, CA01 and URYDL from the complete male matrix. [Cook et al. (2019)](https://doi.org/10.1038/s41586-019-1352-7) · [Corrected July 2020 adjacency matrices](https://www.wormwiring.org/pages/adjacency.html)
- `data/processed/witvliet_*_chemical.csv` contains the eight developmental chemical adjacency matrices on the common Witvliet node set. The `shared_all__*` matrices contain the matched adult reconstructions for motif and community comparisons. [Witvliet et al. (2021)](https://doi.org/10.1038/s41586-021-03778-8) · [Source data and analysis repository](https://github.com/dwitvliet/nature2021)
- `data/processed/muscleinc_*` contains the Cook chemical matrices with force-producing or other effector cells retained, and node types for Fig. S3. The other CSVs in this directory provide the cell-class, behavioral-function and neurotransmitter annotations and their sources.

## Result files

| Manuscript item | File under `build/results/` |
| --- | --- |
| Figure 1, Figures S1–S2, and Table S1 | `developmental_series.csv`, `adult_connection_classes.csv`, `edge_weight_correlations.csv`, `ordination_descriptors.csv`, `shared_weight_by_community.csv`, `triad_comparisons.csv`, `triad_profiles_*.csv` |
| Figure 2 and Tables S2–S4 | `fig2b_flow.csv`, `shared_partition_comparisons.csv`, `shared_participation_natural.csv`, `phase1_full/phase1_roles.csv`, `community_labels.csv` |
| Figure 3 and Figure S3 | `transfer_*.csv`, `label_permutation_*.csv`, `dissociation_modes.csv`, `dynamical_allocation.csv`, `flow_by_class.csv`, `sensorimotor_span.csv` |
| Figure 4, Figures S4–S5 and Tables 1–2 | `fig4/fig4_selfc.csv`, `fig4/observed_c.json`, `table_1_and_targeting.csv`, `table_2.csv` |
| Table 3 and Tables S6–S7 | `combine_transfer.csv`, `combine_transfer_*.csv`, `combine_crosstab_*.csv` |
| Tables S5, S8 and S9 | `table_s5.csv`, `signed_allocation.csv`, `table_s8.csv`, `table_s9.csv`, `table_s9_recomputed.csv` |

The matched-community-count participation values in the Results are recorded in `archive/matched_community_participation.csv`. The original tuned partitions and their exact resolution settings were unavailable. Table S9 includes an archived summary and a seeded recomputation. The archived Infomap runs lack their original random state, so the two sets of Infomap summary values can differ. Synthetic analyses use multiple partition settings. The archived observed values for testing the nulls and plotting Fig. 4b therefore have separate files.
