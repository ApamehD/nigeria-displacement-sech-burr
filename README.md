# The sech-Burr distribution and a test for power-law tails: displacement event sizes in Nigeria

Code and data for the paper *The Sech-Burr Distribution and a Likelihood Ratio Test for Power-Law Tails, with Application to Displacement Event Sizes in Nigeria* by Godswill Apameh Dongnaan, Kingsley Chinedu Nwankwo and Rauf Ibrahim (Department of Statistics, University of Abuja), submitted to the *Journal of the Iranian Statistical Society* (JIRSS).

## Data

`data/raw/nga_idmc_idu_events.csv` is the Internal Displacement Updates (IDU) event file for Nigeria published by the Internal Displacement Monitoring Centre (IDMC) on the Humanitarian Data Exchange (dataset `nga-idmc-idu-events`, downloaded 14 December 2026, licence CC BY-IGO). `code/00_data.py` keeps the records with role "Recommended figure" and a positive figure, giving `data/sizes.csv`: 346 records from 86 incidents, 19 March 2025 to 6 December 2026.

## Running the analysis

Python 3.11 or later with the packages in `requirements.txt`. Run the scripts from the `code` folder, in order:

| Script | What it does | Output | Time |
|---|---|---|---|
| `00_data.py` | builds the analysis file | `data/sizes.csv` | seconds |
| `02_application.py` | fits the 13 models, tests, tail quantities, parametric bootstrap, exceedances, sensitivity checks | `output/app_results.json`, `output/app_arrays.npz` | a few minutes |
| `03_simulation.py` | simulation study (estimators; size and power of the boundary test); resumable | `output/sim_A.jsonl`, `output/sim_B.jsonl` | the longest step: an hour or more on two cores |
| `04_figures.py` | Figures 1 to 3 (black and white) | `figures/*.png` | seconds |
| `06_cluster_boot.py` | bootstrap of the tail index by resampling whole incidents | `output/cluster_boot.*` | under a minute |
| `05_tables.py` | all tables and every number quoted in the text | `manuscript/tab_*.tex`, `manuscript/numbers.tex` | seconds |

Then compile `manuscript/main.tex`, which uses the JIRSS LaTeX template, with pdfLaTeX, BibTeX (style `sn-vancouver-ay`), and pdfLaTeX twice more. Setting `\blindtrue` in `manuscript/blind.tex` produces the anonymised version. The compiled PDFs are in `manuscript/`.

`code/lcl.py` holds the densities, distribution, quantile and random-number functions of the log-cosh Burr XII (LCB), sech-Burr (SB) and log-cosh Lomax distributions, the twelve competitors and the fitting routines. `code/estimators.py` holds the six SB estimators (MLE, MPS, LS, WLS, CvM, AD) and the Hill estimator.

All random numbers come from `numpy.random.default_rng` with fixed seeds, so the results are reproducible.

## Licence

Code: MIT licence. Data: as published by IDMC under CC BY-IGO; please cite IDMC and the Humanitarian Data Exchange when reusing them.
