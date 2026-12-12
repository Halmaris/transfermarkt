# Forecasting changes in Transfermarkt player valuations with game ratings and match events

Tomasz Górecki · Adam Mickiewicz University, Poznań

We forecast six-month changes in published Transfermarkt (TM) valuations. Four sets of predictors are compared on the same player–date observations: TM, TM + FIFA/EA, TM + StatsBomb and all three. Outfield players and goalkeepers have separate models. Models are selected by validation MAE of log change. Test MAE and RMSE are in euros, MAPE in percent. The two test origins are 30 June and 31 December 2025.

## Reproduce the published comparison

From the repository root run:

~~~sh
Rscript --vanilla 04_tables_figures.R
~~~

This builds the selected-model table, pooled gain table and five figures in `results/reproduced/`. It reads the published aggregate CSVs from `results/published.zip` and checks that MAE stratified by endpoint quotation reconstructs the published pooled MAE in each role. The four manuscript figures show the source contrasts, horizon comparison, feature importance and learning curves. The fifth displays gain by date and endpoint status. The file `value-sensitivity.csv` reports the full test and the two starting-valuation bands by role, including paired player-bootstrap intervals and single-player deletion ranges. Step 05 recomputes it from the frozen forecasts and role-specific training thresholds. The ZIP contains ordinary CSV files and can also be read directly in R or Python. To redraw the two methods diagrams (study design and preprocessing), run `python 04_study_diagrams.py`. It writes PDFs to `results/diagrams/` and requires Matplotlib and LaTeX.

## Run from the data

| Order | Command from the project root | Inputs and output |
|---|---|---|
| 1 | `python 01_download.py` | Downloads the provider archives to `private/data/`. Use `--source statsbomb`, `tm` or `ea` for one provider. The [StatsBomb R script](01_statsbomb.R) prompts for credentials in the terminal. |
| 2 | `python 02_prepare.py` | Links player identities, constructs chronological splits, adds the dated research registers described below, and writes the four six-month matrix sets to `private/prepared/`. Use `--stage base` for the linked provider panel or `--stage enrich` to start with existing injury-enriched splits. |
| 3 | `python 03_fit.py` | Fits the six-month candidates with 100 Optuna trials per configuration, seed 42, by role and source. Writes estimates to `private/refit/` and the five primary aggregate tables to `results/refit/`. Set `--workers` to control parallel fits (default 8). |
| 4 | `Rscript --vanilla 04_tables_figures.R results/refit` | Renders the tables and source-comparison plots from this refit in `results/refit/figures_tables/`. |

Step 3 compares 88 original model configurations (GAM, CatBoost, random forest, scalar MLP and applicable GRU variants, with full and LASSO-screened inputs) and 24 distributional networks that can forecast zero change. It selects among 112 candidates using validation predictions, then scores the eight winners and persistence on the two test origins. The 440-configuration register in the archived study also includes other horizons and feature experiments. For model specifications, see [GAM, CatBoost and random forest](code/tabular_models.py), [MLP and GRU encoders](code/networks.py), [networks with a zero outcome](code/mixtures.py) and [LASSO screening](code/model_inputs.py). [Evaluation](code/evaluation.py) contains validation selection, paired player bootstraps and transfer comparisons. [Interpretation](code/interpretation.py) contains permutation importance and SHAP.

**Requirements.** Python 3.12 with `python -m pip install -r requirements.txt`. On macOS/Linux the acquisition script uses R and the StatsBombR revision specified in its source. For figures install R packages `dplyr`, `tidyr`, `ggplot2`, `scales`, `patchwork`, `ggrepel` and `tikzDevice`, and make `pdflatex` available on PATH. Use a TeX distribution with TikZ.

## Obtain the research inputs

| Source | Data needed |
|---|---|
| [Hudl StatsBomb](https://statsbomb.com/) | Licensed events and match metadata for the competition–seasons accessible to your account. The script downloads in parallel and applies the study’s 41-field reduction after season-wide cleaning. |
| [Transfermarkt](https://www.transfermarkt.com/) | Dated valuations, squad memberships, transfers, injuries and appearances. The downloader lists versions and SHA-256 checksums from [dcaribou](https://www.kaggle.com/datasets/davidcariboo/player-scores) and [salimt](https://github.com/salimt/football-datasets/tree/da9227e1f42baf74561324290dbf1ad2e3c00edd/datalake/transfermarkt). |
| FIFA / EA Sports FC | Dated men's game ratings. The script lists the historical snapshots, including [FIFA 23](https://www.kaggle.com/datasets/stefanoleone992/fifa-23-complete-player-dataset) and [FC 24](https://www.kaggle.com/datasets/stefanoleone992/ea-sports-fc-24-complete-player-dataset). |
| Supplementary research data | The [public evidence files](data/README.md) give independently documented injuries, contract terms, national-team appearances and fees. For enrichment, match these sources to your licensed player index. Historical [Wikimedia pageviews](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html) include both counts and missing days. |

The three provider datasets, player-ID crosswalks, linked player records and individual predictions are private. Before step 2, supply your club crosswalk in `private/data/Transfermarkt/indeks/slownik_klubow_sb_tm.csv` with columns `sb_team_id,tm_club_id,tm_club_name,match_method`. The published reconstruction also uses the reviewed participant and Euro 2020 roster corrections in the same directory (`uzupelnienia_uczestnikow.csv` and `pilkarze_euro2020_uefa_tm.csv`). For enrichment, step 2 requires the study’s curated injury registers under `private/data/Kontuzje/` (or their prepared splits under `Eksperyment_100/polrocze_urazy/zbiory/`), the dated feature register `Eksperyment_tm_kadra365_100/dane/panel_cech.csv.gz` and the 112-day arrays `Cechy_dodatkowe/wikipedia_odslony_v3/panel/odslony_dzienne.npz`, all relative to `private/data/`. The independently collected evidence is a shareable subset of these registers. A fresh vendor download can have different coverage or revised quotations.

## Reuse the saved study fits

For the author's complete private copy, the following commands reuse stored individual predictions. The first two reproduce the main comparison. Step 05 regenerates the full numerical manuscript, including individual transfer plots, SHAP and appendix tables, from the saved study registers and fits.

~~~sh
python 03_fit.py --score-only --run private/data
Rscript --vanilla 04_tables_figures.R results/refit
python 05_manuscript.py --root private/data --out results/manuscript
~~~

To verify every archived fit summary and compare exhibits with an existing output directory, run step 05 with `--check`. The check compares CSV and LaTeX files byte for byte. If PDF metadata differ, Poppler compares the text layout and rendered pages.

To recompute supporting analyses before rendering, add `--refresh explanations`, `--refresh threshold` or `--refresh ensembles` to step 05. These options write to the supplied private study directory. The default reads saved estimates. Step 05 also compares the two stages of model selection and audits endpoint coverage against domestic fixture rosters. In the published results archive, league-rounds.csv lists the best archived update per league and window, league-entries.csv counts test observations and their league assignments, and league-sensitivity.csv reports paired errors and player-bootstrap intervals. The strict comparison requires five distinct positive quotations per club on one date in each endpoint window.

To refit on the exact archived matrices, run step 3 with `--inputs private/data/Eksperyment_tm_kadra365_100/dane/polrocze_urazy/zbiory`. Use a fresh `--run` directory for changed data. The manuscript source and compiled PDF are local to the author's copy. The public files are listed by `git ls-files`.
