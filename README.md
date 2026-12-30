# Forecasting changes in Transfermarkt player valuations with game ratings and match events

Tomasz Górecki · Adam Mickiewicz University, Poznań

We forecast six-month changes in published Transfermarkt (TM) valuations. Four sets of predictors are compared on the same player–date observations: TM, TM + FIFA/EA, TM + StatsBomb and all three. Outfield players and goalkeepers have separate models. Models are selected by validation MAE of log change. Test MAE and RMSE are in euros, MAPE in percent. The two test origins are 30 June and 31 December 2025.

The repository covers data acquisition, preparation, model fitting, evaluation and sensitivity analyses. The [aggregate results](results/published.zip) are CSV files. Individual predictions, provider data and publication files stay outside the repository.

## Run a small example without a licence

After installing the dependencies below, run `python 00_synthetic.py` in a fresh checkout. The [fictional panel](data/synthetic.csv) contains 60 simulated players (40 outfield, 20 goalkeepers) at eight origins. It was generated from scratch with NumPy seed 93. Seed 94 produces fictional match sequences and 112-day readership histories. No real players, provider records, identifiers or estimated player effects were sampled.

The example runs all 112 configurations with two Optuna trials per configuration and ten LASSO penalties. It uses the first minimum in the candidate register to resolve validation ties. The empirical study uses 100 trials and checks for a unique winner. The two synthetic test dates contain 120 player–dates. The five CSVs in `results/demo/scores/` report validation scores, test errors, paired differences and results by quotation status and date. To regenerate only the synthetic input, run `python 00_synthetic.py --generate`.

## Run from the data

| Order | Command from the project root | Inputs and output |
|---|---|---|
| 1 | `python 01_download.py` | Downloads the provider archives to `private/data/`. Use `--source statsbomb`, `tm` or `ea` for one provider. The [StatsBomb R script](01_statsbomb.R) prompts for credentials in the terminal. |
| 2 | `python 02_prepare.py` | Links player identities, constructs chronological splits, adds the dated research registers described below, and writes the four six-month matrix sets to `private/prepared/`. Use `--stage base` for the linked provider panel or `--stage enrich` to start with existing injury-enriched splits. |
| 3 | `python 03_fit.py` | Fits the six-month candidates with 100 Optuna trials per configuration, seed 42, by role and source. Writes estimates to `private/refit/` and the five primary aggregate tables to `results/refit/`. Set `--workers` to control parallel fits (default 8). |

Step 3 compares 88 original model configurations (GAM, CatBoost, random forest, scalar MLP and applicable GRU variants, with full and LASSO-screened inputs) and 24 distributional networks that can forecast zero change. It selects among 112 candidates using validation predictions, then scores the eight winners and persistence on the two test origins. The 440-configuration register in the archived study also includes other horizons and feature experiments. For model specifications, see [GAM, CatBoost and random forest](code/tabular_models.py), [MLP and GRU encoders](code/networks.py), [networks with a zero outcome](code/mixtures.py) and [LASSO screening](code/model_inputs.py). [Evaluation](code/evaluation.py) contains validation selection, paired player bootstraps and transfer comparisons. [Interpretation](code/interpretation.py) contains permutation importance and SHAP.

**Requirements.** Install Python 3.12 and run `python -m pip install -r requirements.txt`. The synthetic example uses Python only. R is needed for StatsBomb acquisition, scouting and the paired sensitivity analyses.

The [renv lockfile](renv.lock) records R 4.6.2 and the StatsBombR Git revision. To restore the research dependencies in a local library on macOS or Linux, run these commands from the repository root. Export the library path in each new shell before running R scripts.

~~~sh
mkdir -p .r-library
export R_LIBS="$PWD/.r-library"
Rscript --vanilla -e 'if (!requireNamespace("renv", quietly=TRUE)) install.packages("renv", lib=Sys.getenv("R_LIBS"), repos="https://cloud.r-project.org")'
Rscript --vanilla -e 'renv::restore(packages=c("StatsBombR","dplyr","tidyr","readr","tibble","getPass","httr","remotes"), library=Sys.getenv("R_LIBS"), prompt=FALSE)'
~~~

## Obtain the research inputs

| Source | Data needed |
|---|---|
| [Hudl StatsBomb](https://statsbomb.com/) | Licensed events and match metadata for the competition–seasons accessible to your account. The script downloads in parallel and applies the study’s 41-field reduction after season-wide cleaning. |
| [Transfermarkt](https://www.transfermarkt.com/) | Dated valuations, squad memberships, transfers, injuries and appearances. The downloader lists versions and SHA-256 checksums from [dcaribou](https://www.kaggle.com/datasets/davidcariboo/player-scores) and [salimt](https://github.com/salimt/football-datasets/tree/da9227e1f42baf74561324290dbf1ad2e3c00edd/datalake/transfermarkt). |
| FIFA / EA Sports FC | Dated men's game ratings. The script lists the historical snapshots, including [FIFA 23](https://www.kaggle.com/datasets/stefanoleone992/fifa-23-complete-player-dataset) and [FC 24](https://www.kaggle.com/datasets/stefanoleone992/ea-sports-fc-24-complete-player-dataset). |
| Supplementary research data | The [public evidence files](data/README.md) give independently documented injuries, contract terms, national-team appearances and fees. For enrichment, match these sources to your licensed player index. Historical [Wikimedia pageviews](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html) include both counts and missing days. |

The three provider datasets, player-ID crosswalks, linked player records and individual predictions are private. Before step 2, supply your club crosswalk in `private/data/Transfermarkt/indeks/slownik_klubow_sb_tm.csv` with columns `sb_team_id,tm_club_id,tm_club_name,match_method`. The published reconstruction also uses the reviewed participant and Euro 2020 roster corrections in the same directory (`uzupelnienia_uczestnikow.csv` and `pilkarze_euro2020_uefa_tm.csv`). For enrichment, step 2 requires the study’s curated injury registers under `private/data/Kontuzje/` (or their prepared splits under `Eksperyment_100/polrocze_urazy/zbiory/`), the dated feature register `Eksperyment_tm_kadra365_100/dane/panel_cech.csv.gz` and the 112-day arrays `Cechy_dodatkowe/wikipedia_odslony_v3/panel/odslony_dzienne.npz`, all relative to `private/data/`. The independently collected evidence is a shareable subset of these registers. A fresh vendor download can have different coverage or revised quotations.

## Evaluate saved forecasts

After a new fit, run `python 03_fit.py --score-only --run private/refit` to repeat selection and scoring without training. With the original study archive, use `--run private/data` instead. Both commands write five CSVs to `results/refit/` by default. Change `--out` to keep multiple runs separate.

The [paired bootstrap](03_bootstrap.R) resamples players for the input-range, valuation-band and league sensitivity analyses. The [league coverage analysis](code/league_coverage.py) checks club rosters and historical quotations. The strict definition requires five distinct positive quotations per club on a single date in each endpoint window. The [network comparisons](code/network_comparisons.py) evaluate the scalar, thresholded, distributional and recurrent models.

## Reproduce the additional analyses

With the original study archive, run `python 03_robustness.py --root private/data --workers 8`. To run one analysis, use `--stage probabilities`, `--stage seeds`, `--stage bounds` or `--stage rolling`. The results are written to `results/robustness/`.

- `probability-scores.csv` and `calibration.csv` use all eight validation winners. The Brier score sums the three squared probability errors per row. Skill is one minus its ratio to the score of the role-specific pre-test class frequencies. Equal-tailed intervals are closed at both endpoints. The reported probability mass includes all the probability at zero if a boundary is zero. Widths are on the log-change scale.
- `entry-probability.csv` and `entry-quintiles.csv` distinguish the event of a new quotation from a change in amount. A fresh entry can repeat an amount. A separate logistic model uses only pre-test outcomes and origin features. The carry-forward crossover holds both conditional errors fixed. Its percentile range uses only bootstrap samples with an interior crossover. The file gives the count of those samples.
- `seed-scores.csv` contains ten PyTorch seeds (4201–4210) for each of the eight selected configurations. Training changes initialisation, dropout and batch order. `seed-replay.csv` separately compares seed 42 with the stored forecasts. The published results use those stored forecasts. Refit predictions can vary across numerical environments.
- `test-bounds.csv` reports the eight selected networks on the primary test set. Each seed-42 refit predicts twice with fixed weights. The second pass clips numeric tabular, match and readership inputs to the pooled training and validation ranges. Every observation, sequence length, category and missingness flag is retained. `test-contrasts.csv` gives paired percentage reductions in MAE from adding match events to TM + EA for each role and test date and for the pooled sample. Compare bounded and unrestricted refits to isolate the effect of clipping. Run `python 03_robustness.py --stage bounds --workers 4` to regenerate both files.
- `rolling-scores.csv` records six earlier origins per role, input set and output head. Each fold uses the preceding two origins for validation and a new fit on all matured outcomes. The tabular comparison uses all features, widths 32 and 64, 8 and 12 epochs, embedding dimension 4, dropout 0.1, learning rate 0.001 and seed 42. Bounded MAE changes only the numeric inputs at prediction time, using the minima and maxima of that fold's refit sample. The unrestricted results retain even the largest prediction.

## Scouting shortlists

After scoring the original study archive, run `Rscript --vanilla 03_scouting.R private/data results/refit`. This requires the original test matrices, saved predictions and player records. To repeat the analysis in leagues with documented updates, pass a third argument with the path to a private membership CSV containing `role`, `tm_id`, `t` and `every_club`. Filter the pool before ranking separately at each date.

The youth analysis ranks outfield players aged 18–20 with a starting valuation of at most EUR 5 million on 30 June 2025 by the estimated probability of a rise of at least 50%. The December valuation is used only for evaluation. The archive contains only the aggregate counts and cohort limits in `scouting-youth-summary.csv`. Keep `youth-shortlist.csv` private.

For each role and source set we pair the validation-selected distributional network with a scalar MLP using the same feature mask and recurrent inputs. The scores are predicted log change (`scalar`), the distributional median (`median`), the probability of any increase (`up`) and the probability of reaching the stated threshold (`tail`). The last three come from the same fitted network. For any increase, `up` and `tail` coincide.

Rank within role and forecast origin. For any rise use the predicted probability of an increase. At thresholds `c` of 0.25 and 0.50 use `p_up * plnorm(log1p(c), mu_up, sigma_up, lower.tail = FALSE)`. Exact threshold matches count as hits. Break ties by ascending numeric ID and round the list size to the nearest integer. Pool counts across dates before computing precision, recall and lift. A player's two forecasts remain separate observations.

- `scouting-counts.csv` covers budgets from 5% to 50% in five-point steps. At 20% it also reports separate rankings within three starting-value bands in euros, up to 1 million, above 1 to 5 million inclusive, and above 5 million. The stratified total pools those lists. Random selection uses the expected hit count at each actual list size.
- `scouting-contrasts.csv` reports paired differences in precision (rule minus reference, percentage points) at 20%. For each role and target we resample players 2,000 times in R with seed 42. Every draw rebuilds each date's list, including its length. The pointwise percentile intervals do not adjust for multiple comparisons.
- `scouting-rankings.csv` contains 6,480 aggregate rows for the two cohorts, both roles, all four source sets and two benchmarks. It gives date-specific and pooled performance. The `tie_mean_hits` column gives expected hits under uniform random selection within the tied group at the cutoff.
- `scouting-rank-contrasts.csv` contains 200 paired comparisons at the 20% budget with the same bootstrap scheme. Each `source:score` pair identifies a ranking. Compare scores within the same source set to assess the ranking rule, or compare `tail` across source sets to assess additional inputs.
- `scouting-overlap.csv` counts retained, lost, newly found and missed increases for each pair of rankings at 20%. The net change is gained minus lost.
- `scouting-union.csv` is a supplementary workload check. It combines either the two TM + EA lists with and without events or all four lists. Compare `union_hits` with `matched_*` at the same enlarged list size by date. At the original 20% capacity, `fixed_hits` ranks players by their best rank across the constituent lists, then mean rank and numeric ID. Compare it with `fixed_*`. These exploratory rules do not change the validation winners.

## Additional results

These comparisons use the original model set. The [aggregate archive](results/published.zip) stores errors and interval limits in euros at full precision. In the CSVs, `pole` denotes outfield players and `bramka` denotes goalkeepers.

<details>
<summary>Model size, fitting time and prediction time</summary>

The three-source models use full (F) or LASSO-selected (L) inputs. Size counts GAM coefficients, tree leaves or neural weights. Single-threaded timings on an Arm-based Mac use prepared inputs and exclude feature extraction, LASSO and hyperparameter search. GAM fitting includes design construction. Neural prediction times are medians of five passes over the test set. Bold marks the lowest six-month MAE per role before rounding. See `model-profiles.csv`.

| Role | Model | Inputs | Size | Fit (s) | Predict (ms) | MAE (€m) ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Outfield | GAM | F | 2,165 | 1.858 | 2.363 | 0.835 |
| Outfield | CatBoost | F | 57,278 | 39.679 | 38.289 | 0.787 |
| Outfield | Random forest | F | 273,741 | 27.288 | 272.939 | 0.788 |
| Outfield | MLP | L | 22,257 | 1.962 | 9.351 | 0.726 |
| Outfield | MLP + matches | L | 13,489 | 10.512 | 122.922 | **0.719** |
| Outfield | MLP + both GRUs | L | 19,697 | 26.714 | 403.440 | 0.725 |
| Goalkeepers | GAM | L | 46 | 0.012 | 0.015 | 0.442 |
| Goalkeepers | CatBoost | F | 18,534 | 3.463 | 4.909 | 0.484 |
| Goalkeepers | Random forest | F | 52,909 | 1.063 | 22.834 | 0.433 |
| Goalkeepers | MLP | F | 13,997 | 0.115 | 1.053 | 0.457 |
| Goalkeepers | MLP + matches | L | 11,009 | 0.945 | 12.714 | 0.436 |
| Goalkeepers | MLP + both GRUs | L | 21,217 | 7.670 | 64.310 | **0.433** |

</details>

<details>
<summary>International match coverage</summary>

The change in six-month MAE compares separate counts of competitive and friendly senior appearances over the previous 365 days with the original count from senior tournament finals. Negative differences favour broader coverage. Intervals use 2,000 paired player bootstrap samples. See `international-coverage.csv`.

| Role | Inputs | ΔMAE (€k) ↓ | Lower 95% limit | Upper 95% limit |
| --- | --- | ---: | ---: | ---: |
| Outfield | TM | 0.0 | -11.8 | 11.4 |
| Outfield | TM + EA | 1.7 | -12.2 | 13.4 |
| Outfield | TM + SB | 0.0 | 0.0 | 0.0 |
| Outfield | TM + EA + SB | 0.0 | 0.0 | 0.0 |
| Goalkeepers | TM | 11.9 | -7.0 | 33.6 |
| Goalkeepers | TM + EA | -22.2 | -48.8 | 1.7 |
| Goalkeepers | TM + SB | 7.1 | -15.2 | 28.8 |
| Goalkeepers | TM + EA + SB | 1.1 | -20.1 | 19.5 |

</details>

<details>
<summary>Injury history and prior valuation changes</summary>

Test MAE in millions of euros for the three-source models. Augmentation adds verified injury reports to the Transfermarkt history. The final column also includes the count of earlier valuation changes. The dash identifies a configuration outside the annual comparison. Bold marks the lowest error per role and horizon. See `injury-history.csv`.

| Role | Horizon | Original injuries | Augmented injuries | Augmented + revision count |
| --- | --- | ---: | ---: | ---: |
| Outfield | 6 months | **0.723** | 0.726 | 0.732 |
| Outfield | 12 months | 1.353 | **1.285** | — |
| Goalkeepers | 6 months | 0.433 | 0.457 | **0.428** |
| Goalkeepers | 12 months | 0.759 | **0.756** | — |

</details>

## Bootstrap reproducibility

Each comparison restarts at seed 42 with 2,000 draws. Players are sorted by numeric ID. Within each analysis population, sampling draws as many players as there are distinct IDs, with replacement. Both forecasts and all eligible dates for a sampled player stay together. Sample totals are divided by the resampled observation count for differences and by the resampled reference loss for percentage gains. The limits are the 2.5th and 97.5th percentiles with linear interpolation. Python uses NumPy `default_rng` (PCG64). The R valuation-band, league and input-range checks use `set.seed(42)` and `sample.int` (Mersenne-Twister, rejection sampling). No individual bootstrap draws are distributed. Seed and code specify the draws, but recalculating the intervals also requires the underlying paired errors and player groups.
