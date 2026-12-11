# Bike Sharing Demand Forecasting (GHA)

**Module:** Advanced Forecasting Techniques for Data Scientists

**Group members:** Abijith ANTO, Adam DHAOUI

**Dataset:** Capital Bikeshare hourly demand, Washington DC, 2011-2012 ([Kaggle: Bike Sharing Demand](https://www.kaggle.com/competitions/bike-sharing-demand/data)

**Repository:** https://github.com/abijithanto/bike-sharing-demand-forecasting-ITLB366_26A---Group-3-

## 1. Project overview

Objective: Forecast hourly bike rentals (`count`) for horizons of 1 h, 24 h (day-ahead) and 168 h (week-ahead), using weather and calendar information assumed known over the horizon. Predict hourly average air temperature for 24-168 hour horizons using a 10-minute weather dataset.

Models Compared:
- **Baseline:** Seasonal naive (same hour last week), implemented identically in both notebooks
- **Classical:** SARIMAX with seasonal period 24 and weather/calendar regressors (Abijith ANTO)
- **Deep Learning:** LSTM encoder-decoder with weather and calendar covariates (Adam DHAOUI)

**Validation:** rolling origin (00:00 on day 8 of a month, 168 h test window). Tuning folds Jan-Mar 2012, evaluation folds Apr-Sep 2012, final hold-out Oct-Dec 2012 (used once). Metrics: MAE, RMSE, RMSLE on the count scale.

**Key Findings:**
- **SARIMAX** beats the seasonal naive baseline clearly at 1 h (CV RMSLE 0.335 vs 0.468, all 6 folds), but loses to it at 24 h and 168 h on average (0.513 and 0.551 vs 0.468), because a single seasonal period of 24 h cannot represent different weekday and weekend daily profiles.
- SARIMAX is much **more stable across folds** than the baseline (RMSLE std 0.030-0.046 vs 0.108) and generalises to the hold-out almost unchanged.
- **LSTM** beats the baseline at every horizon (CV RMSLE 0.299 / 0.293 / 0.310 at 1 h / 24 h / 168 h vs 0.468; 6/6, 6/6 and 5/6 folds), because it learns separate working-day and weekend daily profiles.
- **Overall winner per horizon:** LSTM at 1 h, 24 h and 168 h, on both CV and hold-out.

## Repository Structure

### bike-sharing-demand-forecasting-ITLB366_26A---Group-3-/

**data/**

- train.csv *(Kaggle dataset)*

**notebooks/**

- Joint_EDA.ipynb *(joint EDA, problem definition, validation strategy)*
- Abijith Notebook -SARIMAX.ipynb *(baseline + SARIMAX)*
- 02_individual_adam.ipynb *(baseline + LSTM)*
- Group Comparison.ipynb *(reads the two result files, builds the comparison)*

**results/**

- abijith.csv *(metrics per fold, horizon and model: baseline + SARIMAX)*
- adam.csv *(metrics per fold, horizon and model: baseline + LSTM)*
- summary_table.csv *(exported by the comparison notebook)*


**Other files:** README.md, requirements.txt

## Dataset

**Source:** [Kaggle, Bike Sharing Demand](https://www.kaggle.com/competitions/bike-sharing-demand/data). Only `train.csv` is used: it contains days 1-19 of each month (24 contiguous blocks, 10,886 hourly rows); days 20 to month end are in the unlabeled `test.csv`. The raw file is never modified. 

**Hourly modelling frame** (built identically in all notebooks, 17,256 hourly rows of which 10,886 are observed):
| Column | Type | Description |
|---|---|---|
| `datetime` | datetime | Complete hourly index; the target is `NaN` in the gaps |
| `count` | numeric | Target: hourly rentals (`casual + registered`) |
| `y` | numeric | `log1p(count)`, the modelled target |
| `temp`, `humidity`, `windspeed` | numeric | Weather inputs (`humidity == 0` treated as missing) |
| `weather` | category 1-3 | Weather situation (category 4, one row, merged into 3) |
| `holiday`, `workingday` | binary | Calendar effects |

`casual` and `registered` are never used as features (they sum to the target).

## Results Summary

Mean over the 6 CV folds (Apr-Sep 2012), RMSLE (lower is better). Full tables with MAE and RMSE are in `summary_table.csv`.

| Horizon | Seasonal naive | SARIMAX (s=24) | LSTM | Best model |
|---|---|---|---|---|
| 1 h | 0.468 | 0.335 | 0.299 | LSTM |
| 24 h | 0.468 | 0.513 | 0.293 | LSTM |
| 168 h | 0.468 | 0.551 | 0.310 | LSTM |

The baseline forecasts every horizon from the same lag (168 h), so its score does not change with the horizon.

**SARIMAX details (CV, mean over folds):**
| Horizon | MAE | RMSE | RMSLE | Folds better than baseline |
|---|---|---|---|---|
| 1 h | 43.7 | 67.3 | 0.335 | 6 / 6 |
| 24 h | 84.3 | 124.5 | 0.513 | 3 / 6 |
| 168 h | 90.3 | 131.5 | 0.551 | 2 / 6 |

**LSTM details (CV, mean over folds):**
| Horizon | MAE | RMSE | RMSLE | Folds better than baseline |
|---|---|---|---|---|
| 1 h | 48.5 | 76.0 | 0.299 | 6 / 6 |
| 24 h | 47.4 | 73.8 | 0.293 | 6 / 6 |
| 168 h | 50.6 | 76.7 | 0.310 | 5 / 6 |

Baseline (CV): MAE 59.9, RMSE 101.1, RMSLE 0.468.

**Hold-out (Oct-Dec 2012), RMSLE:** SARIMAX 0.353 / 0.515 / 0.560 at 1 h / 24 h / 168 h; baseline 0.461; LSTM 0.286 / 0.281 / 0.273.

**Stability (std of RMSLE across CV folds):** SARIMAX 0.030 / 0.042 / 0.046 (1 h / 24 h / 168 h); seasonal naive 0.108; LSTM 0.041 / 0.055 / 0.072.

**Selected configurations:**
- SARIMAX: `(1,0,1)(1,1,1,24)`, 90-day sliding training window, chosen on the Jan-Mar 2012 tuning folds (6 configurations, 39.5 min); mean fit time 202 s per fold.
- LSTM: lookback 336 h, 32 hidden units, learning rate 0.003, 15 epochs, expanding training window, chosen on the Jan-Mar 2012 tuning folds (8 configurations, 2.3 min on a Colab GPU); mean training time 8 s per fold.

##  Quick Start

1. **Clone repository:**
```
git clone https://github.com/abijithanto/bike-sharing-demand-forecasting-ITLB366_26A---Group-3-.git
cd bike-sharing-demand-forecasting-ITLB366_26A---Group-3-
```

2. **Install dependencies:**
```
pip install -r requirements.txt
```

3. **Add the data:** place Kaggle's `train.csv` in `data/` (in Colab: upload it to `/content/`).

4. **Run the notebooks in this order** (Kernel > Restart and Run All):
```
notebooks/01_joint_eda.ipynb
notebooks/02_individual_abijith.ipynb     (about 1.5-2 hours on Colab CPU)
notebooks/02_individual_adam.ipynb        (GPU runtime recommended)
notebooks/03_group_comparison.ipynb       (needs results/abijith.csv and results/adam.csv)
```
Each individual notebook has a `QUICK` switch at the top for a fast smoke test. Colab files are deleted when the session ends: download the CSVs and commit them to `results/`.

## Requirements
```
pandas
numpy
matplotlib
seaborn
statsmodels
torch
jupyter
```

## Division of Work

| Member | Model | Joint notebook( Joint EDA + Group Comparison) | Other |
|---|---|---|---|
| Abijith ANTO | Baseline + SARIMAX (s=24, weather regressors) | Section 2 (data overview, time structure),Section 4 (trend, seasonality, weather effects) |Accuracy by horizon, Stability and degradation, Repository, README, reference check |
| Adam DHAOUI | Baseline + LSTM encoder-decoder | Section 3 (target, outliers),Section 6 (summary) |Improvement over the baseline, fold by fold, Group discussion draft, proofreading |
| Both | | Section 5 (problem definition, validation strategy) | `Group Comparison.ipynb` |

*(Proposed split after the group went from three to two members; adjust to what you actually agreed.)*

## Key Insights

- **Seasonal naive** is a strong benchmark at 24 h and 168 h because it already contains the weekly pattern; it is hard to beat with a model that has a single daily profile.
- **SARIMAX (s=24)** is excellent for next-hour forecasts and fully interpretable (weather and calendar effects as multiplicative factors, e.g. about 6% lower demand in rain/snow), but cannot separate working-day and weekend profiles: its largest errors are the commuting peaks (08:00, 17:00-18:00) on non-working days. Seasonal differencing (`D = 1`) improved validation RMSLE by about 5-6% but doubled the fit time, and the seasonal MA term sits at the invertibility boundary (-0.998), hinting at a nearly fixed daily template.
- **LSTM** is the most accurate model at every horizon (RMSLE 11% lower than SARIMAX at 1 h, 43-44% lower at 24 h and 168 h). It reproduces both the two commuter peaks on working days and the single midday peak at weekends: at 08:00 on non-working days its MAE is about 35, against about 290 for SARIMAX. Hour of day and past demand are its most important inputs (permutation importance). Its weaknesses are under-predicted evening peaks on working days, holidays the calendar does not flag (Easter Sunday), a slight downward bias from training on the log scale, and the lack of interpretable coefficients.
- **Business relevance:** day-ahead forecasts support rebalancing bikes and staffing redistribution vans; week-ahead forecasts support shift planning and the scheduling of maintenance in low-demand windows. The LSTM is recommended for both day-ahead and week-ahead forecasts; SARIMAX remains useful for explaining weather and calendar effects.
- **Limitations:** weather is assumed known over the horizon (optimistic); only days 1-19 of each month are available; one dataset covering two years; two models.

##  References

- Fanaee-T, H. and Gama, J. (2014) 'Event labeling combining ensemble detectors and background knowledge', *Progress in Artificial Intelligence*, 2(2-3), pp. 113-127.
- Kaggle (2014) Bike Sharing Demand. Available at: https://www.kaggle.com/competitions/bike-sharing-demand.

##  AI Disclosure

"Throughout the preparation of this notebook, AI tools were used. **Perplexity** was used to plan the project, draft the notebook structure and code, and suggest the validation design. Prompts included: 'Create a comparison notebook that fits no models. It should only read two exported result files, abijith.csv and adam.csv. Import warnings, shutil, Path, numpy, pandas, matplotlib and seaborn, silence warnings, and use the whitegrid theme. Create /content/results. If either CSV sits in /content and isn't yet in that folder, move it there. Set RES to the first existing folder among "../results", "results" and "/content/results". Set FIG to a "figures" folder beside RES and create it. Build a dict of the two file paths and assert that neither is missing, with a helpful message telling the user to run the individual notebooks and copy the CSVs into results/. Read both files with "origin" parsed as dates. For each, print the row count, the models, the splits and the horizons.,Group by split, horizon and model, and average mae, rmse and rmsle. Unstack the model level into columns, swap the column levels, and reindex to a MultiIndex of ORDER by [mae, rmse, rmsle]. Round to 3 decimals and show it.'. All AI-generated contributions were critically evaluated, run on the real data, and rewritten where needed. Available at: https://www.perplexity.ai/session/579675d4-0696-41a6-9fdc-ea251693b4cc?view=thread"
