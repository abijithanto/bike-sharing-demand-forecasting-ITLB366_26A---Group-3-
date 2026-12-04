# Project Report: Bike Sharing Demand Forecasting

**Module:** Advanced Forecasting Techniques for Data Scientists
**Group members:** Abijith, Ali, Adam
**Dataset:** Capital Bikeshare hourly demand, Washington DC, 2011-2012 ([Kaggle: Bike Sharing Demand](https://www.kaggle.com/competitions/bike-sharing-demand/data); original data: Fanaee-T and Gama, 2014)
**Repository:** <paste GitHub repo link here>

---

## 1. Project summary

We forecast hourly bike rental demand (`count`) at multiple horizons (to be confirmed in the joint notebook, e.g. 1h, 24h, 168h). The group jointly performs the EDA and agrees the validation strategy (rolling-origin plus a final hold-out). Each member then implements one baseline and one forecasting model of a different type, and we compare results at group level.

---

## 2. Division of work

Target: approximately **1,500 words per member** (markdown explanations, comments and discussion in the notebooks; code and outputs are not counted).

### 2.1 Joint notebook (`notebooks/01_joint_eda.ipynb`): group work

| Section | Responsible | Content | Words |
|---|---|---|---|
| Data overview and structure | **Abijith** | Time span, frequency, gaps between train blocks (days 1-19 of each month), missing values, data types, datetime features | ~350 |
| Target analysis and outliers | **Ali** | Distribution of `count`, outliers, anomalies (e.g. weather = 4, humidity = 0), log1p transform and why | ~350 |
| Trend and seasonality | **Adam** | Hourly, weekly, monthly and yearly patterns, growth 2011 to 2012, decomposition, ACF/PACF, weather and working-day effects | ~350 |
| Problem definition and validation strategy | **All (joint)** | Target, horizons, exogenous-feature assumption, preprocessing, rolling-origin folds, final hold-out, metrics | ~300 (shared) |

### 2.2 Individual notebooks (`notebooks/02_individual_<name>.ipynb`)

| Member | Model type | Model | Baseline | Words |
|---|---|---|---|---|
| **Abijith** | Classical statistical | SARIMAX or ETS with Fourier terms and weather exogenous variables | Seasonal naive (same hour last week) | ~1,000 |
| **Ali** | Machine learning | LightGBM or XGBoost with calendar, lag and weather features | Seasonal naive (same hour last week) | ~1,000 |
| **Adam** | Advanced / deep learning | LSTM (or Prophet) | Seasonal naive (same hour last week) | ~1,000 |

Each individual notebook contains the following sections, with the approximate words per section:

| Section | Words |
|---|---|
| 1. Model choice and justification | ~200 |
| 2. Implementation (baseline and model) | ~150 |
| 3. Hyperparameter tuning approach (time-ordered validation only) | ~150 |
| 4. Evaluation vs baseline (multiple metrics, folds, horizons, plots) | ~200 |
| 5. Discussion: accuracy, stability, interpretability, computational cost | ~200 |
| 6. Reflection: challenges, consistency across horizons and metrics, limitations | ~100 |

### 2.3 Supporting responsibilities

| Responsibility | Responsible | Deliverable | Words equivalent |
|---|---|---|---|
| Repo owner, README, final merge, Harvard reference check | **Abijith** | `README.md`, reference list in all notebooks | ~150 |
| Shared validation framework and metrics (MAE, RMSE, RMSLE, optional sMAPE) | **Ali** | `src/evaluate.py` (or shared notebook function) with short markdown explanation | ~150 |
| AI-use disclosure log, group comparison and discussion draft, final proofreading | **Adam** | `AI_log.md`, group discussion section | ~150 |

### 2.4 Group discussion (added to each person's notebook)

| Section | Responsible | Words |
|---|---|---|
| Which model performed best and why; differences by horizon and metric | Drafted by **Adam**, reviewed by all | ~100 per notebook |
| Business relevance (rebalancing, staffing, maintenance windows) | Drafted by **Adam**, reviewed by all | (included above) |

### 2.5 Total per member

| Member | Joint EDA | Individual notebook | Supporting role | Group discussion | **Total** |
|---|---|---|---|---|---|
| Abijith | ~350 | ~1,000 | ~150 | shared | **~1,500** |
| Ali | ~350 | ~1,000 | ~150 | shared | **~1,500** |
| Adam | ~350 | ~1,000 | ~150 | shared | **~1,500** |

The shared problem-definition section (~300 words) and the group discussion (~100 words) are written jointly and reused in each notebook.

---

## 3. Timeline

| Day | Task | Owner(s) |
|---|---|---|
| Day 0 | Repo setup, folder structure, AI log, branches | Abijith (all clone) |
| Day 1 | Joint EDA (three parallel sections), merge, problem definition | All |
| Day 2 AM | Shared evaluation code written, reviewed, frozen on `main` | Ali (all review) |
| Day 2 PM | Baseline and first model version | Individual |
| Day 3 | Tuning, evaluation, discussion, export `results/<name>.csv` | Individual |
| Day 4 | Group comparison, README cleanup, final checks, Moodle submission | All (Adam leads discussion, Abijith leads final merge) |

---

## 4. Version control and collaboration rules

- Each member works on their own branch (e.g. `abijith/eda`, `ali/evaluation`, `adam/lstm`).
- Work is merged into `main` through pull requests, reviewed by at least one teammate.
- Commit messages describe the change (e.g. `Add gap analysis between train blocks`).
- `git pull origin main` before starting work, push before stopping.
- Contributions are evidenced by commit history and pull requests (free-rider policy).

---

## 5. Submission checklist (each member)

- [ ] Joint notebook (EDA, problem definition, validation strategy) with GitHub link
- [ ] Individual notebook (implementation, tuning, evaluation, reflections)
- [ ] Notebooks run top to bottom (Restart and Run All) with outputs and markdown cells
- [ ] Harvard references used consistently
- [ ] AI disclosure included (tools, prompts, critical evaluation statement)
- [ ] Repo accessible to the seminar leader
- [ ] Submitted on Moodle

---

## 6. Sign-off

| Member | Agrees to the above | Date |
|---|---|---|
| Abijith | | |
| Ali | | |
| Adam | | |
