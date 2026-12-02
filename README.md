# Neshan search CTR prediction

Predict whether a user clicks the point shown for a map search, using the query text, search location, time and
point metadata. Built on 609,010 search impressions from April 2025 (30 days) with a strictly chronological
evaluation and history features that cannot see the future.

**Result in one line:** LightGBM reaches ROC-AUC 0.666 and 5.6x lift in the top 1% of scores on a held-out
3-day test period, versus 0.635 / 3.9x for logistic regression and 0.593 / 2.2x for the point's past CTR alone.

## Data

| Table | Rows | Content |
|---|---|---|
| `click.csv` | 609,010 | `search_id`, `point_id`, `clicked` |
| `search.csv` | 609,010 | query text, search location (WKB), time |
| `points.csv` | 996 | name, category, location, work hours, comments, score |

Each `search_id` appears once: every row is **one impression of one point**. This is impression-level CTR
prediction, not query-level ranking. Overall CTR is 7.1% (about 13 non-clicks per click); 919 of the 996 points
are ever shown. The data is not included in the repo (`data/` is git-ignored).

Key EDA facts (`notebooks/01_eda.ipynb`):
- CTR is 9.9% within 1 km of the search location and 5-6% beyond 3 km.
- CTR is 13.4% when the query is a substring of the point name (or the reverse), 6.6% otherwise.
- About 80% of distinct queries occur exactly once (38% of rows), so the raw query is a risky categorical feature.
- `work_hours` keys run **Saturday..Friday** (key 7 is closed for 46% of points), not Monday..Sunday.
- 2025-04-02, a public holiday, has the highest daily CTR of the month (9.65%).

![CTR by distance](reports/figures/distance.png)
![Daily CTR](reports/figures/daily_ctr.png)

## Method

**Split (chronological).** Train: before the last 7 days (421,878 rows, CTR 7.21%). Validation: next 4 days
(89,941 rows, 7.32%), used only for early stopping and calibration fitting. Test: last 3 days (97,191 rows,
6.43%), used for reporting. The base rate drops in the test period, which matters for calibration (below).

**Features** (`src/features.py`):
- Geometry: haversine distance between search and point, coordinates.
- Time: hour, day of week, Thursday/Friday weekend flag, holiday flag.
- Opening hours: open/closed at search time from `work_hours` (corrected weekday mapping, overnight spill).
- Query-name relevance: exact / substring / token overlap, and char 2-4-gram TF-IDF cosine (robust to Persian typos).
- Past-only history statistics for point, category, query, point x query and category x query: number of earlier
  impressions, earlier clicks and a Bayesian-smoothed CTR, all computed from rows strictly before the current row.

**Leakage control.** Chronological split; the CTR prior comes from the training period only; history features
exclude the current row; the test set is used once. Assumption: in production, click labels of earlier
impressions are available when scoring a later one.

**Model.** LightGBM, learning rate 0.03, 31 leaves, early stopping on validation LogLoss.

## Results (test period, 97,191 impressions)

| Model | ROC-AUC | PR-AUC | LogLoss | lift@1% | lift@10% |
|---|---|---|---|---|---|
| Constant (train CTR) | 0.5000 | 0.0643 | 0.2390 | 1.03 | 0.94 |
| Point's smoothed past CTR only | 0.5933 | 0.0909 | 0.2359 | 2.21 | 1.81 |
| Logistic regression (8 features) | 0.6351 | 0.1270 | 0.2302 | 3.91 | 2.44 |
| LightGBM, first version | 0.6592 | 0.1516 | 0.2263 | 5.22 | 2.72 |
| **LightGBM, final** | **0.6657** | **0.1602** | **0.2253** | **5.54** | **2.79** |
| Final + static `ctr`/`impression` columns | 0.6650 | 0.1605 | 0.2253 | 5.62 | 2.75 |

Single run, seed 42. The first version used the raw query as a high-cardinality categorical feature, the
static `ctr` / `impression` columns of `points.csv` and the Monday-based opening-hours mapping. The final model
drops the raw-query categorical, adds the TF-IDF similarity, the category x query history and the holiday flag,
and fixes the weekday mapping. The last row shows the static columns add nothing (they are also of unknown
time window), so they are left out.

### Is the improvement real?

Three seeds per model (mean ± std) and a paired block bootstrap over test hours (300 resamples, final minus first version):

| Model | ROC-AUC | PR-AUC | LogLoss | lift@1% |
|---|---|---|---|---|
| First version | 0.6589 ± 0.0004 | 0.1517 ± 0.0001 | 0.2263 ± 0.0001 | 5.26 ± 0.10 |
| Final | 0.6655 ± 0.0003 | 0.1610 ± 0.0007 | 0.2252 ± 0.0001 | 5.66 ± 0.11 |

| Difference | Mean | 95% interval |
|---|---|---|
| ROC-AUC | +0.0070 | [0.0043, 0.0093] |
| PR-AUC | +0.0094 | [0.0061, 0.0130] |
| LogLoss improvement | +0.0012 | [0.0008, 0.0015] |

The improvement is positive in every bootstrap resample and far larger than seed-to-seed variation.
It is modest in absolute terms, and it is measured on one 3-day test window.

### Calibration under drift

The test CTR (6.43%) is lower than the training CTR (7.21%), so a model trained on earlier data over-predicts.
Calibration of the final model (average of 3 seeds), with `ece_q20` = expected calibration error over 20 equal-count bins:

| Method | Mean prediction | ece_q20 | LogLoss | PR-AUC | lift@1% |
|---|---|---|---|---|---|
| Raw | 0.0698 | 0.0071 | 0.2251 | 0.1617 | 5.74 |
| Platt scaling on validation | 0.0699 | 0.0061 | 0.2250 | 0.1617 | 5.74 |
| Isotonic regression on validation | 0.0698 | 0.0064 | 0.2254 | 0.1547 | 5.48 |
| **Rolling 24 h rescaling** | **0.0652** | **0.0048** | **0.2249** | 0.1616 | 5.67 |
| Rolling 72 h rescaling | 0.0666 | 0.0058 | 0.2249 | 0.1616 | 5.66 |

Observed test CTR: 0.0643. Rolling rescaling multiplies each prediction by (observed CTR / mean prediction) over the
previous 24 hours, using only earlier rows. It reduces calibration error by about a third without changing ranking
quality; isotonic regression hurts PR-AUC.

![Reliability diagram on the test period](reports/figures/reliability.png)

## Online service (stateful scoring)

History features need live state, so the service is not just "load model, predict": it keeps counters of
impressions and clicks per point, category, query, point x query and category x query, exactly the statistics
the model was trained on.

```
POST /predict    query, point_id, lat, lon, time  ->  ctr (calibrated), ctr_raw, rolling_scale
POST /feedback   search_id, clicked               ->  counters + hourly recalibration bins updated
GET  /stats      history size, global CTR, pending impressions
GET  /health
```

- `src/online.py`: `OnlineState` (counters), `Featurizer` (the features of `src/features.py` for one request),
  `Scorer` (features + model + rolling 24 h rescaling + pending-impression bookkeeping).
- `src/train_final.py` trains the final model and exports `artifacts/serving/` (model, metadata, points table,
  TF-IDF vectorizer, warm-started counters built from all 609,010 historical impressions).
- **Training/serving parity.** `python -m src.parity_check` replays the last N impressions one at a time through the
  online code (state built only from earlier rows, label fed back after each request) and compares every feature
  and the model output with the batch pipeline; it also checks the online rolling-scale logic against the
  vectorised offline version. It exits non-zero on any mismatch. Two details mattered: the batch pipeline computes
  smoothed CTRs in float32, and values sitting exactly on a tree split threshold flip sides if the online code
  uses float64, so the online features mirror batch arithmetic and dtypes.

```bash
python -m src.train_final
python -m src.parity_check --n 3000
uvicorn serve.app:app --port 8000          # interactive docs at http://localhost:8000/docs
pytest -q                                   # unit tests + 6 HTTP tests (the HTTP tests need artifacts/serving)
python scripts/demo_client.py              # one /predict, its /feedback, then /stats (service must be running)

docker build -t neshan-ctr .               # build after train_final: artifacts/serving is copied in
docker run -p 8000:8000 neshan-ctr
```

Service assumptions: naive timestamps are Iran local time (as in the data); counters are updated when feedback
arrives (impressions without feedback are not counted); state lives in one process's memory, so run a single worker
and let the service save its state (`state_live.joblib`) on shutdown. Concurrent workers or replicas would need an
external store such as Redis.

## Limitations

- One 30-day window and one 3-day test period: no evidence yet about other months or seasons.
- ROC-AUC 0.666 is modest; the available fields carry limited signal.
- Logs contain only the point that was shown, so re-ranking cannot be evaluated offline (no counterfactuals).
- Rolling recalibration assumes click labels arrive within about an hour; it was evaluated on one drift episode.
- The first version was not rescaled in the calibration comparison, and the intermediate steps (opening-hours fix,
  TF-IDF, category x query, holiday) were not tested one by one for significance.

## Repository

```
src/            config, data, features, models, evaluation, experiments, robustness, online scoring, parity check
serve/          FastAPI app
tests/          unit tests for the online logic + HTTP tests for the service
scripts/        demo_client.py
notebooks/      01_eda.ipynb (exploration only)
reports/        metrics CSVs and figures
data/           raw CSVs (git-ignored)
artifacts/      exported model + live state (git-ignored)
.github/        CI (compile check + tests)
Dockerfile, requirements.txt, requirements-serve.txt
```

## Reproduce

```bash
pip install -r requirements.txt
# put click.csv, search.csv, points.csv in data/
python -m src.run_experiments                     # baselines, model versions, ablations -> reports/experiments_test.csv
python -m src.robustness --seeds 3 --boot 300     # seeds, bootstrap, calibration -> reports/
```
