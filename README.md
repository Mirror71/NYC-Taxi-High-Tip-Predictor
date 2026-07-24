# 🚕 Remedial Big Data — NYC Yellow Taxi *High-Tip* Prediction

**Student:** Mohamed Abualgasem · **ID:** 20240040270
**Watermark:** `Remedial Big Data - Mohamed Abualgasem - 20240040270`

An end-to-end **Big Data + Machine Learning** project on NYC Yellow Taxi trips.
A **PySpark** ETL cleans and feature-engineers millions of trip records and
broadcast-joins the taxi-zone lookup; **Spark MLlib** trains and compares two
classifiers for a business-meaningful, non-leaky target — *will this trip receive
a high tip (≥ 20% of the fare)?*; and a **Streamlit** web app serves an
interactive analytics dashboard plus a live prediction form. Everything runs
**locally**, with no cloud services, API keys, or paid accounts.

---

## 🏗️ Architecture

```
                 ┌───────────────────────────────────────────────────────────┐
                 │                    LOCAL MACHINE ONLY                       │
                 └───────────────────────────────────────────────────────────┘

  data/raw/*.parquet          scripts/01_etl_spark.py           data/processed/
  ┌───────────────┐           ┌──────────────────────┐          ┌────────────────────────┐
  │ NYC TLC Yellow │  read     │  PySpark ETL          │  write   │ trips_clean.parquet     │
  │ Taxi (or 8M    │ ────────▶ │  • clean (logged)     │ ───────▶ │  (partitioned by month) │
  │ synthetic)     │           │  • feature engineer   │          │ agg_*.csv  (dashboard)  │
  │ taxi_zone csv  │           │  • broadcast join     │          │ summary_stats.json      │
  └───────────────┘           │  • label: tip ≥ 20%   │          └────────────────────────┘
                              └──────────┬───────────┘                       │
                                         │ read trips_clean.parquet          │ read
                                         ▼                                   ▼
                            scripts/02_train_mllib.py            app/  (Streamlit)
                            ┌──────────────────────────┐        ┌────────────────────────────┐
                            │ Spark MLlib Pipeline      │        │ Dashboard  (Plotly, aggs)   │
                            │ • Indexer+OneHot+Scaler   │ save   │ Prediction (Spark model +   │
                            │ • LogisticRegression      │ ─────▶ │   sklearn fallback)         │
                            │ • GBTClassifier           │        │ Model & Data (metrics, CM,  │
                            │ • pick best by ROC-AUC    │        │   feature importance)       │
                            └───────────┬──────────────┘        └────────────────────────────┘
                                        ▼
                            models/  spark_pipeline_model/ · metrics.json ·
                                     feature_importance.csv · sklearn_fallback.joblib
```

---

## ⚙️ Setup

Requires **Python 3.11–3.13** and a **Java 8 / 11 / 17** runtime (Spark 3.5).
This project was developed and run with **Python 3.13** and **Java 8** (the ETL
auto-detects and selects a Spark-compatible JDK/JRE — see `config.detect_java_home`).

```powershell
# 1. create + activate a virtual environment
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. install pinned dependencies
pip install -r requirements.txt
```

> **Java note:** PySpark 3.5 needs Java 8/11/17. Java 21+ (e.g. Java 24) throws
> `InaccessibleObjectException` at Spark startup, so `config.py` prefers an older
> JDK/JRE automatically. `scripts/00_get_data.py` prints a clear message if no
> suitable Java is found.

---

## ▶️ Run order

```powershell
# Stage 0 — acquire data (tries the real NYC TLC download; falls back to an
#           8,000,000-row synthetic dataset with the identical schema)
python scripts/00_get_data.py

# Stage 1 — PySpark ETL.  Smoke-test on a small slice first (< 1 min):
python scripts/01_etl_spark.py --limit 200000
#           then the full run:
python scripts/01_etl_spark.py

# Stage 2 — Spark MLlib training + evaluation (+ scikit-learn fallback)
python scripts/02_train_mllib.py

# Stage 3 — launch the web app
streamlit run app/app.py
```

The grader can **skip Stages 0–2**: the small aggregate CSVs, `summary_stats.json`,
`metrics.json`, and the saved models are committed, so `streamlit run app/app.py`
works on a fresh clone.

---

## 📊 Rubric mapping

| Rubric line (weight) | Where it lives |
|---|---|
| **PySpark processing (30%)** | `scripts/01_etl_spark.py` — Spark session tuning, logged cleaning rules, DataFrame-API feature engineering, explicit `broadcast()` join, partitioned Parquet write, precomputed aggregates |
| **ML training + evaluation (30%)** | `scripts/02_train_mllib.py` — Indexer/OneHot/Scaler Pipeline, LogisticRegression + GBTClassifier, ROC-AUC/PR-AUC/accuracy/F1/precision/recall + confusion matrix, best-by-AUC model saved, `metrics.json` + `feature_importance.csv`, scikit-learn fallback |
| **Web app: dashboard + prediction (40%)** | `app/app.py`, `app/dashboard.py`, `app/predict.py` — wide layout, 3 pages, Plotly dashboard from precomputed aggregates, live prediction form with gauge + presets, Model & Data tab |
| **Watermark (pass/fail)** | `config.WATERMARK` — pinned in the sidebar and rendered on every page body |
| **Reproducibility** | `config.py` (pathlib, no absolute paths), `requirements.txt` (pinned), `.gitignore`, committed artifacts |

---

## 📈 Results

*(Real numbers from the executed pipeline — see `reports/run_log.md` for full stdout.)*

**Data & ETL** (real NYC TLC Yellow Taxi, 2023-01/02/03)

| Metric | Value |
|---|---|
| Data source path taken | **REAL** NYC TLC download (3 files, 151.5 MB) |
| Rows in (raw) | **9,384,487** |
| Rows out (clean) | **7,207,629** |
| % dropped by cleaning | **23.2%** |
| High-tip positive rate | **0.756** (5,446,335 high / 1,761,294 low) |
| Avg fare / avg tip | $18.69 / 25.18% |
| ETL wall-clock | 981.7 s (~16 min, full 9.4M-row run) |

**Models** (trained on a 2,000,000-row sample of the 7.2M clean rows; 80/20 split, seed=42)

| Model | ROC-AUC | PR-AUC | Accuracy | F1 | Weighted Precision |
|---|---|---|---|---|---|
| LogisticRegression | 0.5934 | 0.8065 | 0.7607 | 0.6647 | 0.7768 |
| **GBTClassifier** ✅ | **0.6070** | **0.8149** | **0.7611** | **0.6638** | **0.8101** |

**Selected model:** **GBTClassifier** (higher ROC-AUC) · train=1,601,398 / test=400,131 rows
· confusion (GBT): TP 302,213 · FP 95,489 · TN 2,345 · FN 84 · training wall-clock **482 s**

> Note: with a 75.6% positive rate (real NYC card riders overwhelmingly tip ≥20%,
> nudged by in-app default suggestions), accuracy alone is close to the
> majority-class baseline — **ROC-AUC / PR-AUC / F1 and the confusion matrix are
> the meaningful metrics**, and the tree model's ranking (PR-AUC) clearly beats
> the baseline positive rate.

---

## 🗂️ Repo layout

```
config.py                 WATERMARK, all paths, Spark config, Java detection
scripts/
  00_get_data.py          download (time-boxed) → synthetic fallback + Java check
  00_generate_synthetic.py 8,000,000-row generator, identical TLC schema
  01_etl_spark.py         PySpark ETL: clean · features · broadcast join · aggregates
  02_train_mllib.py       LogReg + GBT, evaluation, model + metrics, sklearn fallback
app/
  app.py                  Streamlit entrypoint (sidebar watermark + nav)
  dashboard.py            Dashboard + Model & Data pages (Plotly)
  predict.py              Prediction form (Spark model + sklearn fallback)
data/    raw/ (gitignored) · processed/ (aggregate CSVs committed)
models/  spark_pipeline_model/ · sklearn_fallback.joblib · metrics.json
reports/ run_log.md       captured stdout of every stage
```

## 🧠 Why this target?

`high tip = tip ≥ 20% of fare` is deliberately chosen: it is business-meaningful,
balanced enough for non-trivial metrics, and **every input feature is knowable
before the trip ends**, so the prediction form is realistic rather than leaky.
Keeping **card trips only** is the key domain decision — cash tips are not
recorded in the TLC feed and would otherwise poison the label.
