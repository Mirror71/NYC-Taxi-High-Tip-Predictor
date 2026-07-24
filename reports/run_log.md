# Run Log — real captured console output

Machine: Windows 10, Python 3.13 (venv), Java 8 (jre1.8.0_451), PySpark 3.5.9.
All output below is the actual stdout captured during execution.

---

## Stage 0 — Data acquisition (`scripts/00_get_data.py`)

```
======================================================================
STAGE 0 — DATA ACQUISITION
======================================================================
[java] Using JAVA_HOME = C:\Program Files\Java\jre1.8.0_451
[java] java version "1.8.0_451"
[download] GET https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv
[download] OK  taxi_zone_lookup.csv  (0.0 MB)
[download] GET https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet
[download] OK  yellow_tripdata_2023-01.parquet  (47.7 MB)
[download] GET https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-02.parquet
[download] OK  yellow_tripdata_2023-02.parquet  (47.7 MB)
[download] GET https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-03.parquet
[download] OK  yellow_tripdata_2023-03.parquet  (56.1 MB)
[data] PATH TAKEN: real NYC TLC download
[data] raw parquet files: 3  total 151.5 MB
[data] zone lookup present: True
[data] acquisition wall-clock: 178.8s
```

**Path taken:** real NYC TLC download (3 monthly files, 2023-01/02/03).

---

## Stage 1 — PySpark ETL, smoke test (`scripts/01_etl_spark.py --limit 200000`)

```
[read] reading 3 parquet file(s) with canonical schema
[read] --limit active: capped to 200,000 rows
[read] raw row count: 200,000
[clean] drop nulls in required cols                dropped            0  (remaining 200,000)
[clean] keep payment_type == 1 (card only)         dropped       50,587  (remaining 149,413)
[clean] trip_distance in [0.1, 100]                dropped        1,956  (remaining 147,457)
[clean] fare_amount in [2.50, 500]                 dropped            3  (remaining 147,454)
[clean] passenger_count in [1, 6]                  dropped        2,530  (remaining 144,924)
[clean] pickup < dropoff                           dropped            1  (remaining 144,923)
[clean] trip duration in [1, 180] min              dropped          362  (remaining 144,561)
[clean] pickup date in [2023-01-01, 2023-04-01)    dropped           19  (remaining 144,542)
[clean] drop exact duplicates                      dropped            0  (remaining 144,542)
[label] class balance -> high-tip(1)=107,390  low-tip(0)=37,147  positive rate=0.743
[agg] wrote 7 aggregate CSVs to data/processed/
ETL SUMMARY
rows in                       200,000
rows out                      144,537
% dropped                       27.73
high-tip positive rate          0.743
avg fare ($)                    21.68
avg tip (%)                     24.52
wall-clock (s)                  203.5
```

---

## Stage 2 — Spark MLlib, smoke test (`scripts/02_train_mllib.py` on 144k rows)

```
[data] cleaned rows available: 144,537
[data] using all 144,537 rows (below 3,000,000 threshold)
[split] train=115,496  test=29,041  (80/20, seed=42)
[model] LogReg  {'roc_auc': 0.5968, 'pr_auc': 0.7963, 'accuracy': 0.7479, 'f1': 0.6486, ...}
[model] GBT     {'roc_auc': 0.6086, 'pr_auc': 0.805, 'accuracy': 0.7481, 'f1': 0.6478, ...}
[select] chosen model by ROC-AUC: GBTClassifier
[select] saved PipelineModel -> models/spark_pipeline_model
[metrics] wrote models/metrics.json
[sklearn] saved sklearn_fallback.joblib
```

---

## Stage 1 — PySpark ETL, FULL run (`scripts/01_etl_spark.py`)

Real captured output from the full run over all 3 monthly TLC files (~9.4M rows):

```
[read] reading 3 parquet file(s) with canonical schema
[read] raw row count: 9,384,487
[clean] starting rows: 9,384,487
[clean] drop nulls in required cols                dropped      236,179  (remaining 9,148,308)
[clean] keep payment_type == 1 (card only)         dropped    1,737,411  (remaining 7,410,897)
[clean] trip_distance in [0.1, 100]                dropped       67,842  (remaining 7,343,055)
[clean] fare_amount in [2.50, 500]                 dropped          173  (remaining 7,342,882)
[clean] passenger_count in [1, 6]                  dropped      122,494  (remaining 7,220,388)
[clean] pickup < dropoff                           dropped          139  (remaining 7,220,249)
[clean] trip duration in [1, 180] min              dropped       12,385  (remaining 7,207,864)
[clean] pickup date in [2023-01-01, 2023-04-01)    dropped           89  (remaining 7,207,775)
[clean] drop exact duplicates                      dropped            0  (remaining 7,207,775)
[label] class balance -> high-tip(1)=5,446,335  low-tip(0)=1,761,294  positive rate=0.756
[write] cleaned parquet -> data/processed/trips_clean.parquet (partitioned by month)
[agg] wrote 7 aggregate CSVs to data/processed/
[summary] wrote data/processed/summary_stats.json

======================================================================
ETL SUMMARY
======================================================================
rows in                     9,384,487
rows out                    7,207,629
% dropped                        23.2
high-tip positive rate         0.7556
avg fare ($)                    18.69
avg tip (%)                     25.18
date range            2023-01-01 -> 2023-03-31
wall-clock (s)                  981.7
======================================================================
```

Output artifacts: `data/processed/trips_clean.parquet` (3 month partitions, ~243 MB)
plus 7 aggregate CSVs + `summary_stats.json`.

---

## Stage 2 — Spark MLlib, FULL run (`scripts/02_train_mllib.py`)

Real captured output — trained on a 2M-row sample of the 7.2M clean rows:

```
[data] cleaned rows available: 7,207,629
[data] SAMPLED for training: 2,001,529 of 7,207,629 rows (fraction=0.2775)
[split] train=1,601,398  test=400,131  (80/20, seed=42)

[model] training LogisticRegression (baseline) ...
[model] LogReg  {'roc_auc': 0.5934, 'pr_auc': 0.8065, 'accuracy': 0.7607, 'f1': 0.6647,
                 'weighted_precision': 0.7768, 'weighted_recall': 0.7607,
                 'confusion_matrix': {'tp': 301754, 'fp': 95216, 'tn': 2618, 'fn': 543}}

[model] training GBTClassifier (maxIter=30, maxDepth=5) ...
[model] GBT     {'roc_auc': 0.607, 'pr_auc': 0.8149, 'accuracy': 0.7611, 'f1': 0.6638,
                 'weighted_precision': 0.8101, 'weighted_recall': 0.7611,
                 'confusion_matrix': {'tp': 302213, 'fp': 95489, 'tn': 2345, 'fn': 84}}

[select] chosen model by ROC-AUC: GBTClassifier
[select] saved PipelineModel -> models/spark_pipeline_model
[metrics] wrote models/metrics.json
[sklearn] training fallback on 200,000 rows ...
[sklearn] saved sklearn_fallback.joblib  (train acc 0.760)

======================================================================
TRAINING SUMMARY
======================================================================
chosen model     : GBTClassifier
LogReg  ROC-AUC  : 0.5934   acc 0.7607   f1 0.6647
GBT     ROC-AUC  : 0.607    acc 0.7611   f1 0.6638
wall-clock (s)   : 482.0
======================================================================
```

Artifacts: `models/spark_pipeline_model/` (chosen GBT PipelineModel),
`models/metrics.json`, `models/feature_importance.csv`,
`models/sklearn_fallback.joblib`.

> A benign `DiskBlockManager: Failed to delete ...blockmgr...` warning prints at
> `spark.stop()` on Windows (a temp shuffle file still locked by AV); it occurs
> **after** all artifacts are saved and does not affect results (exit code 0).

---

## Stage 3 — Streamlit app verification (headless)

The app was exercised headlessly with Streamlit's `AppTest` (runs the real
`app/app.py` script) plus a live server boot. Captured results:

```
[Dashboard]    watermark on page body: True   (exception=ElementList())   # no error
[Model & Data] watermark on page body: True   (exception=ElementList())
[Prediction]   watermark on page body: True   (exception=ElementList())   # Spark backend loaded
APPTEST_OK

# dashboard data + both prediction backends:
SUMMARY rows_in=9384487 rows_out=7207629 pos_rate=0.7556
AGG hourly:24  dow:7  borough:8  zone:15  daily:90  dist:21  pax:6   (all load)
METRICS chosen=GBTClassifier
SKLEARN prediction P(high tip)=0.754 -> class=1        # fallback path works
SPARK   prediction class=1 P(high tip)=0.755           # Spark PipelineModel path works

# live server:
HEALTH status=200 body=ok      # `streamlit run app/app.py` boots cleanly
```

All three tabs render with **no exceptions**, the watermark is present on every
page body (and pinned in the sidebar), and both the Spark and scikit-learn
prediction backends produce consistent results (~0.755).
