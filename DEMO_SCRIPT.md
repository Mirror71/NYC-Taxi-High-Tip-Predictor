# 🎬 DEMO SCRIPT — 3-minute video walkthrough

**Project:** Remedial Big Data — NYC Yellow Taxi *High-Tip* Prediction
**Student:** Mohamed Abualgasem — 20240040270
**Watermark (must be on screen the whole time):** `Remedial Big Data - Mohamed Abualgasem - 20240040270`

> Tip: have the app already running (`streamlit run app/app.py`) in one browser tab
> and VS Code open on `scripts/01_etl_spark.py` in another before you hit record.

---

## 0:00 – 0:20 — Intro + watermark (20s)

> "Hi, I'm Mohamed Abualgasem, student number 20240040270. This is my Remedial
> Big Data project: an end-to-end pipeline on **NYC Yellow Taxi** trips that
> predicts whether a trip will get a **high tip** — 20% of the fare or more —
> using **PySpark**, **Spark MLlib**, and a **Streamlit** web app."

**On screen:** the running app. Point the cursor at the yellow watermark banner
pinned at the top of the sidebar. Say: *"You'll see my watermark on every page."*

---

## 0:20 – 1:00 — PySpark ETL walkthrough (40s)

**On screen:** `scripts/01_etl_spark.py`, scroll to the `clean()` function.

> "Stage 1 is the PySpark ETL. I read **9.4 million** raw rows from three months
> of real NYC taxi data, then clean them with domain rules — each rule logs how
> many rows it drops. The most important one is this:"

**Point at:** `keep payment_type == 1 (card only)`.

> "I keep **card payments only**, because in the TLC data **cash tips are never
> recorded** — they show up as zero. If I kept cash trips, they'd all look like
> zero-tip trips and poison my label. That's the key domain decision."

> "Then I engineer features — pickup hour, rush-hour flag, average speed,
> fare-per-mile — and do a **broadcast join** to the taxi-zone lookup to attach
> the pickup borough. After cleaning I have **7.2 million** rows."

---

## 1:00 – 1:40 — MLlib training + metrics (40s)

**On screen:** `scripts/02_train_mllib.py`, then `models/metrics.json`.

> "Stage 2 trains two Spark MLlib models on an 80/20 split: a **Logistic
> Regression** baseline and a **Gradient-Boosted Trees** model. The pipeline
> does StringIndexer plus OneHotEncoder on the categoricals, and StandardScaler
> on the numerics."

**Open `metrics.json`.**

> "The GBT wins with a ROC-AUC of **0.607** versus **0.593** for logistic
> regression, about **76%** accuracy and a **0.81 PR-AUC**. I save the better
> pipeline, and I also train a small scikit-learn model as a fallback in case
> Spark can't start on a demo machine."

---

## 1:40 – 2:40 — Live app demo + a prediction (60s)

**On screen:** the app. **Dashboard tab.**

> "Here's the dashboard — it reads only small precomputed aggregates, so it's
> instant. Trips by hour with the high-tip rate overlaid, daily volume, the
> busiest pickup zones colored by revenue, and high-tip rate by day of week."

**Click the Prediction tab.**

> "Now a live prediction. I'll load an example trip —"

**Click the "Late-night Manhattan short hop" preset, then "Predict tip".**

> "— a late-night Manhattan ride. The model says **high tip likely**, with the
> probability on this gauge. Every input here is known *before* the tip is
> decided, so it's a realistic prediction, not a leaky one."

**Click the Model & Data tab.**

> "And this tab shows both models' metrics, the confusion matrix, and the GBT
> feature importances."

---

## 2:40 – 3:00 — Wrap (20s)

> "So that's the full pipeline: **PySpark** cleans and joins millions of rows,
> **Spark MLlib** trains and compares two classifiers, and a **Streamlit** app
> serves both an analytics dashboard and a live prediction form — all running
> locally. My watermark is on the sidebar and every page. Thanks for watching."

**On screen:** end on the sidebar watermark banner.

---

### Real numbers used above (from this run)
- Raw rows: **9,384,487** → clean rows: **7,207,629** (23.2% dropped)
- LogReg ROC-AUC **0.593** · GBT ROC-AUC **0.607**, PR-AUC **0.815**, accuracy **76.1%**
- Selected model: **GBTClassifier** · high-tip positive rate **75.6%**
