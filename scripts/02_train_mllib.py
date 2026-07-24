"""
Stage 2 — Spark MLlib training + evaluation  (30% of the grade).

Loads the cleaned Parquet, (optionally) down-samples for tractable training,
builds a feature Pipeline (StringIndexer + OneHotEncoder on categoricals,
VectorAssembler, StandardScaler on numerics), trains and compares two models —
LogisticRegression (baseline) and GBTClassifier — evaluates both with ROC-AUC,
PR-AUC, accuracy, F1, weighted precision/recall and a confusion matrix, saves
the better PipelineModel, and writes metrics.json + feature_importance.csv.

It ALSO trains a small scikit-learn HistGradientBoostingClassifier on a 200k
sample and saves it as models/sklearn_fallback.joblib — a demo-day insurance
policy the Streamlit app uses if Spark cannot initialise on the demo machine.

    python scripts/02_train_mllib.py

Author: Mohamed Abualgasem (20240040270)
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

_JAVA = config.apply_java_home()

from pyspark.ml import Pipeline  # noqa: E402
from pyspark.ml.classification import GBTClassifier, LogisticRegression  # noqa: E402
from pyspark.ml.evaluation import (  # noqa: E402
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import (  # noqa: E402
    OneHotEncoder,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.sql import DataFrame, SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

# Feature groups (declared once, reused for both Spark + sklearn).
CATEGORICAL = ["day_of_week", "pickup_borough", "RatecodeID"]
NUMERIC = [
    "pickup_hour", "passenger_count", "trip_distance", "trip_duration_min",
    "avg_speed_mph", "fare_amount", "fare_per_mile", "is_weekend", "is_rush_hour",
]


def build_spark() -> SparkSession:
    """Create the laptop-tuned SparkSession used for training."""
    print(f"[spark] JAVA_HOME = {_JAVA}")
    spark = (
        SparkSession.builder.appName(config.SPARK_APP_NAME + "-train")
        .master(config.SPARK_MASTER)
        .config("spark.driver.memory", config.SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", config.SPARK_SHUFFLE_PARTITIONS)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.driver.host", "127.0.0.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def build_pipeline_stages() -> list:
    """Build the shared preprocessing stages for the ML Pipeline.

    StringIndexer + OneHotEncoder for each categorical, then VectorAssembler +
    StandardScaler over the numeric block, producing a single ``features``
    column consumed by the classifier appended downstream.
    """
    stages: list = []
    ohe_inputs, ohe_outputs = [], []
    for col in CATEGORICAL:
        idx = StringIndexer(inputCol=col, outputCol=f"{col}_idx", handleInvalid="keep")
        stages.append(idx)
        ohe_inputs.append(f"{col}_idx")
        ohe_outputs.append(f"{col}_ohe")
    stages.append(OneHotEncoder(inputCols=ohe_inputs, outputCols=ohe_outputs, handleInvalid="keep"))

    num_assembler = VectorAssembler(inputCols=NUMERIC, outputCol="num_raw", handleInvalid="skip")
    scaler = StandardScaler(inputCol="num_raw", outputCol="num_scaled", withMean=True, withStd=True)
    stages.append(num_assembler)
    stages.append(scaler)

    final_assembler = VectorAssembler(
        inputCols=ohe_outputs + ["num_scaled"], outputCol="features", handleInvalid="skip"
    )
    stages.append(final_assembler)
    return stages


def evaluate(preds: DataFrame) -> dict:
    """Compute ROC-AUC, PR-AUC, accuracy, F1, precision, recall + confusion.

    The predictions are cached once up front so the six evaluator passes + the
    confusion-matrix aggregation reuse a single materialised DataFrame instead
    of re-running ``model.transform`` seven times (a big saving at full scale).
    """
    preds = preds.select("label", "prediction", "rawPrediction").cache()
    preds.count()  # materialise the cache
    auc = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    ).evaluate(preds)
    pr = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    ).evaluate(preds)

    def mc(metric: str) -> float:
        return MulticlassClassificationEvaluator(
            labelCol="label", predictionCol="prediction", metricName=metric
        ).evaluate(preds)

    acc, f1 = mc("accuracy"), mc("f1")
    wprec, wrec = mc("weightedPrecision"), mc("weightedRecall")

    cm = {f"{r['label']}_{r['prediction']}": r["cnt"] for r in
          preds.groupBy("label", "prediction").agg(F.count("*").alias("cnt")).collect()}
    confusion = {
        "tp": cm.get("1_1.0", 0), "fp": cm.get("0_1.0", 0),
        "tn": cm.get("0_0.0", 0), "fn": cm.get("1_0.0", 0),
    }
    preds.unpersist()
    return {
        "roc_auc": round(auc, 4), "pr_auc": round(pr, 4),
        "accuracy": round(acc, 4), "f1": round(f1, 4),
        "weighted_precision": round(wprec, 4), "weighted_recall": round(wrec, 4),
        "confusion_matrix": confusion,
    }


def train_sklearn_fallback(pdf) -> None:
    """Train + save a scikit-learn fallback model on a 200k-row sample.

    A ~20-line insurance policy: if Spark cannot start on the demo machine, the
    Streamlit app loads this instead and the prediction form still works.
    """
    import joblib
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier

    print(f"[sklearn] training fallback on {len(pdf):,} rows ...")
    # One-hot the same categoricals via pandas; record the exact column order.
    feat = pdf[NUMERIC].copy()
    for col in CATEGORICAL:
        dummies = pd.get_dummies(pdf[col].astype(str), prefix=col)
        feat = pd.concat([feat, dummies], axis=1)
    feature_order = list(feat.columns)
    X = feat.to_numpy(dtype="float32")
    y = pdf["label"].to_numpy(dtype="int32")

    clf = HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=42)
    clf.fit(X, y)
    acc = float((clf.predict(X) == y).mean())
    joblib.dump(
        {"model": clf, "feature_order": feature_order,
         "numeric": NUMERIC, "categorical": CATEGORICAL},
        config.SKLEARN_MODEL_PATH,
    )
    print(f"[sklearn] saved {config.SKLEARN_MODEL_PATH.name}  (train acc {acc:.3f})")


def main() -> None:
    """Train both Spark models, pick the best by AUC, save all artifacts."""
    t0 = time.time()
    config.ensure_dirs()
    spark = build_spark()

    print("=" * 70)
    print("STAGE 2 — SPARK MLlib TRAINING")
    print("=" * 70)

    df = spark.read.parquet(str(config.CLEAN_PARQUET))
    # RatecodeID is categorical here — cast to string so the indexer treats it so.
    df = df.withColumn("RatecodeID", F.col("RatecodeID").cast("int").cast("string"))
    total = df.count()
    print(f"[data] cleaned rows available: {total:,}")

    # Down-sample if huge (explicitly reported, never hidden).
    if total > config.TRAIN_SAMPLE_THRESHOLD:
        frac = config.TRAIN_SAMPLE_TARGET / total
        df = df.sample(withReplacement=False, fraction=frac, seed=42)
        used = df.count()
        print(f"[data] SAMPLED for training: {used:,} of {total:,} rows (fraction={frac:.4f})")
    else:
        used = total
        print(f"[data] using all {used:,} rows (below {config.TRAIN_SAMPLE_THRESHOLD:,} threshold)")

    df = df.cache()
    train, test = df.randomSplit([0.8, 0.2], seed=42)
    n_train, n_test = train.count(), test.count()
    print(f"[split] train={n_train:,}  test={n_test:,}  (80/20, seed=42)")

    prep = build_pipeline_stages()

    # --- Model 1: Logistic Regression (baseline) ---
    print("\n[model] training LogisticRegression (baseline) ...")
    lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=50)
    lr_model = Pipeline(stages=prep + [lr]).fit(train)
    lr_metrics = evaluate(lr_model.transform(test))
    print(f"[model] LogReg  {lr_metrics}")

    # --- Model 2: GBT ---
    print("\n[model] training GBTClassifier (maxIter=30, maxDepth=5) ...")
    gbt = GBTClassifier(featuresCol="features", labelCol="label", maxIter=30, maxDepth=5, seed=42)
    gbt_model = Pipeline(stages=prep + [gbt]).fit(train)
    gbt_metrics = evaluate(gbt_model.transform(test))
    print(f"[model] GBT     {gbt_metrics}")

    # --- pick best by ROC-AUC ---
    if gbt_metrics["roc_auc"] >= lr_metrics["roc_auc"]:
        chosen_name, chosen_model = "GBTClassifier", gbt_model
    else:
        chosen_name, chosen_model = "LogisticRegression", lr_model
    print(f"\n[select] chosen model by ROC-AUC: {chosen_name}")

    if config.SPARK_MODEL_DIR.exists():
        shutil.rmtree(config.SPARK_MODEL_DIR, ignore_errors=True)
    chosen_model.write().overwrite().save(str(config.SPARK_MODEL_DIR))
    print(f"[select] saved PipelineModel -> {config.SPARK_MODEL_DIR}")

    # --- feature importance from the GBT (with human-readable names) ---
    try:
        from pyspark.ml.feature import StringIndexerModel

        gbt_stage = gbt_model.stages[-1]
        importances = gbt_stage.featureImportances.toArray()

        # Map each StringIndexer's integer codes back to their category labels
        # so one-hot features read e.g. "day_of_week=Friday" not "..._ohe_4".
        idx_labels: dict[str, list[str]] = {}
        for st in gbt_model.stages:
            if isinstance(st, StringIndexerModel):
                idx_labels[st.getInputCol()] = list(st.labels)

        def prettify(raw: str) -> str:
            """Turn assembler-internal feature names into readable labels.

            Numeric features come through as ``num_scaled_<i>`` (map by index to
            NUMERIC); one-hot features come through either as ``<col>_ohe_<i>``
            or already-labelled ``<col>_ohe_<label>`` depending on Spark's
            metadata propagation — both are handled.
            """
            if raw.startswith("num_scaled_"):
                suf = raw.rsplit("_", 1)[1]
                return NUMERIC[int(suf)] if suf.isdigit() and int(suf) < len(NUMERIC) else raw
            for col in CATEGORICAL:
                pref = f"{col}_ohe_"
                if raw.startswith(pref):
                    suf = raw[len(pref):]
                    if suf.isdigit():
                        labs = idx_labels.get(col, [])
                        i = int(suf)
                        return f"{col}={labs[i]}" if i < len(labs) else f"{col}=other"
                    return f"{col}={suf}"  # already a category label
            return raw

        attrs = gbt_model.transform(test).schema["features"].metadata["ml_attr"]["attrs"]
        names = [None] * len(importances)
        for group in attrs.values():
            for a in group:
                if a["idx"] < len(names):
                    names[a["idx"]] = prettify(a["name"])
        fi = pd.DataFrame(
            {"feature": [n or f"f{i}" for i, n in enumerate(names)], "importance": importances}
        ).sort_values("importance", ascending=False)
        fi.to_csv(config.FEATURE_IMPORTANCE_PATH, index=False)
        print(f"[fi] wrote {config.FEATURE_IMPORTANCE_PATH} (top: {fi.iloc[0]['feature']})")
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[fi] WARNING could not extract feature importance: {exc}")

    # --- metrics.json ---
    metrics = {
        "chosen_model": chosen_name,
        "train_rows": n_train, "test_rows": n_test,
        "total_clean_rows": total, "rows_used_for_training": used,
        "features": {"categorical": CATEGORICAL, "numeric": NUMERIC},
        "models": {"LogisticRegression": lr_metrics, "GBTClassifier": gbt_metrics},
    }
    with open(config.METRICS_PATH, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"[metrics] wrote {config.METRICS_PATH}")

    # --- sklearn fallback on a 200k pandas sample ---
    sk_frac = min(1.0, config.SKLEARN_SAMPLE_ROWS / max(used, 1))
    pdf = (
        df.sample(withReplacement=False, fraction=sk_frac, seed=7)
        .select(*NUMERIC, *CATEGORICAL, "label")
        .limit(config.SKLEARN_SAMPLE_ROWS)
        .toPandas()
    )
    train_sklearn_fallback(pdf)

    dt = time.time() - t0
    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)
    print(f"chosen model     : {chosen_name}")
    print(f"LogReg  ROC-AUC  : {lr_metrics['roc_auc']}   acc {lr_metrics['accuracy']}   f1 {lr_metrics['f1']}")
    print(f"GBT     ROC-AUC  : {gbt_metrics['roc_auc']}   acc {gbt_metrics['accuracy']}   f1 {gbt_metrics['f1']}")
    print(f"wall-clock (s)   : {dt:.1f}")
    print("=" * 70)

    spark.stop()


if __name__ == "__main__":
    main()
