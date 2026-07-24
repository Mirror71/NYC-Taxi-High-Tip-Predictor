"""
Stage 1 — PySpark ETL  (30% of the grade).

Reads the raw Yellow-Taxi Parquet, cleans it with domain-aware rules (each rule
logged with the exact number of rows it drops), engineers time/speed/price
features with the DataFrame API, broadcast-joins the taxi-zone lookup to attach
a geographic dimension, derives the binary "high-tip" label, writes the cleaned
data partitioned by month, and precomputes every small aggregate the Streamlit
dashboard needs (so the app never scans the full dataset at page load).

Run a fast smoke test first, then the full run:
    python scripts/01_etl_spark.py --limit 200000
    python scripts/01_etl_spark.py

Author: Mohamed Abualgasem (20240040270)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# Java must be pointed at a Spark-compatible JDK/JRE BEFORE Spark starts.
_JAVA = config.apply_java_home()

from pyspark.sql import DataFrame, SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
from pyspark.sql.functions import broadcast  # noqa: E402


# ---------------------------------------------------------------------------
# Spark session
# ---------------------------------------------------------------------------
def build_spark() -> SparkSession:
    """Create a laptop-tuned local SparkSession.

    Key settings: ``local[*]`` master, 4g driver memory, only 32 shuffle
    partitions (the 200 default is pathologically slow on a single machine),
    and Arrow enabled for fast Spark<->pandas conversion of the small
    aggregates.
    """
    print(f"[spark] JAVA_HOME = {_JAVA}")
    spark = (
        SparkSession.builder.appName(config.SPARK_APP_NAME)
        .master(config.SPARK_MASTER)
        .config("spark.driver.memory", config.SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", config.SPARK_SHUFFLE_PARTITIONS)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.driver.host", "127.0.0.1")
        # LEGACY time-parser supports the 'u' (1=Mon..7=Sun) day-of-week pattern
        # used in feature engineering; Spark 3's default rejects it.
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


# Canonical (name, spark_type) for the columns the pipeline needs.  Real TLC
# monthly files disagree on physical types (e.g. passenger_count is INT64 in
# some months, DOUBLE in others), which breaks a naive multi-file read.  We read
# each file on its own schema and cast to these canonical types before union.
CANONICAL_COLS: list[tuple[str, str]] = [
    ("tpep_pickup_datetime", "timestamp"),
    ("tpep_dropoff_datetime", "timestamp"),
    ("passenger_count", "double"),
    ("trip_distance", "double"),
    ("RatecodeID", "double"),
    ("PULocationID", "int"),
    ("DOLocationID", "int"),
    ("payment_type", "int"),
    ("fare_amount", "double"),
    ("tip_amount", "double"),
    ("total_amount", "double"),
]


def read_raw(spark: SparkSession, files: list[str]) -> DataFrame:
    """Read every raw Parquet file into one DataFrame with a canonical schema.

    Reads each file independently (so per-file physical types never clash),
    selects + casts the needed columns to :data:`CANONICAL_COLS`, then
    ``unionByName`` — resilient to the real TLC feed's cross-month type drift.
    """
    dfs: list[DataFrame] = []
    for f in files:
        d = spark.read.parquet(f)
        d = d.select(*[F.col(c).cast(t).alias(c) for c, t in CANONICAL_COLS])
        dfs.append(d)
    out = dfs[0]
    for d in dfs[1:]:
        out = out.unionByName(d)
    return out


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean(df: DataFrame) -> tuple[DataFrame, list[tuple[str, int]]]:
    """Apply the domain-aware cleaning rules, logging rows dropped per rule.

    The single most important rule is ``payment_type == 1`` (card only): tips
    for cash trips are **not recorded** in the TLC feed (they show as 0), so
    cash rows would poison the tip label. Keeping card trips only is the key
    domain-knowledge decision in this project.

    Returns:
        (cleaned_df, log) where ``log`` is a list of (rule, rows_dropped).
    """
    log: list[tuple[str, int]] = []

    def drop_step(name: str, filtered: DataFrame, before: int) -> tuple[DataFrame, int]:
        after = filtered.count()
        dropped = before - after
        log.append((name, dropped))
        print(f"[clean] {name:<42} dropped {dropped:>12,}  (remaining {after:,})")
        return filtered, after

    n = df.count()
    print(f"[clean] starting rows: {n:,}")

    # 1. Drop nulls in required columns.
    required = [
        "tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count",
        "trip_distance", "fare_amount", "tip_amount", "payment_type",
        "PULocationID",
    ]
    df, n = drop_step("drop nulls in required cols", df.dropna(subset=required), n)

    # 2. Card payments only (cash tips are not recorded -> would poison label).
    df, n = drop_step("keep payment_type == 1 (card only)", df.filter(F.col("payment_type") == 1), n)

    # 3. Trip distance sane range.
    df, n = drop_step(
        "trip_distance in [0.1, 100]",
        df.filter((F.col("trip_distance") >= 0.1) & (F.col("trip_distance") <= 100)), n)

    # 4. Fare sane range.
    df, n = drop_step(
        "fare_amount in [2.50, 500]",
        df.filter((F.col("fare_amount") >= 2.50) & (F.col("fare_amount") <= 500)), n)

    # 5. Passenger count 1..6.
    df, n = drop_step(
        "passenger_count in [1, 6]",
        df.filter((F.col("passenger_count") >= 1) & (F.col("passenger_count") <= 6)), n)

    # 6. pickup < dropoff.
    df, n = drop_step(
        "pickup < dropoff",
        df.filter(F.col("tpep_pickup_datetime") < F.col("tpep_dropoff_datetime")), n)

    # 7. Trip duration 1..180 minutes.
    dur_expr = (
        F.col("tpep_dropoff_datetime").cast("long") - F.col("tpep_pickup_datetime").cast("long")
    ) / 60.0
    df = df.withColumn("_dur_min", dur_expr)
    df, n = drop_step(
        "trip duration in [1, 180] min",
        df.filter((F.col("_dur_min") >= 1) & (F.col("_dur_min") <= 180)), n)

    # 8. Pickup date within the expected month window.  Real TLC files contain
    #    a handful of rows with corrupt timestamps (wrong years); this keeps the
    #    daily time-series clean.  Window is derived from the configured months
    #    so it is source-agnostic (synthetic data is already in-range).
    months = sorted(config.TLC_MONTHS)
    lo = f"{months[0]}-01"
    hi_year, hi_month = map(int, months[-1].split("-"))
    hi_month += 1
    if hi_month == 13:
        hi_month, hi_year = 1, hi_year + 1
    hi = f"{hi_year:04d}-{hi_month:02d}-01"
    df, n = drop_step(
        f"pickup date in [{lo}, {hi})",
        df.filter(
            (F.col("tpep_pickup_datetime") >= F.lit(lo).cast("timestamp"))
            & (F.col("tpep_pickup_datetime") < F.lit(hi).cast("timestamp"))
        ), n)

    # 9. Exact duplicates.
    df, n = drop_step("drop exact duplicates", df.dropDuplicates(), n)

    return df, log


# ---------------------------------------------------------------------------
# Feature engineering  (DataFrame API, not raw SQL strings)
# ---------------------------------------------------------------------------
def add_features(df: DataFrame) -> DataFrame:
    """Add time, speed, price and label features using the DataFrame API."""
    df = (
        df.withColumn("trip_duration_min", F.round(F.col("_dur_min"), 2))
        .withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
        .withColumn("dow_num", F.date_format("tpep_pickup_datetime", "u").cast("int"))  # 1=Mon..7=Sun
        .withColumn("day_of_week", F.date_format("tpep_pickup_datetime", "EEEE"))
        .withColumn("month", F.date_format("tpep_pickup_datetime", "yyyy-MM"))
        .withColumn("pickup_date", F.to_date("tpep_pickup_datetime"))
    )
    df = (
        df.withColumn("is_weekend", (F.col("dow_num") >= 6).cast("int"))
        .withColumn(
            "is_rush_hour",
            (
                ((F.col("pickup_hour") >= 7) & (F.col("pickup_hour") <= 9))
                | ((F.col("pickup_hour") >= 16) & (F.col("pickup_hour") <= 19))
            ).cast("int"),
        )
        .withColumn("avg_speed_mph", F.round(F.col("trip_distance") / (F.col("trip_duration_min") / 60.0), 2))
        .withColumn("fare_per_mile", F.round(F.col("fare_amount") / F.col("trip_distance"), 2))
    )

    # Label: high tip = tip >= 20% of fare.
    df = df.withColumn("tip_pct", F.col("tip_amount") / F.col("fare_amount"))
    df = df.withColumn(
        "label", (F.col("tip_pct") >= F.lit(config.HIGH_TIP_THRESHOLD)).cast("int")
    )
    # Guard against pathological speeds from tiny durations.
    df = df.filter((F.col("avg_speed_mph") > 0) & (F.col("avg_speed_mph") <= 100))
    return df.drop("_dur_min")


def attach_zone(df: DataFrame, spark: SparkSession) -> DataFrame:
    """Broadcast-join the taxi-zone lookup to attach pickup borough + zone.

    Uses an explicit ``broadcast()`` on the tiny (~265-row) lookup so Spark ships
    it to every executor instead of shuffling the multi-million-row trips table.
    """
    zones = (
        spark.read.option("header", True).csv(str(config.ZONE_LOOKUP_CSV))
        .select(
            F.col("LocationID").cast("int").alias("PULocationID"),
            F.col("Borough").alias("pickup_borough"),
            F.col("Zone").alias("pickup_zone"),
        )
    )
    joined = df.join(broadcast(zones), on="PULocationID", how="left")
    return joined.withColumn(
        "pickup_borough", F.coalesce(F.col("pickup_borough"), F.lit("Unknown"))
    ).withColumn(
        "pickup_zone", F.coalesce(F.col("pickup_zone"), F.lit("Unknown"))
    )


# ---------------------------------------------------------------------------
# Aggregates for the dashboard
# ---------------------------------------------------------------------------
def write_aggregates(df: DataFrame) -> None:
    """Precompute small aggregate CSVs (each far below 100k rows).

    All grouping happens in Spark; only the tiny grouped results are pulled to
    pandas via ``.toPandas()`` — the full dataset is never collected.
    """
    print("[agg] computing dashboard aggregates in Spark ...")

    # by hour
    (
        df.groupBy("pickup_hour")
        .agg(
            F.count("*").alias("trips"),
            F.round(F.avg("label"), 4).alias("high_tip_rate"),
            F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
        )
        .orderBy("pickup_hour")
        .toPandas()
        .to_csv(config.AGG_HOURLY_CSV, index=False)
    )

    # by day of week (keep dow_num for ordering)
    (
        df.groupBy("day_of_week", "dow_num")
        .agg(
            F.count("*").alias("trips"),
            F.round(F.avg("label"), 4).alias("high_tip_rate"),
            F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
        )
        .orderBy("dow_num")
        .toPandas()
        .to_csv(config.AGG_DOW_CSV, index=False)
    )

    # by borough (top 15 by volume, with revenue)
    (
        df.groupBy("pickup_borough")
        .agg(
            F.count("*").alias("trips"),
            F.round(F.sum("total_amount"), 2).alias("revenue"),
            F.round(F.avg("label"), 4).alias("high_tip_rate"),
        )
        .orderBy(F.desc("trips"))
        .limit(15)
        .toPandas()
        .to_csv(config.AGG_BOROUGH_CSV, index=False)
    )

    # by zone (top 15 by volume)
    (
        df.groupBy("pickup_zone", "pickup_borough")
        .agg(
            F.count("*").alias("trips"),
            F.round(F.sum("total_amount"), 2).alias("revenue"),
            F.round(F.avg("label"), 4).alias("high_tip_rate"),
        )
        .orderBy(F.desc("trips"))
        .limit(15)
        .toPandas()
        .to_csv(config.AGG_ZONE_CSV, index=False)
    )

    # daily time series
    (
        df.groupBy("pickup_date")
        .agg(
            F.count("*").alias("trips"),
            F.round(F.avg("label"), 4).alias("high_tip_rate"),
            F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
        )
        .orderBy("pickup_date")
        .toPandas()
        .to_csv(config.AGG_DAILY_CSV, index=False)
    )

    # distance histogram (binned to integer miles, capped at 20)
    binned = df.withColumn(
        "dist_bin", F.least(F.floor("trip_distance").cast("int"), F.lit(20))
    )
    (
        binned.groupBy("dist_bin")
        .agg(F.count("*").alias("trips"), F.round(F.avg("label"), 4).alias("high_tip_rate"))
        .orderBy("dist_bin")
        .toPandas()
        .to_csv(config.AGG_DISTANCE_HIST_CSV, index=False)
    )

    # by passenger count
    (
        df.groupBy("passenger_count")
        .agg(
            F.count("*").alias("trips"),
            F.round(F.avg("label"), 4).alias("high_tip_rate"),
            F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
        )
        .orderBy("passenger_count")
        .toPandas()
        .to_csv(config.AGG_PASSENGER_CSV, index=False)
    )
    print("[agg] wrote 7 aggregate CSVs to data/processed/")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the full ETL: read -> clean -> features -> join -> label -> write."""
    parser = argparse.ArgumentParser(description="NYC Taxi PySpark ETL")
    parser.add_argument("--limit", type=int, default=0,
                        help="cap raw rows for a fast smoke test (0 = full run)")
    args = parser.parse_args()

    t0 = time.time()
    config.ensure_dirs()
    spark = build_spark()

    print("=" * 70)
    print("STAGE 1 — PYSPARK ETL")
    print("=" * 70)

    # --- read (only the .parquet trip files; the CSV zone lookup lives here too) ---
    parquet_files = [str(p) for p in sorted(config.RAW_DIR.glob("*.parquet"))]
    if not parquet_files:
        raise SystemExit(f"No parquet files found in {config.RAW_DIR}. Run 00_get_data.py first.")
    print(f"[read] reading {len(parquet_files)} parquet file(s) with canonical schema")
    raw = read_raw(spark, parquet_files)
    if args.limit and args.limit > 0:
        raw = raw.limit(args.limit)
        print(f"[read] --limit active: capped to {args.limit:,} rows")
    print("[read] raw schema:")
    raw.printSchema()
    raw_count = raw.count()
    print(f"[read] raw row count: {raw_count:,}")

    # --- clean ---
    cleaned, log = clean(raw)

    # --- features + join + label ---
    featured = add_features(cleaned)
    featured = attach_zone(featured, spark)
    featured = featured.cache()
    final_count = featured.count()

    # class balance
    balance = {r["label"]: r["cnt"] for r in
               featured.groupBy("label").agg(F.count("*").alias("cnt")).collect()}
    pos = balance.get(1, 0)
    neg = balance.get(0, 0)
    print(f"[label] class balance -> high-tip(1)={pos:,}  low-tip(0)={neg:,}  "
          f"positive rate={pos / max(final_count, 1):.3f}")

    # --- write cleaned parquet, partitioned by month ---
    if config.CLEAN_PARQUET.exists():
        shutil.rmtree(config.CLEAN_PARQUET, ignore_errors=True)
    keep_cols = [
        "tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count",
        "trip_distance", "RatecodeID", "PULocationID", "DOLocationID",
        "fare_amount", "tip_amount", "total_amount",
        "pickup_hour", "dow_num", "day_of_week", "is_weekend", "is_rush_hour",
        "trip_duration_min", "avg_speed_mph", "fare_per_mile",
        "pickup_borough", "pickup_zone", "pickup_date", "tip_pct", "label", "month",
    ]
    featured.select(*keep_cols).write.mode("overwrite").partitionBy("month").parquet(
        str(config.CLEAN_PARQUET)
    )
    print(f"[write] cleaned parquet -> {config.CLEAN_PARQUET} (partitioned by month)")

    # --- aggregates ---
    write_aggregates(featured)

    # --- summary stats ---
    stats_row = featured.select(
        F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
        F.round(F.avg("tip_pct") * 100, 2).alias("avg_tip_pct"),
        F.min("pickup_date").alias("date_min"),
        F.max("pickup_date").alias("date_max"),
    ).collect()[0]
    summary = {
        "rows_in": raw_count,
        "rows_out": final_count,
        "pct_dropped": round(100 * (raw_count - final_count) / max(raw_count, 1), 2),
        "high_tip_count": pos,
        "low_tip_count": neg,
        "high_tip_rate": round(pos / max(final_count, 1), 4),
        "avg_fare": float(stats_row["avg_fare"]),
        "avg_tip_pct": float(stats_row["avg_tip_pct"]),
        "date_min": str(stats_row["date_min"]),
        "date_max": str(stats_row["date_max"]),
        "cleaning_log": [{"rule": r, "dropped": d} for r, d in log],
    }
    with open(config.SUMMARY_STATS_PATH, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[summary] wrote {config.SUMMARY_STATS_PATH}")

    # --- before/after table ---
    dt = time.time() - t0
    print("\n" + "=" * 70)
    print("ETL SUMMARY")
    print("=" * 70)
    print(f"{'rows in':<22}{raw_count:>15,}")
    print(f"{'rows out':<22}{final_count:>15,}")
    print(f"{'% dropped':<22}{summary['pct_dropped']:>15}")
    print(f"{'high-tip positive rate':<22}{summary['high_tip_rate']:>15}")
    print(f"{'avg fare ($)':<22}{summary['avg_fare']:>15}")
    print(f"{'avg tip (%)':<22}{summary['avg_tip_pct']:>15}")
    print(f"{'date range':<22}{summary['date_min']} -> {summary['date_max']}")
    print(f"{'wall-clock (s)':<22}{dt:>15.1f}")
    print("=" * 70)

    spark.stop()


if __name__ == "__main__":
    main()
