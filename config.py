"""
Central configuration for the Remedial Big Data project.

Everything the pipeline needs — the mandatory watermark, all filesystem paths
(resolved relative to the repo root so nothing is hard-coded to one machine),
Spark tuning knobs, and a Java auto-detection helper — lives here so the ETL,
training, and Streamlit layers all agree on a single source of truth.

Author: Mohamed Abualgasem (20240040270)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# WATERMARK  (graded requirement — must appear in the Streamlit sidebar AND on
# the body of every page).  Defined exactly once, imported everywhere.
# ---------------------------------------------------------------------------
WATERMARK: str = "Remedial Big Data - Mohamed Abualgasem - 20240040270"

# ---------------------------------------------------------------------------
# Paths — all derived from the repo root (the folder containing this file).
# No absolute paths anywhere in the codebase; everything hangs off REPO_ROOT.
# ---------------------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parent

# Bundled Hadoop winutils for Windows (see apply_hadoop_home). Gitignored.
HADOOP_DIR: Path = REPO_ROOT / ".hadoop"

DATA_DIR: Path = REPO_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

MODELS_DIR: Path = REPO_ROOT / "models"
SPARK_MODEL_DIR: Path = MODELS_DIR / "spark_pipeline_model"
SKLEARN_MODEL_PATH: Path = MODELS_DIR / "sklearn_fallback.joblib"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"
FEATURE_IMPORTANCE_PATH: Path = MODELS_DIR / "feature_importance.csv"

REPORTS_DIR: Path = REPO_ROOT / "reports"
RUN_LOG_PATH: Path = REPORTS_DIR / "run_log.md"

# Cleaned dataset + precomputed dashboard artifacts (small, committed to git).
CLEAN_PARQUET: Path = PROCESSED_DIR / "trips_clean.parquet"
ZONE_LOOKUP_CSV: Path = RAW_DIR / "taxi_zone_lookup.csv"
SUMMARY_STATS_PATH: Path = PROCESSED_DIR / "summary_stats.json"

# Aggregate CSVs consumed by the dashboard (never scan the full dataset live).
AGG_HOURLY_CSV: Path = PROCESSED_DIR / "agg_hourly.csv"
AGG_DOW_CSV: Path = PROCESSED_DIR / "agg_dow.csv"
AGG_BOROUGH_CSV: Path = PROCESSED_DIR / "agg_borough.csv"
AGG_DAILY_CSV: Path = PROCESSED_DIR / "agg_daily.csv"
AGG_DISTANCE_HIST_CSV: Path = PROCESSED_DIR / "agg_distance_hist.csv"
AGG_PASSENGER_CSV: Path = PROCESSED_DIR / "agg_passenger.csv"
AGG_ZONE_CSV: Path = PROCESSED_DIR / "agg_zone.csv"

# ---------------------------------------------------------------------------
# Spark configuration.  The two settings that matter most on a laptop:
#   * spark.sql.shuffle.partitions = 32  (the 200 default is pathologically
#     slow for a few-GB dataset on a single machine)
#   * driver memory 4g so the full ~8-10M-row run does not OOM.
# ---------------------------------------------------------------------------
SPARK_MASTER: str = "local[*]"
SPARK_APP_NAME: str = "NYC-Taxi-HighTip"
SPARK_DRIVER_MEMORY: str = "4g"
SPARK_SHUFFLE_PARTITIONS: int = 32

# Row threshold above which Stage 2 down-samples before training.
TRAIN_SAMPLE_THRESHOLD: int = 3_000_000
TRAIN_SAMPLE_TARGET: int = 2_000_000
SKLEARN_SAMPLE_ROWS: int = 200_000

# Data acquisition — 3 monthly NYC TLC Yellow Taxi files.
TLC_MONTHS: list[str] = ["2023-01", "2023-02", "2023-03"]
TLC_BASE_URL: str = "https://d37ci6vzurychx.cloudfront.net/trip-data"
ZONE_LOOKUP_URL: str = (
    "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
)
SYNTHETIC_ROWS: int = 8_000_000

# High-tip label threshold: tip >= 20% of the fare.
HIGH_TIP_THRESHOLD: float = 0.20


def detect_java_home() -> str | None:
    """Return the best available ``JAVA_HOME`` for Spark 3.5, or ``None``.

    Spark 3.5 supports Java 8/11/17.  Java 21+ (e.g. the Java 24 that ships as
    the default here) throws ``InaccessibleObjectException`` at Spark startup
    unless a long list of ``--add-opens`` flags is supplied, so we prefer an
    older JDK/JRE when one is present.  Preference order: 17, 11, 8, then the
    current ``JAVA_HOME`` as a last resort.

    Returns:
        The chosen ``JAVA_HOME`` path as a string, or ``None`` if nothing
        suitable was found (Spark will then use whatever ``java`` is on PATH).
    """
    candidates: list[str] = []
    java_root = Path(r"C:\Program Files\Java")
    adoptium = Path(r"C:\Program Files\Eclipse Adoptium")

    def _scan(root: Path) -> None:
        if root.exists():
            for child in root.iterdir():
                if child.is_dir() and (child / "bin" / "java.exe").exists():
                    candidates.append(str(child))

    _scan(java_root)
    _scan(adoptium)

    # Rank by preferred major version embedded in the folder name.
    def _rank(path: str) -> int:
        low = path.lower()
        if "17" in low:
            return 0
        if "11" in low:
            return 1
        if "1.8" in low or "jre8" in low or "jdk8" in low:
            return 2
        return 5

    if candidates:
        candidates.sort(key=_rank)
        return candidates[0]

    return os.environ.get("JAVA_HOME")


def apply_hadoop_home() -> str | None:
    """Point ``HADOOP_HOME`` at the bundled ``winutils.exe`` (Windows only).

    Spark's Parquet writer and ML-model saver call ``winutils.exe`` for
    filesystem permission ops on Windows.  Without it (or with a stale/broken
    ``HADOOP_HOME``, as this machine had) every ``df.write.parquet`` and
    ``model.save`` throws ``FileNotFoundException``.  We ship a matching
    ``winutils.exe`` + ``hadoop.dll`` under ``.hadoop/bin`` and force
    ``HADOOP_HOME`` to it, overriding any pre-existing value.

    Returns the applied ``HADOOP_HOME`` path, or ``None`` if winutils is absent.
    """
    winutils = HADOOP_DIR / "bin" / "winutils.exe"
    if winutils.exists():
        os.environ["HADOOP_HOME"] = str(HADOOP_DIR)
        bin_dir = str(HADOOP_DIR / "bin")
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        return str(HADOOP_DIR)
    return None


def apply_java_home() -> str | None:
    """Set ``os.environ['JAVA_HOME']`` (and PATH) to the detected JDK/JRE.

    Also applies :func:`apply_hadoop_home` so a single call fully prepares the
    environment for a :class:`SparkSession`.  Must be called *before* any
    session is created.  Returns the Java path that was applied.
    """
    java_home = detect_java_home()
    if java_home:
        os.environ["JAVA_HOME"] = java_home
        bin_dir = str(Path(java_home) / "bin")
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    # Pin the Python that Spark uses for its workers to THIS interpreter (the
    # venv). Otherwise Spark launches "python" from PATH — here that resolves to
    # a different system Python without PySpark, so any operation that spawns a
    # Python worker (e.g. PipelineModel.load) fails with
    # "Python worker failed to connect back". JVM-only ops (ETL, model.fit) are
    # unaffected, which is why this only bites on model load / RDD ops.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    apply_hadoop_home()
    return java_home


def ensure_dirs() -> None:
    """Create every directory the pipeline writes to (idempotent)."""
    for d in (
        RAW_DIR,
        PROCESSED_DIR,
        MODELS_DIR,
        REPORTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
