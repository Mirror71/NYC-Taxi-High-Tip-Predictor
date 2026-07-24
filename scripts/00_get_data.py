"""
Stage 0 — data acquisition (time-boxed).

Strategy, in order:
    1. Try to download 3 monthly NYC TLC Yellow-Taxi Parquet files (~3M rows
       each) plus the small ``taxi_zone_lookup.csv`` into ``data/raw/``.
    2. If the download fails twice, stop retrying immediately and fall back to
       ``00_generate_synthetic.py`` which produces 8,000,000 rows with the
       identical schema.

Either path leaves ``data/raw/`` with the same schema, so every downstream
stage is source-agnostic.  The chosen path is logged clearly.

Also verifies a usable Java runtime is present (Spark 3.5 needs Java 8/11/17)
and prints a clear message if not.

Author: Mohamed Abualgasem (20240040270)
"""
from __future__ import annotations

import runpy
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

DOWNLOAD_TIMEOUT = 60          # seconds per file
MAX_TOTAL_FAILURES = 2         # give up after this many failed attempts


def check_java() -> None:
    """Detect a Spark-compatible Java runtime and print a clear status line.

    Does not abort the run — the ETL applies the same detection — but surfaces a
    loud warning early if no suitable Java is found.
    """
    java_home = config.detect_java_home()
    if java_home:
        print(f"[java] Using JAVA_HOME = {java_home}")
        try:
            out = subprocess.run(
                [str(Path(java_home) / "bin" / "java"), "-version"],
                capture_output=True, text=True, timeout=20,
            )
            # java -version prints to stderr
            print("[java] " + (out.stderr or out.stdout).splitlines()[0])
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[java] WARNING could not run java -version: {exc}")
    else:
        print(
            "[java] WARNING: no Java 8/11/17 found. PySpark 3.5 REQUIRES Java "
            "(8/11/17). Install Temurin 17 (https://adoptium.net) or the app "
            "will fall back to the scikit-learn model only."
        )


def _download_one(url: str, dest: Path) -> bool:
    """Download a single URL to ``dest``; return True on success.

    Uses ``requests`` with a streamed download and a per-file timeout so a dead
    connection cannot blow the 10-minute acquisition budget.
    """
    try:
        import requests  # local import so a missing dep degrades gracefully

        print(f"[download] GET {url}")
        with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            written = 0
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
                    written += len(chunk)
            tmp.replace(dest)
        print(f"[download] OK  {dest.name}  ({written / 1e6:.1f} MB)")
        return True
    except Exception as exc:
        print(f"[download] FAIL {url}  -> {exc}")
        return False


def try_download() -> bool:
    """Attempt the full TLC download; return True only if all files arrive.

    Aborts the moment total failures reach ``MAX_TOTAL_FAILURES`` so we do not
    keep hammering a blocked network.
    """
    config.ensure_dirs()
    failures = 0

    # Zone lookup first (tiny) — a good connectivity probe.
    if not _download_one(config.ZONE_LOOKUP_URL, config.ZONE_LOOKUP_CSV):
        failures += 1
        if failures >= MAX_TOTAL_FAILURES:
            return False

    for month in config.TLC_MONTHS:
        url = f"{config.TLC_BASE_URL}/yellow_tripdata_{month}.parquet"
        dest = config.RAW_DIR / f"yellow_tripdata_{month}.parquet"
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"[download] cached {dest.name}, skipping")
            continue
        if not _download_one(url, dest):
            failures += 1
            if failures >= MAX_TOTAL_FAILURES:
                print(f"[download] reached {failures} failures — giving up on download")
                return False

    # Success requires the lookup + at least one parquet file.
    parquet_ok = any(config.RAW_DIR.glob("yellow_tripdata_*.parquet"))
    return config.ZONE_LOOKUP_CSV.exists() and parquet_ok


def run_synthetic() -> None:
    """Invoke the synthetic generator as the fallback data source."""
    print("[data] FALLBACK -> generating synthetic dataset (8,000,000 rows)")
    gen = Path(__file__).resolve().parent / "00_generate_synthetic.py"
    runpy.run_path(str(gen), run_name="__main__")


def main() -> None:
    """Run the time-boxed acquisition and report which path was taken."""
    t0 = time.time()
    print("=" * 70)
    print("STAGE 0 — DATA ACQUISITION")
    print("=" * 70)
    check_java()

    ok = False
    try:
        ok = try_download()
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[download] unexpected error: {exc}")
        ok = False

    if ok:
        print("[data] PATH TAKEN: real NYC TLC download")
    else:
        run_synthetic()
        print("[data] PATH TAKEN: synthetic fallback")

    # Report what landed in data/raw/.
    files = sorted(config.RAW_DIR.glob("*.parquet"))
    total_mb = sum(f.stat().st_size for f in files) / 1e6
    print(f"[data] raw parquet files: {len(files)}  total {total_mb:.1f} MB")
    print(f"[data] zone lookup present: {config.ZONE_LOOKUP_CSV.exists()}")
    print(f"[data] acquisition wall-clock: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
