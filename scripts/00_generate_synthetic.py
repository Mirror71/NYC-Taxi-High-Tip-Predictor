"""
Stage 0 (fallback) — synthetic NYC Yellow-Taxi generator.

Produces ``SYNTHETIC_ROWS`` (8,000,000) rows with the *identical* schema to the
official NYC TLC Yellow-Taxi Parquet files, so the rest of the pipeline is
completely source-agnostic — the ETL cannot tell whether it is reading real or
synthetic data.

Realism baked in (this is what makes the ML task non-trivial):
    * rush-hour pickup peaks (07-09, 16-19) and a weekend late-night shift,
    * trip distance ~ lognormal, fare strongly correlated with distance+time,
    * tip percentage that genuinely depends on hour, distance and passenger
      count (plus noise) so a classifier can learn real signal,
    * cash trips (payment_type == 2) record a **zero** tip, exactly like the
      real feed — this is why the ETL keeps card trips only,
    * a few percent of deliberately invalid rows (bad distance/fare/passenger
      counts, pickup >= dropoff, nulls) so the cleaning stage visibly drops rows.

Written as several flat Parquet part-files under ``data/raw/`` (a simple form
of partitioning) using pandas + pyarrow — no Spark needed for generation.

Author: Mohamed Abualgasem (20240040270)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Make the repo-root importable so ``config`` resolves no matter the cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

RNG = np.random.default_rng(42)
CHUNK_ROWS = 1_000_000  # generate/write in 1M-row chunks to bound memory

# Hourly pickup weights (0-23): pronounced morning + evening rush peaks.
HOUR_WEIGHTS = np.array(
    [
        1.2, 0.8, 0.5, 0.4, 0.4, 0.6, 1.3, 2.6, 3.0, 2.4, 2.0, 2.1,  # 00-11
        2.3, 2.2, 2.1, 2.4, 3.1, 3.4, 3.0, 2.6, 2.3, 2.1, 1.9, 1.6,  # 12-23
    ]
)
HOUR_WEIGHTS = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()

# A curated set of recognisable NYC zones so the dashboard's "top zones" chart
# shows real names; the remaining LocationIDs get generic names.
KNOWN_ZONES = [
    (132, "Queens", "JFK Airport"),
    (138, "Queens", "LaGuardia Airport"),
    (161, "Manhattan", "Midtown Center"),
    (162, "Manhattan", "Midtown East"),
    (163, "Manhattan", "Midtown North"),
    (230, "Manhattan", "Times Sq/Theatre District"),
    (142, "Manhattan", "Lincoln Square East"),
    (237, "Manhattan", "Upper East Side South"),
    (236, "Manhattan", "Upper East Side North"),
    (170, "Manhattan", "Murray Hill"),
    (48, "Manhattan", "Clinton East"),
    (79, "Manhattan", "East Village"),
    (186, "Manhattan", "Penn Station/Madison Sq West"),
    (234, "Manhattan", "Union Sq"),
    (100, "Manhattan", "Garment District"),
    (68, "Manhattan", "East Chelsea"),
    (90, "Manhattan", "Flatiron"),
    (249, "Manhattan", "West Village"),
    (7, "Queens", "Astoria"),
    (255, "Brooklyn", "Williamsburg (North Side)"),
    (33, "Brooklyn", "Brooklyn Heights"),
    (61, "Brooklyn", "Crown Heights North"),
    (82, "Queens", "Elmhurst"),
    (37, "Brooklyn", "Bushwick South"),
    (145, "Queens", "Long Island City/Hunters Point"),
]


def build_zone_lookup() -> pd.DataFrame:
    """Build a taxi-zone lookup table (LocationID -> Borough, Zone).

    Uses the curated real zones above and fills the rest of the 1..263 range
    with borough assignments in roughly realistic proportions.

    Returns:
        DataFrame with columns ``LocationID, Borough, Zone, service_zone``.
    """
    known_ids = {z[0] for z in KNOWN_ZONES}
    rows: list[dict] = []
    for loc, boro, zone in KNOWN_ZONES:
        rows.append(
            dict(LocationID=loc, Borough=boro, Zone=zone, service_zone="Yellow Zone")
        )

    boroughs = ["Manhattan", "Queens", "Brooklyn", "Bronx", "Staten Island", "EWR"]
    boro_p = [0.34, 0.24, 0.22, 0.14, 0.05, 0.01]
    for loc in range(1, 264):
        if loc in known_ids:
            continue
        boro = RNG.choice(boroughs, p=boro_p)
        rows.append(
            dict(
                LocationID=loc,
                Borough=str(boro),
                Zone=f"{boro} Zone {loc:03d}",
                service_zone="Boro Zone",
            )
        )
    df = pd.DataFrame(rows).sort_values("LocationID").reset_index(drop=True)
    return df


def _weighted_location_ids(n: int, zone_df: pd.DataFrame) -> np.ndarray:
    """Sample ``n`` pickup/dropoff LocationIDs biased toward busy zones."""
    ids = zone_df["LocationID"].to_numpy()
    # Give the curated (busy) zones a much higher pickup weight.
    known_ids = {z[0] for z in KNOWN_ZONES}
    w = np.array([6.0 if i in known_ids else 1.0 for i in ids])
    w = w / w.sum()
    return RNG.choice(ids, size=n, p=w)


def generate_chunk(n: int, month_start: pd.Timestamp, zone_df: pd.DataFrame) -> pd.DataFrame:
    """Generate one chunk of ``n`` synthetic trips within a given month.

    Args:
        n: number of rows to generate.
        month_start: first day of the month the trips fall in.
        zone_df: the zone-lookup table for sampling LocationIDs.

    Returns:
        DataFrame with the full TLC Yellow-Taxi column set.
    """
    days_in_month = ((month_start + pd.offsets.MonthEnd(1)).day)

    # --- pickup timestamps: random day + weighted hour + random minute/sec ---
    day = RNG.integers(1, days_in_month + 1, size=n)
    hour = RNG.choice(24, size=n, p=HOUR_WEIGHTS)
    minute = RNG.integers(0, 60, size=n)
    second = RNG.integers(0, 60, size=n)
    pickup = (
        pd.to_datetime(
            {
                "year": month_start.year,
                "month": month_start.month,
                "day": day,
                "hour": hour,
                "minute": minute,
                "second": second,
            }
        )
    )
    dow = pickup.dt.dayofweek.to_numpy()  # 0=Mon
    is_weekend = (dow >= 5).astype(int)

    # --- trip distance (lognormal) ---
    distance = RNG.lognormal(mean=0.75, sigma=0.7, size=n).round(2)

    # --- speed depends on hour (slower at rush hour) -> duration ---
    rush = ((hour >= 7) & (hour <= 9)) | ((hour >= 16) & (hour <= 19))
    base_speed = np.where(rush, 9.0, 15.0) + RNG.normal(0, 3.0, size=n)
    base_speed = np.clip(base_speed, 3.0, 45.0)
    duration_min = (distance / base_speed) * 60.0 + RNG.normal(2.0, 1.5, size=n)
    duration_min = np.clip(duration_min, 0.5, 240.0)
    dropoff = pickup + pd.to_timedelta(duration_min, unit="m")

    # --- fare correlated with distance + time ---
    fare = 3.0 + 2.8 * distance + 0.35 * duration_min + RNG.normal(0, 2.0, size=n)
    fare = np.clip(fare, 2.5, 500.0).round(2)

    # --- passengers ---
    passenger = RNG.choice(
        [1, 2, 3, 4, 5, 6], size=n, p=[0.70, 0.15, 0.06, 0.03, 0.03, 0.03]
    )

    # --- payment type (1=card majority, 2=cash) ---
    payment = RNG.choice([1, 2, 3, 4], size=n, p=[0.68, 0.28, 0.02, 0.02])

    # --- tip PERCENTAGE with genuine dependence on hour/dist/passengers ---
    tip_pct = RNG.normal(0.185, 0.055, size=n)
    tip_pct += np.where(rush, -0.020, 0.0)              # rush hour -> lower tips
    tip_pct += np.where((hour >= 22) | (hour <= 4), 0.030, 0.0)  # late night higher
    tip_pct += np.clip(distance, 0, 20) * 0.0015        # longer trip -> slightly more
    tip_pct += (passenger - 1) * -0.006                 # bigger group -> slightly less
    tip_pct += is_weekend * 0.010
    tip_pct = np.clip(tip_pct, 0.0, 0.55)
    # Cash & other non-card payments record ZERO tip in the real feed.
    tip_amount = np.where(payment == 1, tip_pct * fare, 0.0).round(2)

    # --- other monetary / categorical columns ---
    ratecode = RNG.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=n, p=[0.92, 0.04, 0.01, 0.01, 0.02])
    extra = RNG.choice([0.0, 0.5, 1.0, 2.5], size=n, p=[0.55, 0.25, 0.15, 0.05])
    mta_tax = np.full(n, 0.5)
    improvement = np.full(n, 1.0)
    congestion = np.where(RNG.random(n) < 0.85, 2.5, 0.0)
    tolls = np.where(RNG.random(n) < 0.06, RNG.uniform(2, 12, size=n).round(2), 0.0)
    airport = np.where(np.isin(ratecode, [2.0, 3.0]), 1.75, 0.0)
    total = (fare + extra + mta_tax + tip_amount + tolls + improvement + congestion + airport).round(2)

    pu = _weighted_location_ids(n, zone_df)
    do = _weighted_location_ids(n, zone_df)
    vendor = RNG.choice([1, 2], size=n, p=[0.45, 0.55])
    store_fwd = RNG.choice(["N", "Y"], size=n, p=[0.985, 0.015])

    df = pd.DataFrame(
        {
            "VendorID": vendor.astype("int64"),
            "tpep_pickup_datetime": pickup,
            "tpep_dropoff_datetime": dropoff,
            "passenger_count": passenger.astype("float64"),
            "trip_distance": distance.astype("float64"),
            "RatecodeID": ratecode.astype("float64"),
            "store_and_fwd_flag": store_fwd,
            "PULocationID": pu.astype("int64"),
            "DOLocationID": do.astype("int64"),
            "payment_type": payment.astype("int64"),
            "fare_amount": fare.astype("float64"),
            "extra": extra.astype("float64"),
            "mta_tax": mta_tax.astype("float64"),
            "tip_amount": tip_amount.astype("float64"),
            "tolls_amount": tolls.astype("float64"),
            "improvement_surcharge": improvement.astype("float64"),
            "total_amount": total.astype("float64"),
            "congestion_surcharge": congestion.astype("float64"),
            "airport_fee": airport.astype("float64"),
        }
    )

    df = _inject_dirty_rows(df)
    return df


def _inject_dirty_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Corrupt ~4% of rows so the cleaning stage has real work to do."""
    n = len(df)
    idx = RNG.permutation(n)
    # bad distance (0 or huge)
    bad_dist = idx[: int(n * 0.010)]
    df.loc[bad_dist, "trip_distance"] = RNG.choice([0.0, 150.0], size=len(bad_dist))
    # bad fare
    bad_fare = idx[int(n * 0.010): int(n * 0.018)]
    df.loc[bad_fare, "fare_amount"] = RNG.choice([0.0, 800.0], size=len(bad_fare))
    # bad passenger count
    bad_pax = idx[int(n * 0.018): int(n * 0.026)]
    df.loc[bad_pax, "passenger_count"] = RNG.choice([0.0, 9.0], size=len(bad_pax))
    # pickup >= dropoff  (negative duration)
    bad_time = idx[int(n * 0.026): int(n * 0.032)]
    df.loc[bad_time, "tpep_dropoff_datetime"] = df.loc[bad_time, "tpep_pickup_datetime"]
    # null passenger_count
    bad_null = idx[int(n * 0.032): int(n * 0.040)]
    df.loc[bad_null, "passenger_count"] = np.nan
    return df


def main() -> None:
    """Generate the full synthetic dataset and the zone lookup CSV."""
    t0 = time.time()
    config.ensure_dirs()
    print(f"[synthetic] target rows = {config.SYNTHETIC_ROWS:,}")

    zone_df = build_zone_lookup()
    zone_df.to_csv(config.ZONE_LOOKUP_CSV, index=False)
    print(f"[synthetic] wrote zone lookup: {config.ZONE_LOOKUP_CSV} ({len(zone_df)} zones)")

    months = [pd.Timestamp(f"{m}-01") for m in config.TLC_MONTHS]
    total = config.SYNTHETIC_ROWS
    rows_per_month = total // len(months)

    part = 0
    written = 0
    for month_start in months:
        remaining = rows_per_month
        while remaining > 0:
            n = min(CHUNK_ROWS, remaining)
            df = generate_chunk(n, month_start, zone_df)
            out = config.RAW_DIR / f"synthetic_{month_start.strftime('%Y-%m')}_part{part:02d}.parquet"
            df.to_parquet(out, index=False, engine="pyarrow")
            written += len(df)
            part += 1
            remaining -= n
            print(f"[synthetic] wrote {out.name}  rows={len(df):,}  cumulative={written:,}")

    dt = time.time() - t0
    print(f"[synthetic] DONE: {written:,} rows across {part} files in {dt:.1f}s")


if __name__ == "__main__":
    main()
