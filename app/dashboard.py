"""
Streamlit — Dashboard tab and Model & Data tab.

Reads ONLY the small precomputed aggregate CSVs / JSON that Stage 1 and Stage 2
produced — the full multi-million-row dataset is never touched at page load.
All charts are Plotly and each carries a one-line plain-language insight.

Author: Mohamed Abualgasem (20240040270)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# One coherent colour system used across every chart.
GOLD = "#F2B701"      # NYC taxi yellow — primary series
BLUE = "#3B6FB6"      # secondary series / rates
GREEN = "#2CA02C"
RED = "#D62728"
SEQ = "YlOrRd"        # sequential scale for "colored by revenue/volume"


def _read_csv(path: Path) -> pd.DataFrame | None:
    """Read an aggregate CSV, or return None if the pipeline hasn't produced it."""
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_summary() -> dict:
    """Load summary_stats.json produced by the ETL (cached)."""
    try:
        with open(config.SUMMARY_STATS_PATH) as fh:
            return json.load(fh)
    except Exception:
        return {}


def _style(fig: go.Figure, height: int = 340) -> go.Figure:
    """Apply consistent layout styling to a Plotly figure."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
def render_dashboard() -> None:
    """Render the KPI row + six Plotly charts from precomputed aggregates."""
    st.header("📊 NYC Yellow Taxi — High-Tip Dashboard")
    st.caption(config.WATERMARK)

    summary = load_summary()
    if not summary:
        st.warning("No aggregates found yet. Run `python scripts/01_etl_spark.py` first.")
        return

    # --- KPI row ---
    k = st.columns(5)
    k[0].metric("Trips processed (raw)", f"{summary.get('rows_in', 0):,}")
    k[1].metric("Trips after cleaning", f"{summary.get('rows_out', 0):,}",
                delta=f"-{summary.get('pct_dropped', 0)}% dropped", delta_color="off")
    k[2].metric("High-tip trips", f"{summary.get('high_tip_rate', 0)*100:.1f}%")
    k[3].metric("Avg fare", f"${summary.get('avg_fare', 0):.2f}")
    k[4].metric("Avg tip", f"{summary.get('avg_tip_pct', 0):.1f}%")
    st.caption(
        f"Date range **{summary.get('date_min','?')} → {summary.get('date_max','?')}** · "
        f"label = tip ≥ 20% of fare · card trips only."
    )
    st.divider()

    # --- Row 1: hourly (dual axis) + daily line ---
    c1, c2 = st.columns(2)
    with c1:
        hourly = _read_csv(config.AGG_HOURLY_CSV)
        if hourly is not None:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_bar(x=hourly["pickup_hour"], y=hourly["trips"], name="Trips",
                        marker_color=GOLD)
            fig.add_scatter(x=hourly["pickup_hour"], y=hourly["high_tip_rate"] * 100,
                            name="High-tip %", mode="lines+markers",
                            line=dict(color=BLUE, width=3), secondary_y=True)
            fig.update_xaxes(title_text="Hour of day", dtick=2)
            fig.update_yaxes(title_text="Trips", secondary_y=False)
            fig.update_yaxes(title_text="High-tip %", secondary_y=True)
            fig.update_layout(title="Trips by hour, with high-tip rate")
            st.plotly_chart(_style(fig), use_container_width=True)
            peak = int(hourly.loc[hourly["trips"].idxmax(), "pickup_hour"])
            st.caption(f"💡 Volume peaks around **{peak}:00**; the high-tip rate (blue) "
                       f"moves independently of raw volume.")

    with c2:
        daily = _read_csv(config.AGG_DAILY_CSV)
        if daily is not None:
            daily["pickup_date"] = pd.to_datetime(daily["pickup_date"])
            fig = px.line(daily, x="pickup_date", y="trips", markers=False)
            fig.update_traces(line=dict(color=GOLD, width=2))
            fig.update_layout(title="Daily trip volume", xaxis_title="Date", yaxis_title="Trips")
            st.plotly_chart(_style(fig), use_container_width=True)
            st.caption("💡 Daily volume shows the weekly rhythm — regular weekend/weekday swings.")

    # --- Row 2: zones/boroughs + day of week ---
    c3, c4 = st.columns(2)
    with c3:
        zones = _read_csv(config.AGG_ZONE_CSV)
        if zones is not None and len(zones):
            zones = zones.sort_values("trips")
            fig = px.bar(zones, x="trips", y="pickup_zone", orientation="h",
                         color="revenue", color_continuous_scale=SEQ,
                         hover_data={"pickup_borough": True, "revenue": ":,.0f"})
            fig.update_layout(title="Top 15 pickup zones (colored by revenue)",
                              xaxis_title="Trips", yaxis_title="")
            st.plotly_chart(_style(fig, 420), use_container_width=True)
            top = zones.iloc[-1]
            st.caption(f"💡 Busiest pickup zone: **{top['pickup_zone']}** "
                       f"(${top['revenue']:,.0f} revenue).")
        else:
            boro = _read_csv(config.AGG_BOROUGH_CSV)
            if boro is not None:
                boro = boro.sort_values("trips")
                fig = px.bar(boro, x="trips", y="pickup_borough", orientation="h",
                             color="revenue", color_continuous_scale=SEQ)
                fig.update_layout(title="Pickup boroughs by volume", yaxis_title="")
                st.plotly_chart(_style(fig, 420), use_container_width=True)
                st.caption("💡 Trip volume is concentrated in the busiest boroughs.")

    with c4:
        dow = _read_csv(config.AGG_DOW_CSV)
        if dow is not None:
            fig = px.bar(dow, x="day_of_week", y=dow["high_tip_rate"] * 100,
                         color="high_tip_rate", color_continuous_scale=SEQ)
            fig.update_layout(title="High-tip rate by day of week",
                              xaxis_title="", yaxis_title="High-tip %",
                              coloraxis_showscale=False)
            st.plotly_chart(_style(fig, 420), use_container_width=True)
            best = dow.loc[dow["high_tip_rate"].idxmax(), "day_of_week"]
            st.caption(f"💡 **{best}** sees the highest share of generous tips.")

    # --- Row 3: distance histogram + passenger ---
    c5, c6 = st.columns(2)
    with c5:
        dist = _read_csv(config.AGG_DISTANCE_HIST_CSV)
        if dist is not None:
            labels = [f"{int(b)}" if b < 20 else "20+" for b in dist["dist_bin"]]
            fig = px.bar(x=labels, y=dist["trips"])
            fig.update_traces(marker_color=GOLD)
            fig.update_layout(title="Trip distance distribution (miles)",
                              xaxis_title="Distance bin (mi)", yaxis_title="Trips")
            st.plotly_chart(_style(fig), use_container_width=True)
            st.caption("💡 Most trips are short (a few miles); a long tail of long-haul airport runs.")
    with c6:
        pax = _read_csv(config.AGG_PASSENGER_CSV)
        if pax is not None:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_bar(x=pax["passenger_count"], y=pax["trips"], name="Trips", marker_color=GOLD)
            fig.add_scatter(x=pax["passenger_count"], y=pax["high_tip_rate"] * 100,
                            name="High-tip %", mode="lines+markers",
                            line=dict(color=BLUE, width=3), secondary_y=True)
            fig.update_layout(title="Trips & high-tip rate by passenger count",
                              xaxis_title="Passengers")
            fig.update_yaxes(title_text="Trips", secondary_y=False)
            fig.update_yaxes(title_text="High-tip %", secondary_y=True)
            st.plotly_chart(_style(fig), use_container_width=True)
            st.caption("💡 Solo riders dominate volume; group size nudges the tip rate slightly.")

    st.divider()
    st.caption(config.WATERMARK)


# ---------------------------------------------------------------------------
# Model & Data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    """Load models/metrics.json (cached)."""
    try:
        with open(config.METRICS_PATH) as fh:
            return json.load(fh)
    except Exception:
        return {}


def render_model_data() -> None:
    """Render the Model & Data tab: metrics, confusion matrix, importance, ETL notes."""
    st.header("🧠 Model & Data")
    st.caption(config.WATERMARK)

    metrics = load_metrics()
    if not metrics:
        st.warning("No metrics yet. Run `python scripts/02_train_mllib.py` first.")
    else:
        st.subheader(f"Chosen model: **{metrics.get('chosen_model','?')}** "
                     f"(by ROC-AUC)")
        c = st.columns(3)
        c[0].metric("Clean rows", f"{metrics.get('total_clean_rows', 0):,}")
        c[1].metric("Train rows", f"{metrics.get('train_rows', 0):,}")
        c[2].metric("Test rows", f"{metrics.get('test_rows', 0):,}")

        # metrics comparison table
        rows = []
        for name, m in metrics.get("models", {}).items():
            rows.append({
                "Model": name, "ROC-AUC": m["roc_auc"], "PR-AUC": m["pr_auc"],
                "Accuracy": m["accuracy"], "F1": m["f1"],
                "Precision": m["weighted_precision"], "Recall": m["weighted_recall"],
            })
        st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)
        st.caption("💡 Both models compared on the same 20% hold-out; the higher-AUC "
                   "model is saved and served by the Prediction tab.")

        # confusion matrix of chosen model
        cm_col, fi_col = st.columns(2)
        with cm_col:
            chosen = metrics.get("chosen_model")
            cm = metrics.get("models", {}).get(chosen, {}).get("confusion_matrix", {})
            if cm:
                z = [[cm.get("tn", 0), cm.get("fp", 0)],
                     [cm.get("fn", 0), cm.get("tp", 0)]]
                fig = px.imshow(z, text_auto=True, color_continuous_scale="Blues",
                                x=["Pred: low", "Pred: high"],
                                y=["True: low", "True: high"], aspect="auto")
                fig.update_layout(title=f"Confusion matrix — {chosen}", height=340,
                                  coloraxis_showscale=False, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, use_container_width=True)
        with fi_col:
            fi = _read_csv(config.FEATURE_IMPORTANCE_PATH)
            if fi is not None and len(fi):
                fi = fi.head(12).sort_values("importance")
                fig = px.bar(fi, x="importance", y="feature", orientation="h")
                fig.update_traces(marker_color=BLUE)
                fig.update_layout(title="GBT feature importance (top 12)", height=340,
                                  yaxis_title="", margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("🧹 ETL cleaning rules (PySpark)")
    st.markdown(
        """
The raw data is cleaned with domain-aware rules — **each rule logs the number of
rows it drops**:

| Rule | Why |
|---|---|
| `payment_type == 1` (card only) | **Cash tips are not recorded** (show as 0) — cash rows would poison the tip label. This is the single most important domain decision. |
| `trip_distance ∈ [0.1, 100]` mi | remove GPS glitches / impossible trips |
| `fare_amount ∈ [2.50, 500]` | remove negative refunds & absurd fares |
| `passenger_count ∈ [1, 6]` | remove 0 / sensor-error counts |
| `duration ∈ [1, 180]` min | remove instant or day-long records |
| `pickup < dropoff` | remove reversed timestamps |
| drop nulls / exact duplicates | data hygiene |

**Engineered features:** `pickup_hour`, `day_of_week`, `is_weekend`, `is_rush_hour`,
`trip_duration_min`, `avg_speed_mph`, `fare_per_mile`, `month`, plus a
**broadcast join** to the taxi-zone lookup for `pickup_borough` / `pickup_zone`.

**Label:** `tip_pct = tip_amount / fare_amount`, `label = 1 if tip_pct ≥ 0.20 else 0`.
        """
    )
    st.caption(config.WATERMARK)
