"""
Streamlit — Prediction tab.

A real prediction form: the user describes a trip that is *about to happen*
(every input is knowable before the tip is decided), we derive the same
engineered features the model trained on, run the saved Spark PipelineModel
(``model.transform`` on a one-row DataFrame), and show the predicted class, a
Plotly probability gauge, and a plain-language interpretation.

Spark is loaded lazily and cached; if the JVM cannot start on the demo machine
we transparently fall back to the scikit-learn model saved in Stage 2.

Author: Mohamed Abualgasem (20240040270)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from app import theme  # noqa: E402

BOROUGHS = ["Manhattan", "Queens", "Brooklyn", "Bronx", "Staten Island", "EWR"]
DOW = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
RATECODES = {
    "1 — Standard rate": "1",
    "2 — JFK": "2",
    "3 — Newark": "3",
    "4 — Nassau/Westchester": "4",
    "5 — Negotiated fare": "5",
}

# Preset example trips for a fast, fumble-proof video demo.
PRESETS = {
    "Late-night Manhattan short hop": dict(
        hour=23, dow="Saturday", pax=1, dist=1.6, dur=9, boro="Manhattan", rate="1 — Standard rate"),
    "Morning rush JFK airport run": dict(
        hour=8, dow="Tuesday", pax=2, dist=17.0, dur=48, boro="Queens", rate="2 — JFK"),
    "Weekday midday Brooklyn trip": dict(
        hour=13, dow="Wednesday", pax=3, dist=4.2, dur=18, boro="Brooklyn", rate="1 — Standard rate"),
}


def _estimate_fare(distance: float, duration_min: float) -> float:
    """Estimate the metered fare from distance + time (known before tipping).

    Mirrors the fare structure used across the dataset so the derived
    ``fare_amount`` / ``fare_per_mile`` features are consistent with training.
    """
    fare = 3.0 + 2.8 * distance + 0.35 * duration_min
    return float(min(max(fare, 2.5), 500.0))


def _derive_features(inp: dict) -> dict:
    """Turn raw form inputs into the exact feature dict the models expect."""
    dur = max(inp["dur"], 1.0)
    dist = max(inp["dist"], 0.1)
    fare = _estimate_fare(dist, dur)
    dow_num = DOW.index(inp["dow"]) + 1  # 1=Mon..7=Sun
    return {
        "pickup_hour": int(inp["hour"]),
        "passenger_count": float(inp["pax"]),
        "trip_distance": float(dist),
        "trip_duration_min": float(dur),
        "avg_speed_mph": round(dist / (dur / 60.0), 2),
        "fare_amount": round(fare, 2),
        "fare_per_mile": round(fare / dist, 2),
        "is_weekend": int(dow_num >= 6),
        "is_rush_hour": int((7 <= inp["hour"] <= 9) or (16 <= inp["hour"] <= 19)),
        "day_of_week": inp["dow"],
        "pickup_borough": inp["boro"],
        "RatecodeID": RATECODES[inp["rate"]],
        "_est_fare": round(fare, 2),
    }


# ---------------------------------------------------------------------------
# Model loading (cached).  Spark first, scikit-learn fallback.
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_backend() -> dict:
    """Load the prediction backend once, cached across reruns.

    Tries Spark (PipelineModel); on any failure falls back to the saved
    scikit-learn model.  Returns a dict describing which backend is active.
    """
    # --- try Spark ---
    try:
        config.apply_java_home()
        from pyspark.ml import PipelineModel
        from pyspark.sql import SparkSession

        spark = (
            SparkSession.builder.appName("taxi-predict")
            .master("local[2]")
            .config("spark.driver.memory", "2g")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
        model = PipelineModel.load(str(config.SPARK_MODEL_DIR))
        return {"backend": "spark", "spark": spark, "model": model}
    except Exception as exc:  # Spark failed -> sklearn insurance policy
        try:
            import joblib
            bundle = joblib.load(config.SKLEARN_MODEL_PATH)
            return {"backend": "sklearn", "bundle": bundle, "error": str(exc)}
        except Exception as exc2:
            return {"backend": "none", "error": f"{exc} | {exc2}"}


def _predict_spark(backend: dict, feats: dict) -> tuple[int, float]:
    """Run the Spark PipelineModel on a single-row DataFrame."""
    from pyspark.sql.types import (
        DoubleType, IntegerType, StringType, StructField, StructType,
    )

    schema = StructType([
        StructField("pickup_hour", IntegerType()),
        StructField("passenger_count", DoubleType()),
        StructField("trip_distance", DoubleType()),
        StructField("trip_duration_min", DoubleType()),
        StructField("avg_speed_mph", DoubleType()),
        StructField("fare_amount", DoubleType()),
        StructField("fare_per_mile", DoubleType()),
        StructField("is_weekend", IntegerType()),
        StructField("is_rush_hour", IntegerType()),
        StructField("day_of_week", StringType()),
        StructField("pickup_borough", StringType()),
        StructField("RatecodeID", StringType()),
    ])
    row = tuple(feats[k] for k in schema.names)  # explicit schema-order tuple
    sdf = backend["spark"].createDataFrame([row], schema=schema)
    out = backend["model"].transform(sdf).select("prediction", "probability").collect()[0]
    prob = float(out["probability"][1])
    return int(out["prediction"]), prob


def _predict_sklearn(backend: dict, feats: dict) -> tuple[int, float]:
    """Run the scikit-learn fallback on a single feature vector."""
    bundle = backend["bundle"]
    order = bundle["feature_order"]
    vec = {name: 0.0 for name in order}
    for col in bundle["numeric"]:
        if col in vec:
            vec[col] = float(feats[col])
    for col in bundle["categorical"]:
        key = f"{col}_{feats[col]}"
        if key in vec:
            vec[key] = 1.0
    X = np.array([[vec[name] for name in order]], dtype="float32")
    prob = float(bundle["model"].predict_proba(X)[0, 1])
    return int(prob >= 0.5), prob


def _gauge(prob: float) -> go.Figure:
    """Build a Plotly gauge showing the high-tip probability (%)."""
    pct = prob * 100
    color = theme.GREEN if prob >= 0.5 else theme.SLATE
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix": " %", "font": {"size": 40, "color": theme.NAVY}},
        title={"text": "Probability of a high tip", "font": {"size": 14, "color": theme.MUTED}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": theme.MUTED},
            "bar": {"color": color},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 50], "color": "#F1F3F6"},
                {"range": [50, 100], "color": theme.AMBER_SOFT},
            ],
            "threshold": {"line": {"color": theme.NAVY, "width": 3}, "value": 50},
        },
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def render() -> None:
    """Render the Prediction tab."""
    theme.section("Predict a Trip's Tip",
                  "Will this trip receive a high tip (≥ 20% of the fare)?")
    st.caption(config.WATERMARK)
    st.markdown(
        "Every input below is known *before* the passenger decides the tip, so "
        "this prediction is realistic, not leaky."
    )

    backend = load_backend()
    if backend["backend"] == "spark":
        st.success("Model backend: Spark MLlib PipelineModel", icon=None)
    elif backend["backend"] == "sklearn":
        st.info("Spark unavailable — using the scikit-learn fallback model.", icon=None)
    else:
        st.error(f"No model available. Run Stage 2 first. ({backend.get('error','')})")
        return

    # Preset buttons (populate the form via session_state).
    st.markdown("**Load an example trip**")
    cols = st.columns(len(PRESETS))
    for col, (name, preset) in zip(cols, PRESETS.items()):
        if col.button(name, use_container_width=True):
            st.session_state.update({f"pf_{k}": v for k, v in preset.items()})

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            hour = st.slider("Pickup hour", 0, 23, st.session_state.get("pf_hour", 18))
            dow = st.selectbox("Day of week", DOW, index=DOW.index(st.session_state.get("pf_dow", "Friday")))
        with c2:
            pax = st.slider("Passengers", 1, 6, st.session_state.get("pf_pax", 1))
            dist = st.number_input("Trip distance (mi)", 0.1, 100.0,
                                   float(st.session_state.get("pf_dist", 2.5)), step=0.1)
        with c3:
            dur = st.number_input("Est. duration (min)", 1.0, 180.0,
                                  float(st.session_state.get("pf_dur", 12.0)), step=1.0)
            boro = st.selectbox("Pickup borough", BOROUGHS,
                                index=BOROUGHS.index(st.session_state.get("pf_boro", "Manhattan")))
        rate = st.selectbox("Rate code", list(RATECODES.keys()),
                            index=list(RATECODES.keys()).index(
                                st.session_state.get("pf_rate", "1 — Standard rate")))
        submitted = st.form_submit_button("Predict tip", use_container_width=True, type="primary")

    if submitted:
        feats = _derive_features(dict(hour=hour, dow=dow, pax=pax, dist=dist,
                                      dur=dur, boro=boro, rate=rate))
        with st.spinner("Scoring trip ..."):
            if backend["backend"] == "spark":
                pred, prob = _predict_spark(backend, feats)
            else:
                pred, prob = _predict_sklearn(backend, feats)

        left, right = st.columns([1, 1])
        with left:
            st.plotly_chart(_gauge(prob), use_container_width=True)
        with right:
            if pred == 1:
                st.markdown(
                    f"<div class='result hi'><div class='big'>High tip likely</div>"
                    f"Model confidence: {prob*100:.1f}%</div>", unsafe_allow_html=True)
            else:
                st.markdown(
                    f"<div class='result lo'><div class='big'>Standard / low tip likely</div>"
                    f"P(high tip): {prob*100:.1f}%</div>", unsafe_allow_html=True)
            st.write("")
            m1, m2 = st.columns(2)
            m1.metric("Estimated fare", f"${feats['_est_fare']:.2f}")
            m2.metric("Avg speed", f"{feats['avg_speed_mph']:.1f} mph")
        # natural-language interpretation
        drivers = []
        if feats["is_rush_hour"]:
            drivers.append("it's during rush hour (tips trend lower)")
        if hour >= 22 or hour <= 4:
            drivers.append("it's a late-night trip (tips trend higher)")
        if feats["is_weekend"]:
            drivers.append("it's a weekend")
        if dist >= 10:
            drivers.append("it's a long-distance trip")
        expl = "; ".join(drivers) if drivers else "typical daytime weekday conditions"
        st.caption(f"Key factors considered: {expl}. "
                   f"Predicted class = {'HIGH tip (≥20%)' if pred else 'not high tip (<20%)'}.")

    st.divider()
    st.caption(config.WATERMARK)
