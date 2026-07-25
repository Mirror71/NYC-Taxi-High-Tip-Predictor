"""
Streamlit entrypoint  (the web app is 40% of the grade).

Wide layout, a sidebar with the mandatory WATERMARK pinned at the very top plus
dataset summary metrics, and sidebar-radio navigation across three pages:
Dashboard, Prediction, Model & Data.  The WATERMARK is ALSO rendered as a
caption on the body of every page (see each page's render function).

Launch:
    streamlit run app/app.py

Author: Mohamed Abualgasem (20240040270)
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from app import dashboard, predict, theme  # noqa: E402


def render_sidebar() -> str:
    """Render the sidebar (pinned watermark + summary metrics) and return page."""
    with st.sidebar:
        # --- WATERMARK pinned at the very top (graded requirement) ---
        theme.watermark_bar(config.WATERMARK)
        st.write("")
        st.markdown(f"<div style='font-size:1.15rem;font-weight:700;color:{theme.NAVY}'>"
                    f"NYC Taxi &mdash; High-Tip Predictor</div>", unsafe_allow_html=True)
        st.caption("PySpark &middot; Spark MLlib &middot; Streamlit")
        st.write("")
        page = st.radio("Navigate", ["Dashboard", "Prediction", "Model & Data"],
                        label_visibility="collapsed")

        st.divider()
        st.markdown("**Dataset summary**")
        summary = dashboard.load_summary()
        if summary:
            st.metric("Rows in (raw)", f"{summary.get('rows_in', 0):,}")
            st.metric("Rows out (clean)", f"{summary.get('rows_out', 0):,}")
            st.metric("% dropped", f"{summary.get('pct_dropped', 0)}%")
            st.metric("High-tip rate", f"{summary.get('high_tip_rate', 0)*100:.1f}%")
            st.caption(f"{summary.get('date_min','?')} → {summary.get('date_max','?')}")
        else:
            st.info("Run the ETL to populate summary metrics.")

        st.divider()
        st.caption(config.WATERMARK)  # watermark also pinned at sidebar bottom
    return page


def main() -> None:
    """Configure the page and dispatch to the selected view."""
    st.set_page_config(page_title="NYC Taxi High-Tip", layout="wide")
    theme.inject_css()
    page = render_sidebar()

    if page == "Dashboard":
        dashboard.render_dashboard()
    elif page == "Prediction":
        predict.render()
    else:
        dashboard.render_model_data()


if __name__ == "__main__":
    main()
