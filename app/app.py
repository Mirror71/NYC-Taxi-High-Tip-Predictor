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
from app import dashboard, predict  # noqa: E402


def render_sidebar() -> str:
    """Render the sidebar (pinned watermark + summary metrics) and return page."""
    with st.sidebar:
        # --- WATERMARK pinned at the very top (graded requirement) ---
        st.markdown(
            f"<div style='padding:10px;border-radius:8px;background:#F2B701;"
            f"color:#111;font-weight:700;text-align:center;font-size:0.9rem'>"
            f"{config.WATERMARK}</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        st.title("🚕 NYC Taxi High-Tip")
        page = st.radio("Navigate", ["Dashboard", "Prediction", "Model & Data"])

        st.divider()
        st.subheader("Dataset summary")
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
    st.set_page_config(page_title="NYC Taxi High-Tip", page_icon="🚕", layout="wide")
    page = render_sidebar()

    if page == "Dashboard":
        dashboard.render_dashboard()
    elif page == "Prediction":
        predict.render()
    else:
        dashboard.render_model_data()


if __name__ == "__main__":
    main()
