"""Moodies CLV Dashboard — overview landing + channel drill-down.



Run locally:

    cd local

    .\\run_dashboard.ps1

"""

from __future__ import annotations



import sys

from pathlib import Path



_root = Path(__file__).resolve().parents[1]

if str(_root) not in sys.path:

    sys.path.insert(0, str(_root))



import pandas as pd

import streamlit as st



from dashboard.data_loader import PARQUET_PATH, load_dashboard

from dashboard.data_refresh import ensure_fresh_data

from dashboard.ui_theme import inject_css
from dashboard.views.channel_detail import render_channel_detail
from dashboard.views.overview import render_overview





def _ensure_data() -> pd.DataFrame:

    if not st.session_state.get("_refresh_done"):

        with st.spinner("Controleren of data ververst moet worden…"):

            try:

                log = ensure_fresh_data(write_bq=False)

                st.session_state._refresh_log = log

            except Exception as exc:

                st.session_state._refresh_error = str(exc)

            st.session_state._refresh_done = True



    if st.session_state.get("_refresh_error"):

        st.error(f"Data verversen mislukt: {st.session_state._refresh_error}")

        st.info("Voer handmatig uit: `python -m dashboard.data_refresh`")

        st.stop()



    if log := st.session_state.get("_refresh_log"):

        if any("pull" in line.lower() or "rebuilt" in line.lower() for line in log):

            st.sidebar.success("Data ververst:\n" + "\n".join(f"• {l}" for l in log[-3:]))



    if not PARQUET_PATH.exists():

        st.error("Geen dashboard-data gevonden na refresh.")

        st.info("Voer uit: `python -m dashboard.data_refresh --force`")

        st.stop()



    return load_dashboard()





def main() -> None:

    st.set_page_config(

        page_title="Moodies CLV Dashboard",

        page_icon="📊",

        layout="wide",

        initial_sidebar_state="collapsed",

    )

    st.markdown(inject_css(), unsafe_allow_html=True)

    if "page" not in st.session_state:

        st.session_state.page = "overview"

    if "selected_channel" not in st.session_state:

        st.session_state.selected_channel = None



    try:

        df = _ensure_data()

    except Exception as exc:

        st.error(f"Kan dashboard-data niet laden: {exc}")

        st.info("Voer uit: `python -m dashboard.data_refresh`")

        st.stop()



    run_at = df["run_at"].max() if "run_at" in df.columns else None

    run_label = (

        pd.Timestamp(run_at).strftime("%d %b %Y %H:%M")

        if pd.notna(run_at) else "onbekend"

    )



    with st.sidebar:

        st.markdown("**Navigatie**")

        if st.button("📊 Overzicht", use_container_width=True):

            st.session_state.page = "overview"

            st.rerun()

        if st.button("📈 Kanaaldetail", use_container_width=True):

            st.session_state.page = "detail"

            st.rerun()

        st.caption(f"Run: {run_label}")

        if st.session_state.get("selected_channel"):

            st.caption(f"Kanaal: {st.session_state.selected_channel}")



    if st.session_state.page == "detail":

        render_channel_detail(df, run_label)

    else:

        render_overview(df, run_label)





if __name__ == "__main__":

    main()


