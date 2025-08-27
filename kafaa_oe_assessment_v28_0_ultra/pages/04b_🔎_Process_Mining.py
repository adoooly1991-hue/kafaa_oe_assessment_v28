from components.boot import boot
mode = boot()

import streamlit as st, pandas as pd, io
st.set_page_config(page_title="Process Mining (optional)", layout="wide")
st.title("🔎 Process Mining — discover loops, rework, and queues")
st.caption("Upload an event log (CSV) with at least: case_id, activity, timestamp. If PM4Py is available, we will auto-discover your model.")

up = st.file_uploader("Upload event log CSV", type=["csv"])    
if up:
    df = pd.read_csv(up)
    st.dataframe(df.head(20))

    try:
        import pm4py
        from pm4py.objects.log.util import dataframe_utils
        from pm4py.algo.discovery.alpha import algorithm as alpha_miner
        df = dataframe_utils.convert_timestamp_columns_in_df(df)
        df = df.rename(columns={"case_id":"case:concept:name","activity":"concept:name","timestamp":"time:timestamp"})
        log = pm4py.format_dataframe(df, case_id="case:concept:name", activity_key="concept:name", timestamp_key="time:timestamp")
        net, im, fm = alpha_miner.apply(log)
        st.success("Model discovered with Alpha Miner.")
        st.write("(Rendering PNML/graph is environment-dependent; consider XES/PM4Py viewers.)")
    except Exception as e:
        st.warning("PM4Py not available or failed; install pm4py to enable discovery.")
