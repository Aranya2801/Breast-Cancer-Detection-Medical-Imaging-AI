"""Small demo UI.  streamlit run app/streamlit_app.py

Research demo only - the model was trained on 569 cases from one hospital
in the early 90s and has never been validated anywhere else.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcd.data import load_wdbc
from bcd.predict import Predictor

st.set_page_config(page_title="WDBC classifier", layout="wide")
st.title("FNA cytology - benign vs malignant")
st.caption("Research demo. Not for clinical use.")


@st.cache_resource
def get_predictor():
    return Predictor()


@st.cache_data
def get_data():
    X, y = load_wdbc()
    return X, y


pred = get_predictor()
X, y = get_data()
st.sidebar.write(f"model: `{pred.name}`  \nthreshold: `{pred.threshold:.3f}` "
                 f"(chosen for 98% sensitivity on out-of-fold training predictions)")

tab1, tab2 = st.tabs(["Single case", "Batch CSV"])

with tab1:
    i = st.number_input("row from the WDBC file", 0, len(X) - 1, 0)
    case = X.iloc[[i]]
    res = pred.predict(case).iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("P(malignant)", f"{res.p_malignant:.3f}")
    c2.metric("conformal set (95%)", res.conformal_set)
    c3.metric("suggestion", res.suggestion)
    st.write(f"recorded diagnosis: **{'malignant' if y.iloc[i] else 'benign'}**")
    # note: this row may have been in the training split, so a correct answer here proves nothing

    z = ((case.iloc[0] - X.mean()) / X.std()).sort_values()
    st.bar_chart(pd.DataFrame({"z-score vs. dataset": z}), horizontal=True, height=600)

with tab2:
    f = st.file_uploader("CSV with the 30 WDBC feature columns", type="csv")
    if f is not None:
        df = pd.read_csv(f)
        try:
            out = pred.predict(df)
            st.dataframe(pd.concat([df.get(["id"], pd.DataFrame()), out], axis=1))
            st.download_button("download", out.to_csv(index=False), "predictions.csv")
        except ValueError as e:
            st.error(str(e))
