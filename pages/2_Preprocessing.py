import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from occupancy_ml import ui
from occupancy_ml.config import TARGET, TRAIN_DAYS, VAL_DAYS, TEST_DAYS
from occupancy_ml.preprocessing import (PrepConfig, FEATURE_SETS, SCALERS, OUTLIER_OPTIONS, SPLIT_MODES,
                                        validate_config, make_scaler)

ui.setup("Preprocessing", "🧹")
st.title("🧹 Preprocessing choices")
st.write("Choose how the data is prepared. Your choices are **saved automatically** and used on the *Train & Evaluate* page. "
         "The recommended defaults are the ones I selected with experiments in the notebook (section 3).")

df_fe = ui.get_features()
saved = ui.saved_prep_config()
days = sorted(df_fe["Date"].unique())

if st.button("↩️ Reset to recommended choices"):
    st.session_state.pop("prep_config", None)
    for k in [k for k in st.session_state if k.startswith("pp_")]:
        del st.session_state[k]
    st.rerun()

left, right = st.columns([1, 1.2])

with left:
    st.subheader("1. Features")
    fs = st.radio("Feature set", FEATURE_SETS, index=FEATURE_SETS.index(saved.feature_set), key="pp_fs",
                  help="Notebook result: 'Raw + aggregate' was best for both Logistic Regression and Random Forest.")
    top_k, max_corr = saved.top_k, saved.max_inter_corr
    if fs == FEATURE_SETS[4]:
        top_k = st.slider("How many features to keep (k)", 3, 23, saved.top_k, key="pp_k")
        max_corr = st.slider("Skip a feature if it is this correlated with one already chosen", 0.5, 0.99, saved.max_inter_corr, 0.01, key="pp_mc")
    st.caption("Raw = the 16 original sensors. Aggregate = 7 combined features (e.g. mean light). "
               "Rolling = 5 features from the last few minutes.")

    st.subheader("2. Scaling")
    sc = st.selectbox("Scaler (used by Logistic Regression, KNN and SVM)", SCALERS, index=SCALERS.index(saved.scaler), key="pp_sc",
                      help="Fitted on training data only (inside a pipeline) so nothing leaks. Trees and Naive Bayes ignore it.")

    st.subheader("3. Outliers")
    ol = st.radio("Outlier handling", OUTLIER_OPTIONS, index=OUTLIER_OPTIONS.index(saved.outliers), key="pp_ol")

    st.subheader("4. Train / validation / test split")
    sm = st.radio("Split method", SPLIT_MODES, index=SPLIT_MODES.index(saved.split_mode), key="pp_sm")
    tr_d, va_d, te_d, vf, tf = saved.train_days, saved.val_days, saved.test_days, saved.val_frac, saved.test_frac
    if sm == SPLIT_MODES[0]:
        tr_d = st.multiselect("Training days", days, default=saved.train_days, key="pp_tr")
        va_d = st.multiselect("Validation days (used to compare models and tune)", days, default=saved.val_days, key="pp_va")
        te_d = st.multiselect("Test days (used once, at the end)", days, default=saved.test_days, key="pp_te")
    else:
        vf = st.slider("Validation share", 0.1, 0.3, saved.val_frac, 0.05, key="pp_vf")
        tf = st.slider("Test share", 0.1, 0.3, saved.test_frac, 0.05, key="pp_tf")
        st.warning("A random split puts almost identical neighbouring readings (30 seconds apart) in both training and test. "
                   "The scores will look **much better than they really are**. Try it, then compare with the day-based split.")

cfg = PrepConfig(feature_set=fs, top_k=top_k, max_inter_corr=max_corr, scaler=sc, outliers=ol, split_mode=sm,
                 train_days=tr_d, val_days=va_d, test_days=te_d, val_frac=vf, test_frac=tf)
problems = validate_config(df_fe, cfg)

with right:
    st.subheader("Effect of your choices")
    if problems:
        for p in problems:
            st.error(p)
        st.stop()
    st.session_state["prep_config"] = cfg.to_dict()
    prep = ui.get_prepared(json.dumps(cfg.to_dict()))
    st.success("Saved. These choices will be used on the *Train & Evaluate* page.")

    st.markdown(f"**Features used: {len(prep.features)}**")
    st.caption(", ".join(prep.features))
    if prep.corr_table is not None:
        with st.expander("Correlation ranking used for the selection (training data only)"):
            st.dataframe(prep.corr_table.style.format({"abs Spearman with target": "{:.3f}"}))
    for n in prep.notes:
        st.warning(n)

    sizes = pd.DataFrame({"Training": prep.train[TARGET].value_counts().sort_index(),
                          "Validation": prep.val[TARGET].value_counts().sort_index(),
                          "Test": prep.test[TARGET].value_counts().sort_index()}).reindex([0, 1, 2, 3]).fillna(0).astype(int)
    sizes.index = [f"{i} people" for i in sizes.index]
    sizes.loc["Total rows"] = sizes.sum()
    st.markdown("**Rows per class in every set**")
    st.dataframe(sizes)
    if (prep.test[TARGET] == 1).sum() == 0:
        st.caption("Note: the test set has no '1 person' readings, so class 1 can only be judged on the validation set.")

    st.markdown("**Scaling preview** (the scaler learns from the training rows only)")
    num_feats = [f for f in prep.features if f in prep.train.columns]
    feat = st.selectbox("Feature to preview", num_feats, index=num_feats.index("S5_CO2") if "S5_CO2" in num_feats else 0, key="pp_prev")
    scaler = make_scaler(cfg.scaler)
    before = prep.train[feat].values
    after = scaler.fit(prep.train[[feat]]).transform(prep.train[[feat]]).ravel() if scaler is not None else before
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=before, name="Before", opacity=0.6, nbinsx=40))
    fig.add_trace(go.Histogram(x=after, name=f"After ({cfg.scaler})", opacity=0.6, nbinsx=40))
    fig.update_layout(barmode="overlay", height=280, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig)
    if cfg.scaler == "RobustScaler":
        st.caption("RobustScaler divides by the IQR. Most light/sound/motion values are 0, so the IQR is almost 0 and the rare "
                   "non-zero readings become huge - this made KNN much worse in the notebook (0.654 vs 0.989 with MinMax).")

st.divider()
st.page_link("pages/3_Train_and_Evaluate.py", label="Next: Train & Evaluate →", icon="🧪")
