import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from occupancy_ml import ui
from occupancy_ml.config import (RAW_FEATURES, FINAL_FEATURES, TARGET, MODEL_NAMES, FINAL_MODEL_NAME, TRAIN_DAYS, VAL_DAYS, TEST_DAYS)
from occupancy_ml.data import add_aggregate_features, check_sensor_columns
from occupancy_ml.metrics import evaluate, confusion_df, per_class_recall
from occupancy_ml.models import predict_with_proba

ui.setup("Predict", "🔮")
st.title("🔮 Predict room occupancy")
st.write("Use a **saved model** on sensor values you type in, or on a CSV file. "
         "The final model is the one chosen in the notebook (best validation macro F1, and the most explainable of the tied top models).")
st.warning(ui.CAUTION)

df = ui.get_features()

# ------------------------------------------------------------------ choose the model
labels = [f"{FINAL_MODEL_NAME}  (final model)"] + [m for m in MODEL_NAMES if m != FINAL_MODEL_NAME]
session_model = st.session_state.get("last")
session_ok = bool(session_model) and set(session_model["features"]) <= set(FINAL_FEATURES)
if session_ok:
    labels.append(f"My model from the Train page ({session_model['name']})")
choice = st.selectbox("Model", labels, help="Saved models were trained on train + validation days with the best notebook settings.")
if choice.startswith("My model"):
    model, feats = session_model["model"], session_model["features"]
else:
    model, feats = ui.get_model(choice.split("  (")[0]), FINAL_FEATURES
st.caption(f"This model uses {len(feats)} features computed from the 16 raw sensor values.")


def predict_frame(raw: pd.DataFrame, m, f):
    X = add_aggregate_features(raw)[f]
    return predict_with_proba(m, X)


tab_manual, tab_csv = st.tabs(["✍️ Enter sensor values", "📁 Upload a CSV file"])

# ------------------------------------------------------------------ manual input
with tab_manual:
    ref = df[RAW_FEATURES]
    dec = df[df["Date"].isin(TRAIN_DAYS + VAL_DAYS)]
    jan = df[df["Date"].isin(TEST_DAYS)]
    presets = {
        "Empty room (typical)": dec[dec[TARGET] == 0][RAW_FEATURES].median(),
        "1 person (typical)": dec[dec[TARGET] == 1][RAW_FEATURES].median(),
        "2 people (typical)": dec[dec[TARGET] == 2][RAW_FEATURES].median(),
        "3 people - bright room (like December)": dec[dec[TARGET] == 3][RAW_FEATURES].median(),
        "3 people - DIM room (like 10 Jan) → the model fails": jan[jan[TARGET] == 3][RAW_FEATURES].median(),
    }

    def apply_preset():
        for f in RAW_FEATURES:
            st.session_state[f"in_{f}"] = float(presets[st.session_state["preset"]][f])

    st.selectbox("Start from a typical reading", list(presets), key="preset", on_change=apply_preset,
                 help="Median sensor values of real readings. Then change any slider.")
    if f"in_{RAW_FEATURES[0]}" not in st.session_state:
        for f in RAW_FEATURES:
            st.session_state[f"in_{f}"] = float(presets[list(presets)[0]][f])

    def slider(f, label=None):
        lo, hi = float(ref[f].min()), float(ref[f].max())
        step = float(f"{(hi - lo) / 200:.2g}") or 0.01
        st.session_state[f"in_{f}"] = min(max(st.session_state[f"in_{f}"], lo), hi)
        return st.slider(label or f, lo, hi, step=step, key=f"in_{f}")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**🌡️ Temperature (°C)**")
        vals = {f"S{i}_Temp": slider(f"S{i}_Temp") for i in range(1, 5)}
    with c2:
        st.markdown("**💡 Light**")
        vals.update({f"S{i}_Light": slider(f"S{i}_Light") for i in range(1, 5)})
    with c3:
        st.markdown("**🔊 Sound (V)**")
        vals.update({f"S{i}_Sound": slider(f"S{i}_Sound") for i in range(1, 5)})
    with c4:
        st.markdown("**🫁 CO2 and 🚶 motion**")
        vals["S5_CO2"] = slider("S5_CO2", "S5_CO2 (ppm)")
        vals["S5_CO2_Slope"] = slider("S5_CO2_Slope", "S5_CO2_Slope (change)")
        for f in ("S6_PIR", "S7_PIR"):
            vals[f] = st.radio(f, [0, 1], format_func=lambda v: "motion" if v else "no motion", horizontal=True, key=f"in_{f}")

    row = pd.DataFrame([vals])[RAW_FEATURES]
    pred, proba = predict_frame(row, model, feats)
    st.divider()
    r1, r2 = st.columns([1, 1.3])
    with r1:
        st.markdown("### Predicted occupancy")
        st.markdown(f"<h1 style='margin-top:-10px'>{ui.people_word(pred[0])}</h1>", unsafe_allow_html=True)
        if proba is not None:
            st.caption(f"Model confidence: {proba.iloc[0].max():.0%}")
        else:
            st.caption("This model type gives no probabilities in this project.")
        with st.expander("Engineered features computed from your values"):
            st.dataframe(add_aggregate_features(row)[FINAL_FEATURES[16:]].T.rename(columns={0: "value"}))
    with r2:
        if proba is not None:
            st.plotly_chart(ui.proba_fig(proba.iloc[0]))
    if st.checkbox("Show what all 7 saved models say for this input"):
        out = []
        for m in MODEL_NAMES:
            p, pr = predict_frame(row, ui.get_model(m), FINAL_FEATURES)
            out.append({"Model": m, "Prediction": ui.people_word(p[0]),
                        "Confidence": f"{pr.iloc[0].max():.0%}" if pr is not None else "-"})
        st.dataframe(pd.DataFrame(out).set_index("Model"))
        st.caption("Try the 'DIM room' preset: all models predict an empty room even though 3 people were present.")

# ------------------------------------------------------------------ CSV
with tab_csv:
    st.markdown("Upload a CSV with the **16 sensor columns** (same names as the dataset). "
                "`Date`, `Time` and the true `Room_Occupancy_Count` are optional; if the true count is included, the app evaluates the model.")
    up = st.file_uploader("CSV file", type="csv")
    use_sample = st.button("Or use the test days of the dataset (10-11 Jan 2018) as an example")
    data = None
    if up is not None:
        try:
            data = pd.read_csv(up)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
    elif use_sample or st.session_state.get("csv_sample"):
        st.session_state["csv_sample"] = True
        data = ui.get_data()
        data = data[data["Date"].isin(TEST_DAYS)].drop(columns=["Timestamp"]).reset_index(drop=True)
    if data is not None:
        missing = check_sensor_columns(data)
        if missing:
            st.error("These required columns are missing: " + ", ".join(missing))
        else:
            raw = data[RAW_FEATURES].apply(pd.to_numeric, errors="coerce")
            if raw.isna().any().any():
                st.error("Some sensor values are missing or not numbers. Please clean the file first.")
            else:
                pred, proba = predict_frame(raw, model, feats)
                out = data.copy()
                out["Predicted_Occupancy"] = pred
                if proba is not None:
                    out["Confidence"] = proba.max(axis=1).round(3)
                st.success(f"{len(out):,} rows predicted.")
                st.dataframe(out.head(200))
                st.download_button("⬇️ Download predictions (CSV)", out.to_csv(index=False), file_name="predictions.csv")
                if TARGET in data.columns:
                    yt = pd.to_numeric(data[TARGET], errors="coerce")
                    if yt.notna().all():
                        yt = yt.astype(int)
                        st.markdown("#### Evaluation against your true counts")
                        m = {**evaluate(yt, pred), **per_class_recall(yt, pred)}
                        st.dataframe(pd.DataFrame(m, index=["value"]).style.format("{:.3f}", na_rep="-"))
                        st.plotly_chart(ui.confusion_fig(confusion_df(yt, pred), "Confusion matrix (counts)"))
                if "Date" in data.columns and "Time" in data.columns:
                    ts = pd.to_datetime(data["Date"].astype(str) + " " + data["Time"].astype(str), errors="coerce")
                    tl = pd.DataFrame({"Time": ts, "Predicted": pred})
                    if TARGET in data.columns:
                        tl["True"] = data[TARGET].values
                    tl = tl.dropna(subset=["Time"]).melt("Time", var_name="Series", value_name="People")
                    fig = px.line(tl, x="Time", y="People", color="Series", line_shape="hv", title="True vs predicted over time")
                    st.plotly_chart(fig)
