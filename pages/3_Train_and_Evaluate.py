import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import io
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, f1_score

from occupancy_ml import ui
from occupancy_ml.config import TARGET, BEST_PARAMS, RANDOM_STATE
from occupancy_ml.metrics import evaluate, per_class_recall, confusion_df, report_df
from occupancy_ml.models import ALGORITHMS, build_estimator
from occupancy_ml.preprocessing import validate_config

ui.setup("Train & Evaluate", "🧪")
st.title("🧪 Train & Evaluate")
st.write("Pick an algorithm, set its hyper-parameters, train it with the preprocessing choices from the previous page, "
         "and read the evaluation. Every run is added to a history table so you can compare.")

cfg = ui.saved_prep_config()
problems = validate_config(ui.get_features(), cfg)
if problems:
    st.error("Your preprocessing choices have a problem: " + " ".join(problems))
    st.page_link("pages/2_Preprocessing.py", label="Fix it on the Preprocessing page", icon="🧹")
    st.stop()
prep = ui.get_prepared(json.dumps(cfg.to_dict()))
F = prep.features

with st.expander("Preprocessing used (change it on the Preprocessing page)", expanded=False):
    st.markdown(f"- **Features:** {cfg.feature_set} → {len(F)} features\n- **Scaler:** {cfg.scaler}\n- **Outliers:** {cfg.outliers}\n"
                f"- **Split:** {cfg.split_mode}\n- **Rows:** train {len(prep.train):,} · validation {len(prep.val):,} · test {len(prep.test):,}")
    for n in prep.notes:
        st.warning(n)
    st.page_link("pages/2_Preprocessing.py", label="Change preprocessing", icon="🧹")

st.session_state.setdefault("runs", [])


# ------------------------------------------------------------------ helper: one full training run
def run_once(name, params, balanced, retrain_tv):
    """Train on the training set, score validation; optionally retrain on train+validation before the test score."""
    est = build_estimator(name, params, prep.scaler, balanced)
    Xtr, ytr = prep.train[F], prep.train[TARGET]
    est.fit(Xtr, ytr)
    preds = {"Train": (ytr, est.predict(Xtr))}
    if len(prep.val):
        preds["Validation"] = (prep.val[TARGET], est.predict(prep.val[F]))
    final = est
    if len(prep.test):
        if retrain_tv and len(prep.val):
            final = build_estimator(name, params, prep.scaler, balanced).fit(
                pd.concat([Xtr, prep.val[F]]), pd.concat([ytr, prep.val[TARGET]]))
        preds["Test"] = (prep.test[TARGET], final.predict(prep.test[F]))
    return final, preds


def add_run(name, params, balanced, preds):
    row = {"Run": len(st.session_state["runs"]) + 1, "Algorithm": name,
           "Settings": ", ".join(f"{k}={v}" for k, v in params.items()) + (", class weights" if balanced else ""),
           "Features": len(F), "Scaler": cfg.scaler, "Split": "days" if cfg.split_mode.startswith("By") else "random"}
    for part in ("Validation", "Test"):
        row[f"{part} macro F1"] = evaluate(*preds[part])["Macro F1"] if part in preds else np.nan
    row["Test MAE"] = evaluate(*preds["Test"])["MAE (people)"] if "Test" in preds else np.nan
    st.session_state["runs"].append(row)


# ------------------------------------------------------------------ 1. choose algorithm and settings
st.subheader("1. Algorithm and hyper-parameters")
col_a, col_b = st.columns([1, 1.4])
with col_a:
    name = st.selectbox("Algorithm", list(ALGORITHMS), index=0)
    spec = ALGORITHMS[name]
    st.caption(f"**{spec['family']}.** {spec['about']}")
    use_tuned = st.checkbox("Start from the best settings found in the notebook", value=True,
                            help="Found by grid search: train on training days, score on the validation day.")
    retrain_tv = st.checkbox("Retrain on train + validation before the test score", value=True,
                             help="This is what the notebook does for the final results. The test set is still never used for training.")
with col_b:
    params = {}
    pcols = st.columns(max(1, len(spec["params"])))
    for pc, p in zip(pcols, spec["params"]):
        best = BEST_PARAMS[name][p["name"]]
        opts = p["options"]
        default_idx = opts.index(best) if (use_tuned and best in opts) else 0
        params[p["name"]] = pc.selectbox(p["name"], opts, index=default_idx, help=p["help"],
                                         format_func=lambda v: "None (no limit)" if v is None else str(v),
                                         key=f"hp_{name}_{p['name']}_{use_tuned}")
    balanced = False
    if spec["class_weight"]:
        balanced = st.checkbox("Penalise mistakes on rare classes (class_weight='balanced')",
                               value=bool(use_tuned and BEST_PARAMS[name].get("class_weight")),
                               help="Errors on classes 1, 2, 3 cost more during training. Notebook result: no gain for LR/SVM/Tree, "
                                    "and worse for Random Forest and Gradient Boosting.")
    else:
        st.caption("This algorithm has no class-weight option.")
    if spec["needs_scaling"]:
        st.caption(f"Scaling: **{cfg.scaler}** is applied inside the pipeline (learned from training data only).")
    else:
        st.caption("This algorithm does not need scaling.")

# ------------------------------------------------------------------ 2. train
st.subheader("2. Train")
b1, b2 = st.columns(2)
if b1.button("▶️ Train this model", type="primary"):
    with st.spinner("Training..."):
        model, preds = run_once(name, params, balanced, retrain_tv)
    st.session_state["last"] = dict(name=name, params=params, balanced=balanced, model=model, preds=preds, features=F,
                                    cfg=cfg.to_dict())
    st.session_state.pop("perm", None)
    add_run(name, params, balanced, preds)
if b2.button("⚡ Compare all 7 algorithms (best notebook settings)"):
    prog = st.progress(0.0, text="Training all algorithms...")
    for i, nm in enumerate(ALGORITHMS):
        bp = {k: v for k, v in BEST_PARAMS[nm].items() if k != "class_weight"}
        bal = BEST_PARAMS[nm].get("class_weight") is not None
        _, pr = run_once(nm, bp, bal, retrain_tv)
        add_run(nm, bp, bal, pr)
        prog.progress((i + 1) / len(ALGORITHMS), text=f"Done: {nm}")
    prog.empty()

# ------------------------------------------------------------------ 3. results of the last trained model
last = st.session_state.get("last")
if last:
    st.subheader(f"3. Evaluation - {last['name']}")
    preds = last["preds"]
    rows = {}
    for part, (yt, yp) in preds.items():
        rows[part] = {**evaluate(yt, yp), **per_class_recall(yt, yp)}
    mt = pd.DataFrame(rows).T
    st.dataframe(mt.style.format("{:.3f}", na_rep="-"))
    if "Train" in preds and "Validation" in preds:
        gap = mt.loc["Train", "Macro F1"] - mt.loc["Validation", "Macro F1"]
        if gap > 0.1:
            st.warning(f"Training macro F1 is {gap:.2f} higher than validation: the model may be over-fitting.")
    if "Test" in preds and "Validation" in preds:
        gap = mt.loc["Validation", "Macro F1"] - mt.loc["Test", "Macro F1"]
        if gap > 0.2:
            st.warning(f"Validation macro F1 is {gap:.2f} higher than the test score. In this project the cause was a change "
                       "in lighting between December and January (see *About* and the *Predict* presets).")
    st.caption("Macro F1 (the main metric) averages the F1-score of each class, so the empty-room majority cannot hide poor results. "
               "MAE = average error in people. QW Kappa punishes big mistakes more. Recall k = share of class k that was found "
               "(- means the class is not in that set).")

    shown = [p for p in ("Validation", "Test") if p in preds]
    cc = st.columns(len(shown)) if shown else []
    for c, p in zip(cc, shown):
        c.plotly_chart(ui.confusion_fig(confusion_df(*preds[p]), f"{p} - confusion matrix (counts)"))
    if shown:
        which = st.radio("Per-class report for", shown, horizontal=True, index=len(shown) - 1)
        st.dataframe(report_df(*preds[which]).style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}"}))

    # feature importance
    st.markdown("**Which features does the model use?** (permutation importance: shuffle one feature and see how much the score drops)")
    if st.button("Compute permutation importance"):
        eval_df = prep.test if len(prep.test) else prep.val
        present = sorted(eval_df[TARGET].unique())
        scorer = make_scorer(f1_score, average="macro", labels=present, zero_division=0)
        with st.spinner("Computing..."):
            pi = permutation_importance(last["model"], eval_df[last["features"]], eval_df[TARGET], scoring=scorer,
                                        n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
        st.session_state["perm"] = pd.Series(pi.importances_mean, index=last["features"]).sort_values(ascending=False)
    if "perm" in st.session_state:
        top = st.session_state["perm"].head(15).iloc[::-1]
        fig = px.bar(x=top.values, y=top.index, orientation="h", labels={"x": "Drop in macro F1 when shuffled", "y": ""})
        fig.update_layout(height=450)
        st.plotly_chart(fig)
        st.caption("In the notebook, `Light_max` was by far the most important feature - the model depends mainly on light.")

    buf = io.BytesIO()
    joblib.dump({"model": last["model"], "features": last["features"], "name": last["name"]}, buf)
    st.download_button("⬇️ Download this trained model (.joblib)", buf.getvalue(), file_name="my_trained_model.joblib")
    st.page_link("pages/4_Predict.py", label="Use it on the Predict page (when it only uses raw + aggregate features)", icon="🔮")

# ------------------------------------------------------------------ 4. run history
runs = st.session_state["runs"]
if runs:
    st.subheader("Run history")
    hist = pd.DataFrame(runs)
    st.dataframe(hist.style.format({"Validation macro F1": "{:.3f}", "Test macro F1": "{:.3f}", "Test MAE": "{:.3f}"}, na_rep="-"))
    plot = hist.assign(Label=hist["Run"].astype(str) + ": " + hist["Algorithm"])
    fig = px.bar(plot, x="Label", y=["Validation macro F1", "Test macro F1"], barmode="group", labels={"value": "Macro F1", "Label": ""})
    fig.update_layout(height=380, legend_title="")
    st.plotly_chart(fig)
    if st.button("🗑️ Clear history"):
        st.session_state["runs"] = []
        st.rerun()
