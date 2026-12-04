import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from occupancy_ml import ui
from occupancy_ml.config import FINAL_MODEL_NAME

ui.setup("Top 3 Models", "🏆")
st.title("🏆 The best 3 models")

res = ui.get_results()
if not res:
    st.error("`models/results.json` not found. Run `python scripts/train_final_models.py` (see README).")
    st.stop()
mm = res["models"]
rank = res["ranking_validation"]
medals = ["🥇", "🥈", "🥉"]

st.markdown(
    "**How the ranking is made:** by **macro F1 on the validation day** (23 Dec). This rule was fixed *before* looking at the test "
    "days, so the test set stays an honest check. Macro F1 gives every class the same weight, so the 81% empty-room majority "
    "cannot hide poor results on the rarer classes.")

cols = st.columns(3)
for i, (c, name) in enumerate(zip(cols, rank[:3])):
    m = mm[name]
    with c:
        st.markdown(f"### {medals[i]} {name}" + ("  ⭐ final" if name == FINAL_MODEL_NAME else ""))
        st.metric("Validation macro F1", f"{m['validation']['Macro F1']:.3f}")
        st.metric("Test macro F1", f"{m['test']['Macro F1']:.3f}")
        st.caption(f"Test accuracy {m['test']['Accuracy']:.3f} · test MAE {m['test']['MAE (people)']:.3f} people")
        st.caption("Settings: " + ", ".join(f"{k}={v}" for k, v in m["params"].items()))
st.caption("Logistic Regression and SVM are practically tied at the top (both 0.999). Logistic Regression is the **final model** "
           "because it ranks first by the rule and is the more explainable of the two (its weights can be read directly).")

st.info("**Important:** the ranking on the *test* days is different (see below). All models score ~0.99 on the validation day, "
        "but only 0.36-0.63 on the test days, because the room was much dimmer in January and the models rely heavily on light. "
        "The test set is also small for the occupied classes (93 rows with 2 people, 201 with 3, no class 1), so differences of a "
        "few points between models are **not reliable evidence** that one algorithm is better.")

st.subheader("Validation and test scores of all 7 models")
tab = pd.DataFrame({n: {"Validation macro F1": mm[n]["validation"]["Macro F1"], "Test macro F1": mm[n]["test"]["Macro F1"],
                        "Test accuracy": mm[n]["test"]["Accuracy"], "Test MAE (people)": mm[n]["test"]["MAE (people)"],
                        "Test QW kappa": mm[n]["test"]["QW Kappa"], "Test recall class 3": mm[n]["test"]["Recall 3"]} for n in rank}).T
tab.index = [f"{i+1}. {n}" for i, n in enumerate(rank)]
st.dataframe(tab.style.format("{:.3f}"))

fig = go.Figure()
fig.add_bar(name="Validation macro F1", x=rank, y=[mm[n]["validation"]["Macro F1"] for n in rank])
fig.add_bar(name="Test macro F1", x=rank, y=[mm[n]["test"]["Macro F1"] for n in rank])
fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.05], title="Macro F1"), height=420, legend_title="")
st.plotly_chart(fig)

top_test = res["ranking_test"][:3]
st.markdown("**For information only - top 3 on the test days:** " + ", ".join(f"{n} ({mm[n]['test']['Macro F1']:.3f})" for n in top_test) +
            ". The model was **not** switched after seeing these scores: that would be using the test set to choose the model.")

st.subheader("Try a model")
st.page_link("pages/4_Predict.py", label="Go to the Predict page", icon="🔮")
st.caption(f"Trained on days: {', '.join(res['train_days'] + res['validation_days'])} · tested on: {', '.join(res['test_days'])} · "
           f"{len(res['features'])} features · scaler for scaled models: {res['scaler']} · scikit-learn {res['sklearn_version']}")
