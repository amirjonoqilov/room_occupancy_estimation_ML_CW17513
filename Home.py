import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from occupancy_ml import ui
from occupancy_ml.config import FINAL_MODEL_NAME

ui.setup("Home", "🏢")

st.title("🏢 Room Occupancy Estimation with Machine Learning")
st.markdown(
    "**Can cheap, non-camera sensors tell us how many people (0-3) are in a room?** "
    "This app lets you explore the data, choose preprocessing steps, train and evaluate models, "
    "and try the final trained model on your own sensor readings."
)

res = ui.get_results()
df = ui.get_data()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Sensor readings", f"{len(df):,}")
c2.metric("Sensor features", "16 raw + 7 engineered")
c3.metric("Classes", "0, 1, 2, 3 people")
if res:
    fm = res["models"][res["final_model"]]
    c4.metric("Final model", res["final_model"])
    st.subheader("Key results of the final model")
    a, b, c = st.columns(3)
    a.metric("Validation macro F1 (day 23 Dec)", f"{fm['validation']['Macro F1']:.3f}")
    b.metric("Test macro F1 (unseen days, Jan)", f"{fm['test']['Macro F1']:.3f}",
             help="Macro F1 on two days three weeks later. Much lower than validation: the lighting conditions changed.")
    c.metric("Test accuracy", f"{fm['test']['Accuracy']:.3f}",
             help="Looks high because 86% of the test readings are an empty room. Macro F1 is the fairer score.")
else:
    st.warning("`models/results.json` was not found. Run `python scripts/train_final_models.py` first (see README).")

st.info(ui.CAUTION)

st.subheader("What you can do in this app")
cols = st.columns(3)
with cols[0]:
    st.page_link("pages/1_Data_Exploration.py", label="Data Exploration", icon="📊")
    st.caption("Shape, statistics, class balance, distributions, correlations, time plots, outliers and PCA.")
    st.page_link("pages/2_Preprocessing.py", label="Preprocessing", icon="🧹")
    st.caption("Choose features, scaler, outlier handling and how the data is split. See the effect straight away.")
with cols[1]:
    st.page_link("pages/3_Train_and_Evaluate.py", label="Train & Evaluate", icon="🧪")
    st.caption("Train any of the 7 algorithms with your own settings and read the metrics, confusion matrices and feature importance.")
    st.page_link("pages/4_Predict.py", label="Predict", icon="🔮")
    st.caption(f"Use the saved final model ({FINAL_MODEL_NAME}) or any other saved model on sensor values or on a CSV file.")
with cols[2]:
    st.page_link("pages/5_Top_3_Models.py", label="Top 3 Models", icon="🏆")
    st.caption("The three best models by validation score, with their test scores next to them.")
    st.page_link("pages/6_About.py", label="About", icon="ℹ️")
    st.caption("Data source, method, limitations, ethics and licence.")

with st.expander("Suggested path for a first visit"):
    st.markdown(
        "1. **Data Exploration** - see why light and CO2 are useful and why the classes are imbalanced.\n"
        "2. **Preprocessing** - keep the recommended choices, or try 'Random split' to see how a wrong split gives fake-good scores.\n"
        "3. **Train & Evaluate** - train Logistic Regression, then try a Decision Tree and compare.\n"
        "4. **Predict** - load the preset *3 people (dim room, like 10 Jan)* and watch the model fail.\n"
        "5. **Top 3 Models** - read why the best validation model is not the best on the test days."
    )

st.caption("Dataset: Room Occupancy Estimation, UCI Machine Learning Repository (Singh et al., 2018). Code: MIT licence.")
