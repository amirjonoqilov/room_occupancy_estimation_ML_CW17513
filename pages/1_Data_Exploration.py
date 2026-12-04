import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from occupancy_ml import ui
from occupancy_ml.config import TARGET, RAW_FEATURES

ui.setup("Data Exploration", "📊")
st.title("📊 Data Exploration")
st.write("Before building any model, I look at the data: its size, quality, class balance, distributions and relationships. "
         "Each tab explains **what to look at** and **what it tells us**.")

df = ui.get_data().copy()
df["People"] = df[TARGET].astype(str)

tabs = st.tabs(["Overview", "Target & days", "Distributions", "Relationships", "Time view", "Outliers", "PCA"])

# ------------------------------------------------------------------ Overview
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", df.shape[1] - 2)       # without helper columns Timestamp/People
    c3.metric("Missing values", int(df[RAW_FEATURES + [TARGET]].isna().sum().sum()))
    c4.metric("Duplicate rows", int(df.drop(columns=["Timestamp", "People"]).duplicated().sum()))
    st.markdown("**First rows**")
    st.dataframe(df.drop(columns=["People"]).head(10))
    st.markdown("**Data types**")
    st.dataframe(pd.DataFrame({"dtype": df.drop(columns=["People"]).dtypes.astype(str),
                               "unique values": df.drop(columns=["People"]).nunique()}).T)
    st.markdown("**Summary statistics** (mean = typical value, std/variance = spread, skew = long tail)")
    s = df[RAW_FEATURES].describe().T[["mean", "std", "min", "50%", "max"]].rename(columns={"50%": "median"})
    s.insert(2, "variance", df[RAW_FEATURES].var())
    s["skew"] = df[RAW_FEATURES].skew()
    st.dataframe(s.style.format("{:,.3f}"))
    st.info("**What it tells us:** the data is clean (no missing values, no duplicates). Light, sound and motion are "
            "very skewed: the room is usually dark and quiet, with short bursts when people are present.")

# ------------------------------------------------------------------ Target
with tabs[1]:
    counts = df[TARGET].value_counts().sort_index()
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(x=[f"{c}" for c in counts.index], y=counts.values, text=[f"{v:,}<br>({v/len(df):.1%})" for v in counts.values],
                     labels={"x": "People in room", "y": "Readings"}, title="Class balance")
        st.plotly_chart(fig)
    with col2:
        ct = pd.crosstab(df["Date"], df[TARGET])
        fig = px.imshow(ct, text_auto=True, color_continuous_scale="Blues", aspect="auto", title="Readings per day and class")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig)
    st.info("**What it tells us:** 81% of the readings are an empty room, so *accuracy* would be misleading "
            "(always saying '0' scores 81%). Only 3 of the 7 dates (22 Dec, 23 Dec, 10 Jan) contain people, "
            "which limits how the data can be split.")

# ------------------------------------------------------------------ Distributions
with tabs[2]:
    feat = st.selectbox("Feature", RAW_FEATURES, index=RAW_FEATURES.index("S5_CO2"))
    by_class = st.checkbox("Colour by number of people", value=True)
    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x=feat, color="People" if by_class else None, nbins=50, barmode="overlay", opacity=0.65,
                           category_orders={"People": ["0", "1", "2", "3"]}, title=f"Distribution of {feat}")
        st.plotly_chart(fig)
    with col2:
        fig = px.box(df, x="People", y=feat, color="People", category_orders={"People": ["0", "1", "2", "3"]},
                     title=f"{feat} for each occupancy level", points=False)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig)
    st.markdown("**Mean of every feature for each occupancy level**")
    st.dataframe(df.groupby(TARGET)[RAW_FEATURES].mean().T.style.format("{:,.3f}"))
    st.info("**What it tells us:** every sensor type changes with the number of people - this is why prediction is possible. "
            "CO2 rises slowly, while light, sound and motion react quickly.")

# ------------------------------------------------------------------ Relationships
with tabs[3]:
    corr = df[RAW_FEATURES + [TARGET]].corr(method="spearman")
    fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto", title="Spearman correlation")
    fig.update_layout(height=650)
    st.plotly_chart(fig)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Correlation with the target** (strongest first)")
        st.dataframe(corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).to_frame("Spearman").style.format("{:.3f}"))
    with col2:
        st.markdown("**Kruskal-Wallis test** - do the 4 classes differ? Effect size = how much of the variation the class explains.")
        rows, n, k = [], len(df), 4
        for c in RAW_FEATURES:
            H, p = stats.kruskal(*[g[c].values for _, g in df.groupby(TARGET)])
            rows.append({"feature": c, "H": H, "p-value": p, "effect size (eta²)": (H - k + 1) / (n - k)})
        kw = pd.DataFrame(rows).sort_values("effect size (eta²)", ascending=False).set_index("feature")
        st.dataframe(kw.style.format({"H": "{:,.0f}", "p-value": "{:.2e}", "effect size (eta²)": "{:.3f}"}))
    st.info("**What it tells us:** the light sensors correlate most with occupancy, then motion, sound, temperature and CO2. "
            "Many features are highly correlated with each other (e.g. S1_Light and S2_Light: 0.998), so they carry almost "
            "the same information. That is why combining them into averages (feature engineering) makes sense. "
            "p-values are tiny for every feature because neighbouring readings are not independent, so look at the effect size.")

# ------------------------------------------------------------------ Time
with tabs[4]:
    day = st.selectbox("Day", sorted(df["Date"].unique()), index=0)
    d = df[df["Date"] == day]
    light = d[[f"S{i}_Light" for i in range(1, 5)]].mean(axis=1)
    sound = d[[f"S{i}_Sound" for i in range(1, 5)]].mean(axis=1)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=("People in room", "CO2 (ppm)", "Mean light", "Mean sound (V)"))
    fig.add_trace(go.Scatter(x=d["Timestamp"], y=d[TARGET], line_shape="hv", line_color="black"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d["Timestamp"], y=d["S5_CO2"], line_color="firebrick"), row=2, col=1)
    fig.add_trace(go.Scatter(x=d["Timestamp"], y=light, line_color="goldenrod"), row=3, col=1)
    fig.add_trace(go.Scatter(x=d["Timestamp"], y=sound, line_color="teal"), row=4, col=1)
    fig.update_layout(height=700, showlegend=False)
    st.plotly_chart(fig)
    st.info("**What it tells us:** CO2 rises slowly after people arrive and stays high after they leave, so on its own it is a "
            "*delayed* signal. Light, sound and motion change immediately. Compare 22 Dec (dark afternoon) with 10 Jan.")

# ------------------------------------------------------------------ Outliers
with tabs[5]:
    rows = {}
    for c in RAW_FEATURES:
        q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1
        rows[c] = ((df[c] < q1 - 1.5 * i) | (df[c] > q3 + 1.5 * i)).mean() * 100
    out = pd.Series(rows, name="% flagged (1.5 x IQR rule)").sort_values(ascending=False)
    col1, col2 = st.columns([1, 2])
    with col1:
        st.dataframe(out.to_frame().style.format("{:.1f}"))
    with col2:
        pick = st.multiselect("Show box plots for", RAW_FEATURES, default=["S1_Sound", "S1_Light", "S5_CO2"])
        if pick:
            cols = st.columns(len(pick))
            for cc, f in zip(cols, pick):
                fg = px.box(df, y=f, title=f)
                fg.update_traces(marker=dict(color="crimson", size=3, opacity=0.4))
                cc.plotly_chart(fg)
    st.info("**What it tells us:** many values are flagged (e.g. 17% of sound readings). But they are **real events** - talking, "
            "lights switched on, CO2 rising - and they are exactly the signal that people are present. "
            "So the project **keeps** them. You can test the other options on the *Preprocessing* page.")

# ------------------------------------------------------------------ PCA
with tabs[6]:
    X = StandardScaler().fit_transform(df[RAW_FEATURES])
    pca = PCA(n_components=2, random_state=42).fit(X)
    Z = pca.transform(X)
    idx = np.random.RandomState(42).choice(len(df), 4000, replace=False)
    fig = px.scatter(x=Z[idx, 0], y=Z[idx, 1], color=df["People"].values[idx], opacity=0.6,
                     category_orders={"color": ["0", "1", "2", "3"]}, labels={"x": "PC1", "y": "PC2", "color": "People"},
                     title=f"PCA of the sensor data ({pca.explained_variance_ratio_.sum():.0%} of variance in 2 components)")
    st.plotly_chart(fig)
    st.info("**What it tells us:** the empty-room readings form a tight group, and the occupied classes spread out in order "
            "(1 → 2 → 3). Classes 2 and 3 overlap, so I expect the hardest mistakes between neighbouring classes.")
