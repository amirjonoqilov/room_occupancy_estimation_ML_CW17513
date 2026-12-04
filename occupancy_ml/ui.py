"""Small helpers shared by the Streamlit pages (cached loading, charts, page set-up)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .config import RESULTS_PATH, CLASS_LABELS
from .data import load_data, load_features
from .models import load_model
from .preprocessing import PrepConfig, prepare

ROOT = Path(__file__).resolve().parents[1]
CAUTION = ("**Please read:** the models were trained on one room and four days of data. On new days the lighting "
           "changed and the models made large mistakes (they relied too much on the light sensor). "
           "Use the app to learn and to experiment - **do not use it for safety decisions.**")


def setup(title: str, icon: str = "🏢"):
    """Must be the first Streamlit call of a page."""
    st.set_page_config(page_title=f"{title} - Occupancy ML", page_icon=icon, layout="wide")
    with st.sidebar:
        st.markdown("### 🏢 Room Occupancy Estimation")
        st.caption("Machine Learning coursework project. Predicts 0-3 people in a room from non-intrusive sensors.")


# ---------------------------------------------------------------- cached loaders
@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    return load_data()


@st.cache_data(show_spinner=False)
def get_features() -> pd.DataFrame:
    return load_features()


@st.cache_data(show_spinner=False)
def get_results():
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return None


@st.cache_resource(show_spinner="Loading model...")
def get_model(name: str):
    return load_model(name)


@st.cache_data(show_spinner="Preparing data...")
def get_prepared(cfg_json: str):
    return prepare(get_features(), PrepConfig.from_dict(json.loads(cfg_json)))


def saved_prep_config() -> PrepConfig:
    """The preprocessing choices made on page 2 (or the recommended defaults)."""
    return PrepConfig.from_dict(st.session_state.get("prep_config", PrepConfig().to_dict()))


# ---------------------------------------------------------------- charts
def confusion_fig(cm_df: pd.DataFrame, title: str, normalized=False):
    fig = px.imshow(cm_df, text_auto=".2f" if normalized else True, color_continuous_scale="Blues",
                    aspect="auto", zmin=0, zmax=1 if normalized else None)
    fig.update_layout(title=title, coloraxis_showscale=False, margin=dict(l=10, r=10, t=50, b=10), height=360)
    fig.update_xaxes(side="bottom")
    return fig


def proba_fig(proba: pd.Series):
    fig = go.Figure(go.Bar(x=[f"{c} people" if c != 1 else "1 person" for c in proba.index], y=proba.values,
                           marker_color=["#2E75B6" if v == proba.max() else "#B7C3D0" for v in proba.values],
                           text=[f"{v:.0%}" for v in proba.values], textposition="outside"))
    fig.update_layout(yaxis=dict(range=[0, 1.1], title="Probability"), height=300, margin=dict(l=10, r=10, t=20, b=10))
    return fig


def people_word(n) -> str:
    n = int(n)
    return "1 person" if n == 1 else f"{n} people"
