"""Algorithms, model building, saving and loading."""
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from .config import (RANDOM_STATE, BEST_PARAMS, MODELS_DIR, model_filename, FINAL_FEATURES, TARGET,
                     TRAIN_DAYS, VAL_DAYS, DEFAULT_SCALER)
from .preprocessing import make_scaler

# What the app shows for every algorithm: needs scaling? supports class weights? which settings can be changed?
ALGORITHMS = {
    "Logistic Regression": dict(
        family="Linear", needs_scaling=True, class_weight=True,
        about="Simple linear model. A good first test: is a straight-line boundary enough?",
        params=[dict(name="C", options=[0.01, 0.1, 1, 10, 100],
                     help="Inverse of regularisation strength. Small C = simpler model (less over-fitting).")]),
    "KNN": dict(
        family="Instance-based", needs_scaling=True, class_weight=False,
        about="Predicts from the most similar past readings.",
        params=[dict(name="n_neighbors", options=[3, 5, 11, 21, 41], help="How many neighbours vote."),
                dict(name="weights", options=["uniform", "distance"], help="Equal votes, or closer neighbours count more.")]),
    "Decision Tree": dict(
        family="Rule-based", needs_scaling=False, class_weight=True,
        about="If-then rules. Easy to read, but one small tree can be unstable.",
        params=[dict(name="max_depth", options=[3, 5, 8, None], help="How deep the tree can grow."),
                dict(name="min_samples_leaf", options=[1, 10, 30, 100], help="Minimum rows in a leaf (prevents memorising).")]),
    "Naive Bayes": dict(
        family="Probabilistic", needs_scaling=False, class_weight=False,
        about="Very fast. Assumes the features are independent (not true here, so a useful test).",
        params=[dict(name="var_smoothing", options=[1e-9, 1e-7, 1e-5, 1e-3, 1e-1], help="Small number added to variances for stability.")]),
    "SVM (RBF)": dict(
        family="Kernel", needs_scaling=True, class_weight=True,
        about="Learns curved decision boundaries.",
        params=[dict(name="C", options=[0.1, 1, 10, 100], help="Penalty for errors."),
                dict(name="gamma", options=["scale", 0.01, 0.1], help="How far the influence of one example reaches.")]),
    "Random Forest": dict(
        family="Ensemble (bagging)", needs_scaling=False, class_weight=True,
        about="Many trees voting (300 trees). Strong on tabular data and hard to over-fit.",
        params=[dict(name="max_depth", options=[5, 10, None], help="Maximum depth of every tree."),
                dict(name="min_samples_leaf", options=[1, 5, 20, 50], help="Minimum rows in a leaf.")]),
    "Gradient Boosting": dict(
        family="Ensemble (boosting)", needs_scaling=False, class_weight=True,
        about="Trees built one after another, each fixing the previous errors (200 rounds).",
        params=[dict(name="learning_rate", options=[0.03, 0.1], help="Step size of every round."),
                dict(name="max_depth", options=[3, 6, None], help="Maximum depth of every tree."),
                dict(name="min_samples_leaf", options=[20, 100], help="Minimum rows in a leaf.")]),
}


def build_estimator(name: str, params: dict | None = None, scaler: str = DEFAULT_SCALER, balanced: bool | None = None):
    """Create an untrained model. Scaling (if the algorithm needs it) is inside a Pipeline,
    so it is learned from the training data only."""
    p = dict(BEST_PARAMS[name] if params is None else params)
    cw_param = p.pop("class_weight", None)
    if balanced is None:
        balanced = cw_param is not None
    cw = None
    if balanced:
        cw = "balanced_subsample" if name == "Random Forest" else "balanced"

    if name == "Logistic Regression":
        est = LogisticRegression(max_iter=3000, class_weight=cw, **p)
    elif name == "KNN":
        est = KNeighborsClassifier(**p)
    elif name == "Decision Tree":
        est = DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight=cw, **p)
    elif name == "Naive Bayes":
        est = GaussianNB(**p)
    elif name == "SVM (RBF)":
        est = SVC(kernel="rbf", random_state=RANDOM_STATE, class_weight=cw, **p)
    elif name == "Random Forest":
        est = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1, class_weight=cw, **p)
    elif name == "Gradient Boosting":
        est = HistGradientBoostingClassifier(max_iter=200, random_state=RANDOM_STATE, class_weight=cw, **p)
    else:
        raise ValueError(f"Unknown algorithm: {name}")

    sc = make_scaler(scaler)
    if ALGORITHMS[name]["needs_scaling"] and sc is not None:
        return Pipeline([("scale", sc), ("m", est)])
    return est


# ------------------------------------------------------------------ saved models
def model_path(name: str):
    return MODELS_DIR / model_filename(name)


def train_final(name: str, df_fe: pd.DataFrame):
    """Train a model exactly like the notebook's final step: best settings, 23 features,
    MinMax scaler, trained on Train + Validation days."""
    tv = df_fe[df_fe["Date"].isin(TRAIN_DAYS + VAL_DAYS)]
    model = build_estimator(name, BEST_PARAMS[name])
    model.fit(tv[FINAL_FEATURES], tv[TARGET])
    return model


def load_model(name: str):
    """Load a saved model. If the file is missing or was saved with another scikit-learn version,
    the model is simply trained again (takes a few seconds)."""
    path = model_path(name)
    try:
        return joblib.load(path)
    except Exception:
        from .data import load_features
        return train_final(name, load_features())


def predict_with_proba(model, X: pd.DataFrame):
    """Return (labels, probabilities or None). SVC has no probabilities in this project."""
    pred = model.predict(X)
    proba = None
    if hasattr(model, "predict_proba"):
        try:
            proba = pd.DataFrame(model.predict_proba(X), columns=[int(c) for c in model.classes_], index=X.index)
            proba = proba.reindex(columns=[0, 1, 2, 3], fill_value=0.0)
        except Exception:
            proba = None
    return pred, proba
