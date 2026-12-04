"""Preprocessing choices that the app lets the user change (and that the notebook compares)."""
from dataclasses import dataclass, field, asdict
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split

from .config import (RAW_FEATURES, AGG_FEATURES, ROLL_FEATURES, TARGET, TRAIN_DAYS, VAL_DAYS, TEST_DAYS,
                     DEFAULT_SCALER, RANDOM_STATE)

SCALERS = ["MinMaxScaler", "StandardScaler", "RobustScaler", "None"]
FEATURE_SETS = [
    "Raw + aggregate (recommended, 23)",
    "Raw only (16)",
    "Raw + aggregate + rolling (28)",
    "Aggregate only (9)",
    "Best-correlated features (top k)",
]
OUTLIER_OPTIONS = [
    "Keep all values (recommended)",
    "Clip to the 1st-99th percentile (limits taken from training data)",
    "Remove extreme rows from the training set (3 x IQR)",
]
SPLIT_MODES = ["By whole days (recommended)", "Random split (leaky - for comparison only)"]


def make_scaler(name: str):
    return {"MinMaxScaler": MinMaxScaler(), "StandardScaler": StandardScaler(),
            "RobustScaler": RobustScaler(), "None": None}[name]


@dataclass
class PrepConfig:
    """All preprocessing choices in one place."""
    feature_set: str = FEATURE_SETS[0]
    top_k: int = 10                      # only for 'Best-correlated features'
    max_inter_corr: float = 0.9          # skip a feature if it is this similar to one already chosen
    scaler: str = DEFAULT_SCALER
    outliers: str = OUTLIER_OPTIONS[0]
    split_mode: str = SPLIT_MODES[0]
    train_days: list = field(default_factory=lambda: list(TRAIN_DAYS))
    val_days: list = field(default_factory=lambda: list(VAL_DAYS))
    test_days: list = field(default_factory=lambda: list(TEST_DAYS))
    val_frac: float = 0.2                # only for the random split
    test_frac: float = 0.2

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@dataclass
class Prepared:
    features: list
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    scaler: str
    notes: list
    corr_table: pd.DataFrame | None = None


def select_by_corr(train_df: pd.DataFrame, candidates: list, k: int, max_inter_corr: float):
    """Rank candidate features by |Spearman correlation| with the target (training data only), then go down
    the list and skip any feature that is too similar to one that was already selected."""
    rho = train_df[candidates + [TARGET]].corr(method="spearman")[TARGET].drop(TARGET).abs().sort_values(ascending=False)
    inter = train_df[candidates].corr(method="spearman").abs()
    selected = []
    for f in rho.index:
        if all(inter.loc[f, s] < max_inter_corr for s in selected):
            selected.append(f)
        if len(selected) == k:
            break
    return selected, rho


def split_data(df_fe: pd.DataFrame, cfg: PrepConfig):
    if cfg.split_mode == SPLIT_MODES[1]:
        tv, te = train_test_split(df_fe, test_size=cfg.test_frac, stratify=df_fe[TARGET], random_state=RANDOM_STATE)
        rel = cfg.val_frac / (1 - cfg.test_frac)
        tr, va = train_test_split(tv, test_size=rel, stratify=tv[TARGET], random_state=RANDOM_STATE)
        return tr.sort_index(), va.sort_index(), te.sort_index()
    tr = df_fe[df_fe["Date"].isin(cfg.train_days)]
    va = df_fe[df_fe["Date"].isin(cfg.val_days)]
    te = df_fe[df_fe["Date"].isin(cfg.test_days)]
    return tr, va, te


def validate_config(df_fe: pd.DataFrame, cfg: PrepConfig):
    """Return a list of problems (empty list = fine)."""
    problems = []
    if cfg.split_mode == SPLIT_MODES[0]:
        sets = {"training": cfg.train_days, "validation": cfg.val_days, "test": cfg.test_days}
        for n, d in sets.items():
            if not d:
                problems.append(f"Choose at least one day for the {n} set.")
        a, b, c = map(set, sets.values())
        if (a & b) or (a & c) or (b & c):
            problems.append("The same day is used in more than one set. Each day must belong to one set only.")
    return problems


def prepare(df_fe: pd.DataFrame, cfg: PrepConfig) -> Prepared:
    """Apply the preprocessing choices. Everything that is learned (correlation ranking, clipping limits,
    outlier limits) is learned from the TRAINING part only, to avoid leakage."""
    tr, va, te = split_data(df_fe, cfg)
    notes, corr_table = [], None

    # --- feature set
    fs = cfg.feature_set
    if fs == FEATURE_SETS[0]:
        feats = RAW_FEATURES + AGG_FEATURES
    elif fs == FEATURE_SETS[1]:
        feats = list(RAW_FEATURES)
    elif fs == FEATURE_SETS[2]:
        feats = RAW_FEATURES + AGG_FEATURES + ROLL_FEATURES
    elif fs == FEATURE_SETS[3]:
        feats = AGG_FEATURES + ["S5_CO2", "S5_CO2_Slope"]
    else:
        feats, rho = select_by_corr(tr, RAW_FEATURES + AGG_FEATURES, cfg.top_k, cfg.max_inter_corr)
        corr_table = rho.rename("abs Spearman with target").to_frame()
        corr_table["selected"] = corr_table.index.isin(feats)

    # --- outliers (limits from training data only)
    tr, va, te = tr.copy(), va.copy(), te.copy()
    if cfg.outliers == OUTLIER_OPTIONS[1]:
        lo, hi = tr[feats].quantile(0.01), tr[feats].quantile(0.99)
        for part in (tr, va, te):
            part[feats] = part[feats].clip(lo, hi, axis=1)
        notes.append("Values were clipped to the 1st-99th percentile of the training data.")
    elif cfg.outliers == OUTLIER_OPTIONS[2]:
        q1, q3 = tr[feats].quantile(0.25), tr[feats].quantile(0.75)
        iqr = q3 - q1
        outside = (tr[feats].lt(q1 - 3 * iqr, axis=1) | tr[feats].gt(q3 + 3 * iqr, axis=1)).any(axis=1)
        before = tr[TARGET].value_counts().sort_index()
        tr = tr[~outside]
        after = tr[TARGET].value_counts().sort_index()
        lost = (before - after.reindex(before.index).fillna(0)).astype(int)
        notes.append(f"Removed {int(outside.sum())} of {len(outside)} training rows. Rows lost per class: "
                     + ", ".join(f"{int(k)}: {int(v)}" for k, v in lost.items()) + ".")

    return Prepared(features=feats, train=tr, val=va, test=te, scaler=cfg.scaler, notes=notes, corr_table=corr_table)
