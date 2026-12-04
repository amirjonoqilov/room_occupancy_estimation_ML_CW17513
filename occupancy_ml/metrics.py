"""Evaluation metrics (same as the notebook)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error,
                             cohen_kappa_score, confusion_matrix, recall_score, classification_report)
from .config import CLASS_LABELS


def evaluate(y_true, y_pred) -> dict:
    """Accuracy, balanced accuracy, macro F1, MAE (in people) and quadratic weighted kappa.
    Class-averaged scores use only the classes that really exist in `y_true`."""
    labels = np.unique(y_true)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Acc": balanced_accuracy_score(y_true, y_pred),
        "Macro F1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "MAE (people)": mean_absolute_error(y_true, y_pred),
        "QW Kappa": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro", labels=np.unique(y_true), zero_division=0)


def per_class_recall(y_true, y_pred) -> dict:
    """Recall of each class; NaN when the class is not present in y_true."""
    y_true = np.asarray(y_true)
    rec = recall_score(y_true, y_pred, average=None, labels=CLASS_LABELS, zero_division=0)
    return {f"Recall {c}": (float(r) if (y_true == c).any() else float("nan")) for c, r in zip(CLASS_LABELS, rec)}


def confusion_df(y_true, y_pred, normalize=False) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    if normalize:
        with np.errstate(invalid="ignore", divide="ignore"):
            cm = cm / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)
    return pd.DataFrame(cm, index=[f"True {c}" for c in CLASS_LABELS], columns=[f"Pred {c}" for c in CLASS_LABELS])


def report_df(y_true, y_pred) -> pd.DataFrame:
    labels = [int(c) for c in np.unique(y_true)]
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    rows = {f"{c} people": rep[str(c)] for c in labels}
    out = pd.DataFrame(rows).T[["precision", "recall", "f1-score", "support"]]
    out["support"] = out["support"].astype(int)
    return out
