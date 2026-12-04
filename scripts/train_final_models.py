#!/usr/bin/env python
"""Train and save the seven models used by the Streamlit app, and write models/results.json.

Usage (from the project root):
    python scripts/train_final_models.py            # use the best settings stored in occupancy_ml/config.py
    python scripts/train_final_models.py --tune     # repeat the notebook's grid search first and report differences

What it does (same as notebook section 4):
  1. Train every model on the TRAIN days and score it on the VALIDATION day  -> validation results (used to rank/choose).
  2. Retrain every model on TRAIN + VALIDATION and score it ONCE on the TEST days -> test results.
  3. Save the retrained models (models/*.joblib) and all numbers (models/results.json).
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import sklearn
from sklearn.model_selection import ParameterGrid

from occupancy_ml.config import (BEST_PARAMS, SEARCH_SPACE, MODEL_NAMES, FINAL_MODEL_NAME, FINAL_FEATURES, TARGET,
                                 TRAIN_DAYS, VAL_DAYS, TEST_DAYS, MODELS_DIR, RESULTS_PATH, DEFAULT_SCALER)
from occupancy_ml.data import load_features
from occupancy_ml.metrics import evaluate, macro_f1, per_class_recall
from occupancy_ml.models import build_estimator, model_path


def tune(name, train, val):
    """Repeat the notebook's grid search for one algorithm. Returns (best_params, best_score)."""
    best, best_p = -1, None
    for p in ParameterGrid(SEARCH_SPACE[name]):
        m = build_estimator(name, p).fit(train[FINAL_FEATURES], train[TARGET])
        s = macro_f1(val[TARGET], m.predict(val[FINAL_FEATURES]))
        if s > best:
            best, best_p = s, p
    return best_p, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", action="store_true", help="repeat the grid search (a few minutes) and use the new best settings")
    args = ap.parse_args()

    df = load_features()
    train, val, test = (df[df["Date"].isin(d)] for d in (TRAIN_DAYS, VAL_DAYS, TEST_DAYS))
    tv = df[df["Date"].isin(TRAIN_DAYS + VAL_DAYS)]
    MODELS_DIR.mkdir(exist_ok=True)

    params = {k: dict(v) for k, v in BEST_PARAMS.items()}
    if args.tune:
        for name in MODEL_NAMES:
            t = time.time()
            p, s = tune(name, train, val)
            same = {k: p.get(k) for k in BEST_PARAMS[name]} == BEST_PARAMS[name]
            print(f"[tune] {name:20s} val macro F1 {s:.3f}  params {p}  {'(same as config)' if same else '(DIFFERENT from config)'}  {time.time()-t:.0f}s")
            params[name] = p

    results = {"sklearn_version": sklearn.__version__, "final_model": FINAL_MODEL_NAME, "features": FINAL_FEATURES,
               "scaler": DEFAULT_SCALER, "train_days": TRAIN_DAYS, "validation_days": VAL_DAYS, "test_days": TEST_DAYS, "models": {}}
    for name in MODEL_NAMES:
        # 1) validation result: train on training days only
        m_val = build_estimator(name, params[name]).fit(train[FINAL_FEATURES], train[TARGET])
        pv = m_val.predict(val[FINAL_FEATURES])
        # 2) test result: retrain on train + validation, score once on the test days
        m_fin = build_estimator(name, params[name]).fit(tv[FINAL_FEATURES], tv[TARGET])
        pt = m_fin.predict(test[FINAL_FEATURES])
        joblib.dump(m_fin, model_path(name), compress=3)
        results["models"][name] = {
            "file": model_path(name).name, "params": params[name],
            "validation": {**evaluate(val[TARGET], pv), **per_class_recall(val[TARGET], pv)},
            "test": {**evaluate(test[TARGET], pt), **per_class_recall(test[TARGET], pt)},
        }
        print(f"{name:20s} val macro F1 {results['models'][name]['validation']['Macro F1']:.3f} | "
              f"test macro F1 {results['models'][name]['test']['Macro F1']:.3f}")

    mm = results["models"]
    results["ranking_validation"] = sorted(mm, key=lambda n: -mm[n]["validation"]["Macro F1"])
    results["ranking_test"] = sorted(mm, key=lambda n: -mm[n]["test"]["Macro F1"])
    # the final model is chosen by the validation ranking (rule fixed before looking at the test set)
    assert results["ranking_validation"][0] in (FINAL_MODEL_NAME, "SVM (RBF)"), "ranking changed - check FINAL_MODEL_NAME"
    joblib.dump(joblib.load(model_path(FINAL_MODEL_NAME)), MODELS_DIR / "final_model.joblib", compress=3)
    RESULTS_PATH.write_text(json.dumps(results, indent=2, default=float))
    print(f"\nSaved {len(MODEL_NAMES)} models + final_model.joblib + results.json in {MODELS_DIR}")


if __name__ == "__main__":
    main()
