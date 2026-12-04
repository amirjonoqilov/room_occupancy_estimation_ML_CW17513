"""Central settings. The same values are used in the notebook, the training script and the app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Occupancy_Estimation.csv"
MODELS_DIR = ROOT / "models"
RESULTS_PATH = MODELS_DIR / "results.json"

TARGET = "Room_Occupancy_Count"
CLASS_LABELS = [0, 1, 2, 3]
RANDOM_STATE = 42

# ---- the 16 raw sensor columns (same order as the CSV) ----
RAW_FEATURES = (
    [f"S{i}_Temp" for i in range(1, 5)] + [f"S{i}_Light" for i in range(1, 5)]
    + [f"S{i}_Sound" for i in range(1, 5)] + ["S5_CO2", "S5_CO2_Slope", "S6_PIR", "S7_PIR"]
)
# ---- engineered features (see notebook section 3.5) ----
AGG_FEATURES = ["Temp_mean", "Temp_range", "Light_mean", "Light_max", "Sound_mean", "Sound_max", "PIR_sum"]
ROLL_FEATURES = ["Sound_mean_roll5", "Light_mean_roll5", "PIR_roll10", "CO2_change10", "Temp_change10"]
FINAL_FEATURES = RAW_FEATURES + AGG_FEATURES          # 23 features used by the final model

# ---- split by whole days (see notebook section 3.3) ----
TRAIN_DAYS = ["2017/12/22", "2017/12/24", "2017/12/25", "2017/12/26"]
VAL_DAYS = ["2017/12/23"]
TEST_DAYS = ["2018/01/10", "2018/01/11"]

DEFAULT_SCALER = "MinMaxScaler"       # chosen in notebook section 3.5
FINAL_MODEL_NAME = "Logistic Regression"

# ---- best settings found by the notebook's grid search (validation day, macro F1) ----
BEST_PARAMS = {
    "Logistic Regression": {"C": 0.1, "class_weight": "balanced"},
    "KNN": {"n_neighbors": 3, "weights": "uniform"},
    "Decision Tree": {"max_depth": 3, "min_samples_leaf": 1, "class_weight": "balanced"},
    "Naive Bayes": {"var_smoothing": 1e-3},
    "SVM (RBF)": {"C": 1, "gamma": "scale", "class_weight": None},
    "Random Forest": {"max_depth": 5, "min_samples_leaf": 1, "class_weight": None},
    "Gradient Boosting": {"learning_rate": 0.1, "max_depth": 3, "min_samples_leaf": 20, "class_weight": None},
}
MODEL_NAMES = list(BEST_PARAMS)

# ---- the tuning grids used in the notebook (used by `scripts/train_final_models.py --tune`) ----
SEARCH_SPACE = {
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10, 100], "class_weight": [None, "balanced"]},
    "KNN": {"n_neighbors": [3, 5, 11, 21, 41], "weights": ["uniform", "distance"]},
    "Decision Tree": {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 10, 30, 100], "class_weight": [None, "balanced"]},
    "Naive Bayes": {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1]},
    "SVM (RBF)": {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1], "class_weight": [None, "balanced"]},
    "Random Forest": {"max_depth": [5, 10, None], "min_samples_leaf": [1, 5, 20, 50], "class_weight": [None, "balanced_subsample"]},
    "Gradient Boosting": {"learning_rate": [0.03, 0.1], "max_depth": [3, 6, None], "min_samples_leaf": [20, 100], "class_weight": [None, "balanced"]},
}

def model_filename(name: str) -> str:
    """File name used to save a model, e.g. 'Logistic Regression' -> 'logistic_regression.joblib'."""
    slug = "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return f"{slug}.joblib"
