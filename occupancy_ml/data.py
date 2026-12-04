"""Loading data and building features."""
import pandas as pd
from .config import DATA_PATH, RAW_FEATURES


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Read the CSV and add a real `Timestamp` column."""
    df = pd.read_csv(path)
    df["Timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    return df


def add_aggregate_features(data: pd.DataFrame) -> pd.DataFrame:
    """Combine sensors at the same moment (needs only the 16 raw sensor columns)."""
    d = data.copy()
    temp = [f"S{i}_Temp" for i in range(1, 5)]
    light = [f"S{i}_Light" for i in range(1, 5)]
    sound = [f"S{i}_Sound" for i in range(1, 5)]
    d["Temp_mean"] = d[temp].mean(axis=1)
    d["Temp_range"] = d[temp].max(axis=1) - d[temp].min(axis=1)
    d["Light_mean"] = d[light].mean(axis=1)
    d["Light_max"] = d[light].max(axis=1)
    d["Sound_mean"] = d[sound].mean(axis=1)
    d["Sound_max"] = d[sound].max(axis=1)
    d["PIR_sum"] = d["S6_PIR"] + d["S7_PIR"]
    return d


def add_rolling_features(data: pd.DataFrame) -> pd.DataFrame:
    """Short history features. Only current and past rows are used, separately inside each day."""
    d = data.copy()
    key = d["Date"] if "Date" in d.columns else pd.Series(0, index=d.index)   # no date -> one single day
    g = d.groupby(key)
    d["Sound_mean_roll5"] = g["Sound_mean"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    d["Light_mean_roll5"] = g["Light_mean"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    d["PIR_roll10"] = g["PIR_sum"].transform(lambda s: s.rolling(10, min_periods=1).mean())
    d["CO2_change10"] = g["S5_CO2"].transform(lambda s: s - s.shift(10)).fillna(0)
    d["Temp_change10"] = g["Temp_mean"].transform(lambda s: s - s.shift(10)).fillna(0)
    return d


def add_all_features(data: pd.DataFrame) -> pd.DataFrame:
    return add_rolling_features(add_aggregate_features(data))


def load_features() -> pd.DataFrame:
    """Full data frame with every engineered feature."""
    return add_all_features(load_data())


def check_sensor_columns(df: pd.DataFrame):
    """Return the list of required sensor columns that are missing in `df`."""
    return [c for c in RAW_FEATURES if c not in df.columns]
