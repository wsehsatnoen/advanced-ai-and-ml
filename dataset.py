import pandas as pd
import numpy as np

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer

OBSERVED_COLUMNS = ["wx_tmax_anom", "wx_tmin_anom", "wx_rain", "wx_freeze", "wx_heat"]
FORECAST_COLUMNS = ["fc7_tmax_anom", "fc7_rain", "fc7_freeze", "fc7_heat"]
HORIZON = 28

WEATHER_SETS = {
    "no_weather": [],
    "fc7": FORECAST_COLUMNS,
    "observed": OBSERVED_COLUMNS,
    "weather": OBSERVED_COLUMNS + FORECAST_COLUMNS,
}

WX_COLUMNS = OBSERVED_COLUMNS + FORECAST_COLUMNS

STATIC_CATS = ["item_id", "dept_id", "cat_id", "store_id"]
KNOWN_CATS = ["wday", "month", "event_name_1", "event_type_1"]
KNOWN_REALS = ["sell_price", "snap_TX"]
ENCODER_LENGTH = 112

def load_data() -> pd.DataFrame:
    path = "./data/tx_long.parquet"
    df = pd.read_parquet(path)
    df["time_index"] = df["d_num"].astype(int)
    return df

def load_horizon_weather(needed_dataset) -> pd.DataFrame:
    path = f"./data/texas_weather_{needed_dataset}.csv"
    horizon = pd.read_csv(path)
    horizon["d_num"] = horizon["d"].str[2:].astype(int)
    return horizon.set_index("d_num")[WX_COLUMNS].astype(np.float32)

def window_data(df, horizon_wx, origin):
    out = df[df["d_num"] < origin + HORIZON].copy()
    inside = out["d_num"] >= origin
    out.loc[inside, WX_COLUMNS] = horizon_wx.loc[out.loc[inside, "d_num"]].to_numpy()
    return out

def sample_ids(df, fraction=0.1, seed=42):
    series = df[["id", "store_id", "dept_id"]].drop_duplicates()
    return series.groupby( ["store_id", "dept_id"], observed=True ).sample(frac=fraction, random_state=seed)["id"]

def prepare(df):
    df = df.copy()
    for col in STATIC_CATS + KNOWN_CATS + ["id"]:
        df[col] = df[col].astype(str).astype("category")
    df["sales"] = df["sales"].astype(np.float32)
    df["snap_TX"] = df["snap_TX"].astype(np.float32)
    return df

def make_datasets(data, origin, weather="no_weather"):
    known_reals = KNOWN_REALS + WEATHER_SETS[weather]
    training = TimeSeriesDataSet(
        data[data["time_index"] < origin - HORIZON],
        time_idx="time_index",
        target="sales",
        group_ids=["id"],
        max_encoder_length=ENCODER_LENGTH,
        min_encoder_length=ENCODER_LENGTH // 2,
        max_prediction_length=HORIZON,
        static_categoricals=STATIC_CATS,
        time_varying_known_categoricals=KNOWN_CATS,
        time_varying_known_reals=known_reals,
        time_varying_unknown_reals=["sales"],
        target_normalizer=GroupNormalizer(groups=["id"], center=False)
    )
    validation = TimeSeriesDataSet.from_dataset(
        training, data[data["time_index"] < origin], predict=True, stop_randomization=True)
    forecast = TimeSeriesDataSet.from_dataset(training, data, predict=True, stop_randomization=True)
    return training, validation, forecast







