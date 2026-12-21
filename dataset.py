import pandas as pd
import numpy as np

WX_COLUMNS = ["wx_tmax_anom", "wx_tmin_anom", "wx_rain", "wx_freeze", "wx_heat", "fc7_tmax_anom", "fc7_rain", "fc7_freeze", "fc7_heat"]
HORIZON = 28

def load_data() -> pd.DataFrame:
    path = "./data/tx_long.parquet"
    df = pd.read_parquet(path)
    df["time_index"] = df["d_num"].astype(int)
    return df

def load_horizon_weather() -> pd.DataFrame:
    path = "./weather_cache/tx_weather_horizon.csv"
    horizon = pd.read_csv(path)
    horizon["d_num"] = horizon["d_num"].str[2:].astype(int)
    return horizon.set_index("d_num")[WX_COLUMNS].astype(np.float32)

def window_data(df, horizon_wx, origin):
    out = df[df["d_num"] < origin + HORIZON].copy()
    inside = out["d_num"] >= origin
    out.loc[inside, WX_COLUMNS] = horizon_wx.loc[out.loc[inside, "d_num"]].to_numpy()
    return out

