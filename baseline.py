import pandas as pd
import numpy as np

from pathlib import Path

WINDOWS = {"CV1" : 1830, "CV2" : 1858, "CV3" : 1886, "TEST": 1914}
HORIZON = 28

def load_wide() -> pd.DataFrame:
    return pd.read_parquet("./data/tx_long.parquet", columns=["id", "d_num", "sales"]).pivot(index="id", columns="d_num", values="sales")

def seasonal_naive(wide: pd.DataFrame, origin: int, horizon: int=HORIZON) -> pd.DataFrame:
    last_week = wide.loc[:, origin - 7 : origin - 1].fillna(0)
    fc = np.tile(last_week.to_numpy(), horizon // 7)
    return pd.DataFrame(fc, columns=range(origin, origin + horizon), index=wide.index)

def to_long(fc: pd.DataFrame, model: str, window: str) -> pd.DataFrame:
    output = fc.rename_axis(columns="d_num").stack().rename("forecast").reset_index()
    output["model"] = model
    output["window"] = window
    return output

def save_forecast(frames: list[pd.DataFrame], path: str="outputs/forecasts_seasonal_naive.parquet") -> None:
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    pd.concat(frames, ignore_index=True).to_parquet(path, index=False)

if __name__ == "__main__":
    wide = load_wide()
    frames = []
    print(f"wide: {wide.shape[0]:,}, series: {wide.shape[1]:,} days")
    for name, origin in WINDOWS.items():
        fc = seasonal_naive(wide, origin)
        print(f"{name}: {fc.shape[0]:,} days")
        frames.append(to_long(fc, "seasonal_naive", name))
    save_forecast(frames)
    print(fc.head())