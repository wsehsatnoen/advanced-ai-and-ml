import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from baseline import WINDOWS

SCORE_TEST = False
LEVELS = [["total"], ["store_id"], ["cat_id"], ["dept_id"], ["store_id", "cat_id"], ["store_id", "dept_id"], ["item_id"], ["item_id", "store_id"]]

def score(actual, forecast, price):
    forecast = forecast.loc[actual.index, actual.columns]
    error = (forecast - actual).to_numpy()
    zero_true = (actual == 0).to_numpy().ravel()
    zero_pred = (forecast < 0.5).to_numpy().ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(zero_true, zero_pred, average="binary")
    return {
        "rmse": np.sqrt(np.mean(error**2)),
        "mae": np.mean(np.abs(error)),
        "units_over": error[error > 0].sum(),
        "units_under": -error[error < 0].sum(),
        "units_misforecast": np.abs(error).sum(),
        "dollar_impact": (np.abs(error) * price.to_numpy()).sum(),
        "accuracy": accuracy_score(zero_true, zero_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

def wrmsse(sales, price, ids, forecast, origin):
    days = range(origin, origin + 28)
    last_28 = range(origin - 28, origin)
    sales = sales.fillna(0)
    history = sales.loc[:, : origin - 1]
    error = forecast.loc[sales.index, days] - sales[days]
    dollar_impact = (sales[last_28] * price[last_28]).sum(axis=1)
    ids = ids.assign(total="all")

    level_scores = []
    for keys in LEVELS:
        groups = [ids[k] for k in keys]
        h = history.groupby(groups, observed=True).sum()
        h = h.where(h.cumsum(axis=1) > 0)  # ignore days before the first sale
        scale = h.diff(axis=1).pow(2).mean(axis=1)
        mse = error.groupby(groups, observed=True).sum().pow(2).mean(axis=1)
        weight = dollar_impact.groupby(groups, observed=True).sum()
        ok = scale > 0
        rmsse = (mse[ok] / scale[ok]) ** 0.5
        level_scores.append((weight[ok] * rmsse).sum() / weight[ok].sum())
    return np.mean(level_scores)


def save_scores(new: pd.DataFrame, path: str = "outputs/scores.csv") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        key = ["model", "window"]
        already_scored = old.set_index(key).index.isin(new.set_index(key).index)
        new = pd.concat([old[~already_scored], new], ignore_index=True)
    new.to_csv(path, index=False)

def load_actuals(path="data/tx_long.parquet"):
    """Real sales, prices and each series' store/dept/cat/item, as wide tables with string ids."""
    df = pd.read_parquet(path,
                         columns=["id", "item_id", "dept_id", "cat_id", "store_id", "d_num", "sales", "sell_price"])
    df["id"] = df["id"].astype(str)
    sales = df.pivot(index="id", columns="d_num", values="sales")
    price = df.pivot(index="id", columns="d_num", values="sell_price")
    ids = df.drop_duplicates("id").set_index("id")[["item_id", "dept_id", "cat_id", "store_id"]].loc[sales.index]
    return sales, price, ids

def score_file(path, sales, price, ids):
    """Score every model and window inside one saved forecast file."""
    forecasts = pd.read_parquet(path)
    rows = []
    for (model, window), part in forecasts.groupby(["model", "window"], observed=True):
        if window == "TEST" and not SCORE_TEST:
            continue  # the test window is scored once, after all tuning
        origin = WINDOWS[window]
        days = range(origin, origin + 28)
        fc = part.pivot(index="id", columns="d_num", values="forecast")
        fc.index = fc.index.astype(str)
        rows.append({"model": model.removesuffix(f"_{window}"), "window": window,
                     "wrmsse": wrmsse(sales, price, ids, fc, origin),
                     **score(sales[days], fc, price[days])})
    return rows

if __name__ == "__main__":
    sales, price, ids = load_actuals()
    rows = []
    for path in sorted(Path("outputs").glob("forecasts_*.parquet")):
        print(f"scoring {path}")
        rows += score_file(path, sales, price, ids)
    results = pd.DataFrame(rows)
    print(results.round(3).to_string(index=False))
    save_scores(results)