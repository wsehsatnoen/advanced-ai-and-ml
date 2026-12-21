import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from baseline import seasonal_naive

WINDOWS = {"CV1" : 1830, "CV2" : 1858, "CV3" : 1886, "TEST": 1914}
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
    """Replace this model's rows in the scores file, keep every other model's rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old["model"].isin(new["model"].unique())]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)

if __name__ == "__main__":
    df = pd.read_parquet("data/tx_long.parquet",
                         columns=["id", "item_id", "dept_id", "cat_id", "store_id", "d_num", "sales", "sell_price"])
    sales = df.pivot(index="id", columns="d_num", values="sales")
    price = df.pivot(index="id", columns="d_num", values="sell_price")
    ids = df.drop_duplicates("id").set_index("id")[["item_id", "dept_id", "cat_id", "store_id"]].loc[sales.index]

    rows = []
    for name in ["CV1", "CV2", "CV3"]:  # TEST is scored once, after tuning
        days = range(WINDOWS[name], WINDOWS[name] + 28)
        fc = seasonal_naive(sales, WINDOWS[name])
        rows.append({"model": "seasonal_naive", "window": name,
                     "wrmsse": wrmsse(sales, price, ids, fc, WINDOWS[name]),
                     **score(sales[days], fc, price[days])})
    results = pd.DataFrame(rows)
    print(results.round(3).to_string(index=False))
    save_scores(results)