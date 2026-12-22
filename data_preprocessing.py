import pandas as pd
import numpy as np

ID_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "store_id"]
EVENT_COLUMNS = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]
CALENDAR_COLUMNS = ["d", "date", "wm_yr_wk", "wday", "month", "year", *EVENT_COLUMNS, "snap_TX"]

def load_texas_sales(path: str) -> pd.DataFrame:

    # Step one: set up our panda!
    header = pd.read_csv(path, nrows=0).columns
    day_col = [c for c in header if c.startswith("d_")]

    # Now load in the data.
    wide_panda = pd.read_csv(path, dtype={c: np.int16 for c in day_col})
    wide_panda = wide_panda[wide_panda["state_id"] == "TX"]
    wide_panda.drop(columns="state_id", inplace=True)
    wide_panda[ID_COLUMNS] = wide_panda[ID_COLUMNS].astype("category")

    # Now convert to a long table using the melt function. Instead of typing everything out, we use the lists above.
    long_panda = wide_panda.melt(id_vars=ID_COLUMNS, value_vars=day_col, var_name="d", value_name="sales")
    long_panda["d_num"] = long_panda["d"].str.slice(2).astype(np.int16)
    long_panda["sales"] = long_panda["sales"].astype(np.int16)
    return long_panda

def add_calendar(dataframe: pd.DataFrame, path: str) -> pd.DataFrame:

    # Step one: get the calendar panda then merge.
    cal_panda = pd.read_csv(path, usecols=CALENDAR_COLUMNS, parse_dates=["date"])
    comb = dataframe.merge(cal_panda, on="d", how="left", validate="many_to_one")
    return comb.drop(columns="d")

def add_prices(dataframe: pd.DataFrame, path: str) -> pd.DataFrame:

    # First read the csv
    prices_panda = pd.read_csv(path, dtype={"sell_price": np.float32})

    # Then filter for just texas stores
    prices_panda = prices_panda[prices_panda["store_id"].str.startswith("TX")]

    # Then make the store and item columns categorial
    for col in ["store_id", "item_id"]:
        prices_panda[col] = pd.Categorical(prices_panda[col], categories=dataframe[col].cat.categories)

    # Join with passed DataFrame and return it.
    output = dataframe.merge(prices_panda, on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="many_to_one")
    return output

def clean(dataframe: pd.DataFrame) -> pd.DataFrame:

    dataframe["sell_price"] = dataframe["sell_price"].fillna(0)
    dataframe[EVENT_COLUMNS] = dataframe[EVENT_COLUMNS].fillna("none")

def add_weather(dataframe: pd.DataFrame, path: str) -> pd.DataFrame:

    weather_panda = pd.read_csv(path, parse_dates=["date"])
    columns_keep = ["date"] + [col for col in weather_panda.columns if col.startswith(("wx_", "fc7_"))]
    weather_panda = weather_panda[columns_keep]
    weather_panda[columns_keep[1:]] = weather_panda[columns_keep[1:]].astype(np.float32)
    output = dataframe.merge(weather_panda, on="date", how="left", validate="many_to_one")
    return output

def downcast(dataframe: pd.DataFrame) -> pd.DataFrame:
    dataframe[EVENT_COLUMNS] = dataframe[EVENT_COLUMNS].astype("category")
    dataframe[["wday", "month"]] = dataframe[["wday", "month"]].astype(np.int8)
    dataframe[["year", "wm_yr_wk"]] = dataframe[["year", "wm_yr_wk"]].astype(np.int16)  # wm_yr_wk tops out at 11621
    dataframe["snap_TX"] = dataframe["snap_TX"].astype(np.int8)
    dataframe["date"] = dataframe["date"].astype("date32[pyarrow]")
    for col in ID_COLUMNS:
        dataframe[col] = dataframe[col].cat.remove_unused_categories()
    return dataframe

if __name__ == "__main__":
    print("Loading Texas Sales Data")
    sales_dataframe = load_texas_sales("m5_cache/sales_train_evaluation.csv")
    print("Loading Texas Calendar Data")
    calendar_dataframe = add_calendar(sales_dataframe, "m5_cache/calendar.csv")
    print("Loading Texas Prices Data")
    prices_dataframe = add_prices(calendar_dataframe, "m5_cache/sell_prices.csv")
    print("Cleaning Texas Data")
    clean(prices_dataframe)
    print("Loading Texas Weather Data")
    weather_dataframe = add_weather(prices_dataframe, "weather_cache/texas_weather_train.csv")
    print("Downcasting Texas Data")
    weather_dataframe = downcast(weather_dataframe)
    print("Saving Texas Data")
    weather_dataframe.to_parquet("data/tx_long.parquet", engine="pyarrow", index=False, compression="zstd")
