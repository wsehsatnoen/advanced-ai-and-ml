# Run from the project folder with: streamlit run dashboard.py
from pathlib import Path

import pandas as pd
import streamlit as st

START = 1886   # first forecast day (CV3)
END = 1913     # last forecast day
DEEPAR_FILE = Path("data/forecasts_deepar.parquet")


@st.cache_data
def load_sales():
    columns = ["id", "item_id", "store_id", "d_num", "sales"]
    days = [("d_num", ">=", START - 90), ("d_num", "<=", END)]
    df = pd.read_parquet("data/tx_long.parquet", columns=columns, filters=days)
    for col in ["id", "item_id", "store_id"]:
        df[col] = df[col].astype(str)
    return df.sort_values(["id", "d_num"])


@st.cache_data
def load_forecast(path):
    df = pd.read_parquet(path)
    df = df[df["window"] == "CV3"]
    df["id"] = df["id"].astype(str)
    return df


sales = load_sales()

st.title("Texas 28-Day Sales Forecast")

store = st.selectbox("Store", sorted(sales["store_id"].unique()))
item = st.selectbox("Item", sorted(sales["item_id"].unique()))

picked = sales[(sales["store_id"] == store) & (sales["item_id"] == item)]
item_id = picked["id"].iloc[0]
actual = picked.set_index("d_num")["sales"]

# Seasonal naive: repeat the last week before the forecast 4 times
last_week = actual.loc[START - 7 : START - 1]
naive = pd.Series(list(last_week) * 4, index=range(START, END + 1))

lines = {"Actual": actual, "Seasonal naive": naive}

if DEEPAR_FILE.exists():
    deepar = load_forecast(DEEPAR_FILE)
    lines["DeepAR"] = deepar[deepar["id"] == item_id].set_index("d_num")["forecast"]
    st.metric("DeepAR: units expected over 28 days", round(lines["DeepAR"].sum()))
else:
    st.warning(f"DeepAR forecast not found. Copy it from the PC to {DEEPAR_FILE}")

st.line_chart(pd.DataFrame(lines), x_label="Day", y_label="Units sold")