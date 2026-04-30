"""
Preprocessing pipeline for Superstore sales dataset.
Aggregates transactions into daily time series per category.
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent
RAW_FILE = DATA_DIR.parent / "train (2).csv"
OUT_FILE = DATA_DIR / "daily_sales.csv"
WEEKLY_FILE = DATA_DIR / "weekly_sales.csv"


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    df = df.dropna(subset=["Sales", "Order Date", "Category"])
    return df


def make_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to daily sales per category; fill gaps with 0."""
    daily = (
        df.groupby(["Order Date", "Category"])["Sales"]
        .sum()
        .reset_index()
        .rename(columns={"Order Date": "date", "Category": "category", "Sales": "sales"})
    )
    # Build full date × category grid
    all_dates = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    all_cats = daily["category"].unique()
    grid = pd.MultiIndex.from_product([all_dates, all_cats], names=["date", "category"])
    daily = daily.set_index(["date", "category"]).reindex(grid, fill_value=0).reset_index()
    daily = daily.sort_values(["category", "date"]).reset_index(drop=True)
    return daily


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year"] = df["date"].dt.year
    df["dayofyear"] = df["date"].dt.dayofyear
    # Rolling statistics (per category)
    for cat, grp in df.groupby("category"):
        idx = grp.index
        df.loc[idx, "rolling_7"] = grp["sales"].rolling(7, min_periods=1).mean().values
        df.loc[idx, "rolling_30"] = grp["sales"].rolling(30, min_periods=1).mean().values
        df.loc[idx, "lag_7"] = grp["sales"].shift(7).fillna(0).values
        df.loc[idx, "lag_14"] = grp["sales"].shift(14).fillna(0).values
        df.loc[idx, "lag_30"] = grp["sales"].shift(30).fillna(0).values
    return df


def make_weekly_series(df_daily: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily series to weekly (Monday-based)."""
    df = df_daily.copy()
    df["week"] = df["date"].dt.to_period("W").apply(lambda r: r.start_time)
    weekly = (
        df.groupby(["week", "category"])["sales"]
        .sum()
        .reset_index()
        .rename(columns={"week": "date"})
    )
    for cat, grp in weekly.groupby("category"):
        idx = grp.index
        weekly.loc[idx, "rolling_4w"] = grp["sales"].rolling(4, min_periods=1).mean().values
        weekly.loc[idx, "lag_1w"] = grp["sales"].shift(1).fillna(0).values
        weekly.loc[idx, "lag_4w"] = grp["sales"].shift(4).fillna(0).values
    weekly["month"] = weekly["date"].dt.month
    weekly["quarter"] = weekly["date"].dt.quarter
    return weekly.sort_values(["category", "date"]).reset_index(drop=True)


if __name__ == "__main__":
    df_raw = load_and_clean(RAW_FILE)
    df_daily = make_daily_series(df_raw)
    df_feat = add_features(df_daily)
    df_feat.to_csv(OUT_FILE, index=False)
    print(f"Saved {len(df_feat)} rows → {OUT_FILE}")
    print(df_feat.groupby("category")["sales"].describe().round(2))

    df_weekly = make_weekly_series(df_daily)
    df_weekly.to_csv(WEEKLY_FILE, index=False)
    print(f"\nSaved {len(df_weekly)} rows → {WEEKLY_FILE}")
    print(df_weekly.groupby("category")["sales"].describe().round(2))
