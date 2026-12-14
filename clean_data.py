"""Repair the white wine quality file before modelling.

The file "winequality-white new.csv" was damaged by spreadsheet number formatting:
  * decimals with three or more places lost their decimal point (0.045 became 45)
  * alcohol values were turned into dates and shown as currency (8.8 became 8 August)
  * some densities above 1 were read as month.year dates (1.0004 became 1.2004)

Run:  python clean_data.py     -> writes winequality-white-clean.csv
The original file is never changed.
"""
import datetime as dt
import re

import pandas as pd

RAW_FILE = "winequality-white new.csv"
CLEAN_FILE = "winequality-white-clean.csv"

# Physically sensible ranges, used to check the repaired values.
VALID_RANGES = {
    "volatile acidity": (0.05, 2.0),
    "chlorides": (0.005, 0.5),
    "density": (0.98, 1.05),
    "alcohol": (8.0, 15.0),
}


def repair_alcohol(text):
    currency = re.fullmatch(r"R\$ ([\d.]+),00", text)
    if not currency:
        return float(text)                       # an untouched number such as 10.15
    number = int(currency.group(1).replace(".", ""))
    if 40000 <= number <= 50000:                 # a date serial: day.month is the old value
        date = dt.date(1899, 12, 30) + dt.timedelta(days=number)
        return float(f"{date.day}.{date.month}")
    value = float(number)                        # whole number, or a long decimal such as 953333...
    while value >= 15:
        value /= 10
    return value


def repair_density(text):
    month_year = re.fullmatch(r"1\.20(\d\d)", text)
    if month_year:                               # 1.0004 was read as January 2004, shown as 1.2004
        return 1 + int(month_year.group(1)) / 10000
    value = float(text)
    while value > 1.05:
        value /= 10
    return value


def load_clean():
    raw = pd.read_csv(RAW_FILE, dtype={"alcohol": str, "density": str})
    df = raw.copy()
    df["volatile acidity"] = df["volatile acidity"].where(df["volatile acidity"] <= 2, df["volatile acidity"] / 1000)
    df["chlorides"] = df["chlorides"].where(df["chlorides"] < 1, df["chlorides"] / 1000)
    df["density"] = df["density"].apply(repair_density)
    df["alcohol"] = df["alcohol"].apply(repair_alcohol)
    for column, (low, high) in VALID_RANGES.items():
        assert df[column].between(low, high).all(), f"{column} still has values outside {low}-{high}"
    return raw, df


if __name__ == "__main__":
    raw, df = load_clean()
    df.to_csv(CLEAN_FILE, index=False)
    for column in VALID_RANGES:
        changed = pd.to_numeric(raw[column], errors="coerce") != df[column]
        print(f"{column:18s} repaired {int(changed.sum()):5d}   "
              f"min {df[column].min():.4f}  mean {df[column].mean():.4f}  max {df[column].max():.4f}")
    print(f"rows: {len(df)}, exact duplicate rows: {int(df.duplicated().sum())}")
