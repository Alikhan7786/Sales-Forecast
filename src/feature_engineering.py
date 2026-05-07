import pandas as pd
import numpy as np


def create_features(df):
    df = df.copy()

    # Lag Features
    df["lag_1"] = df.groupby("State")["Total"].shift(1)
    df["lag_7"] = df.groupby("State")["Total"].shift(7)
    df["lag_30"] = df.groupby("State")["Total"].shift(30)

    # Rolling Mean
    df["rolling_mean_7"] = (
        df.groupby("State")["Total"]
        .transform(lambda x: x.shift(1).rolling(7).mean())
    )

    # Rolling STD
    df["rolling_std_7"] = (
        df.groupby("State")["Total"]
        .transform(lambda x: x.shift(1).rolling(7).std())
    )

    # Date Features
    df["day_of_week"] = df["Date"].dt.dayofweek
    df["month"] = df["Date"].dt.month
    df["week"] = df["Date"].dt.isocalendar().week.astype(int)
    df["year"] = df["Date"].dt.year

    # Weekend flag
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    # Holiday Flag (simple example)
    holiday_months = [11, 12]
    df["holiday_flag"] = df["month"].isin(holiday_months).astype(int)

    df = df.dropna()

    return df