import pandas as pd


def preprocess_data(df):
    # Remove duplicates
    df = df.drop_duplicates()

    # Sort values
    df = df.sort_values(["State", "Date"])

    # Fill missing values
    df["Total"] = df["Total"].ffill()
    return df