import pandas as pd
from config import DATA_PATH


def load_data():
    df = pd.read_excel(DATA_PATH)

    df["Date"] = pd.to_datetime(df["Date"])

    return df