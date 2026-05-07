import joblib
import os

from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.feature_engineering import create_features
from src.model_selector import ModelSelector


os.makedirs("models/saved_models", exist_ok=True)
os.makedirs("models/metrics", exist_ok=True)


print("Loading data...")

df = load_data()

print("Preprocessing data...")

df = preprocess_data(df)

states = df["State"].unique()

all_results = []


for state in states:

    print(f"Training for state: {state}")

    state_df = df[df["State"] == state].copy()

    state_df = state_df.sort_values("Date")

    feature_df = create_features(state_df)

    train_df = state_df.iloc[:-8]
    test_df = state_df.iloc[-8:]

    selector = ModelSelector()

    best_model, metrics_df = selector.select_best_model(
        train_df,
        test_df,
        feature_df
    )

    print(metrics_df)

    result = {
        "State": state,
        "Best_Model": best_model,
        "RMSE": metrics_df.loc[best_model]["RMSE"]
    }

    all_results.append(result)

results_df = __import__("pandas").DataFrame(all_results)

results_df.to_csv("models/metrics/model_results.csv", index=False)
print(results_df)