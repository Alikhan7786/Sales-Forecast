import pandas as pd

from src.models.arima_model import ARIMAModel
from src.models.prophet_model import ProphetModel
from src.models.xgboost_model import XGBoostModel
from src.models.lstm_model import LSTMModel
from src.utils.metrics import evaluate_model


class ModelSelector:

    def __init__(self):
        self.best_model = None
        self.best_model_name = None

    def select_best_model(self, train_df, test_df, feature_df):

        results = {}

        # ARIMA
        try:
            arima = ARIMAModel().train(train_df["Total"])

            arima_pred = arima.predict(len(test_df))

            results["ARIMA"] = evaluate_model(
                test_df["Total"],
                arima_pred
            )

        except Exception as e:
            print("ARIMA Error:", e)

        # Prophet
        try:
            prophet = ProphetModel().train(
                train_df[["Date", "Total"]]
            )

            prophet_pred = prophet.predict(
                len(test_df)
            )["yhat"]

            results["Prophet"] = evaluate_model(
                test_df["Total"],
                prophet_pred
            )

        except Exception as e:
            print("Prophet Error:", e)

        # XGBoost
        try:
            feature_cols = [
                "lag_1",
                "lag_7",
                "lag_30",
                "rolling_mean_7",
                "rolling_std_7",
                "day_of_week",
                "month",
                "week",
                "year",
                "is_weekend",
                "holiday_flag"
            ]

            train_feat = feature_df.iloc[:-8]
            test_feat = feature_df.iloc[-8:]

            X_train = train_feat[feature_cols]
            y_train = train_feat["Total"]

            X_test = test_feat[feature_cols]
            y_test = test_feat["Total"]

            xgb = XGBoostModel().train(
                X_train,
                y_train
            )

            xgb_pred = xgb.predict(X_test)

            results["XGBoost"] = evaluate_model(
                y_test,
                xgb_pred
            )

        except Exception as e:
            print("XGBoost Error:", e)

        # LSTM
        try:
            lstm = LSTMModel().train(
                train_df["Total"]
            )

            lstm_pred = lstm.predict(
                len(test_df)
            )

            results["LSTM"] = evaluate_model(
                test_df["Total"],
                lstm_pred
            )

        except Exception as e:
            print("LSTM Error:", e)

        metrics_df = pd.DataFrame(results).T

        best_model = metrics_df["RMSE"].idxmin()

        return best_model, metrics_df