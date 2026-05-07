from prophet import Prophet
import pandas as pd


class ProphetModel:

    def train(self, df):
        prophet_df = df.rename(columns={
            "Date": "ds",
            "Total": "y"
        })

        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False
        )

        self.model.fit(prophet_df)

        return self

    def predict(self, periods):
        future = self.model.make_future_dataframe(periods=periods, freq="W")

        forecast = self.model.predict(future)

        return forecast[["ds", "yhat"]].tail(periods)