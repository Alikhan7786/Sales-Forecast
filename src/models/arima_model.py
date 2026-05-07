from statsmodels.tsa.statespace.sarimax import SARIMAX


class ARIMAModel:

    def train(self, train_series):
        self.model = SARIMAX(
            train_series,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False)

        return self

    def predict(self, steps):
        forecast = self.model.forecast(steps=steps)
        return forecast