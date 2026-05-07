from xgboost import XGBRegressor


class XGBoostModel:

    def train(self, X_train, y_train):
        self.model = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            objective="reg:squarederror"
        )

        self.model.fit(X_train, y_train)

        return self

    def predict(self, X_test):
        return self.model.predict(X_test)