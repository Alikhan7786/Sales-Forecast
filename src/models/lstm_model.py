import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler


class LSTMModel:

    def prepare_data(self, data, sequence_length=10):

        scaler = MinMaxScaler()

        scaled_data = scaler.fit_transform(
            data.reshape(-1, 1)
        )

        X = []
        y = []

        for i in range(sequence_length, len(scaled_data)):

            X.append(
                scaled_data[i-sequence_length:i]
            )

            y.append(
                scaled_data[i]
            )

        X = np.array(X)
        y = np.array(y)

        return X, y, scaler

    def train(self, series):

        data = series.values

        X, y, scaler = self.prepare_data(data)

        self.scaler = scaler

        self.model = Sequential()

        self.model.add(
            LSTM(
                64,
                activation="relu",
                input_shape=(X.shape[1], 1)
            )
        )

        self.model.add(Dense(1))

        self.model.compile(
            optimizer="adam",
            loss="mse"
        )

        self.model.fit(
            X,
            y,
            epochs=20,
            batch_size=16,
            verbose=0
        )

        self.last_sequence = X[-1]

        return self

    def predict(self, steps=8):

        predictions = []

        current_seq = self.last_sequence.copy()

        for _ in range(steps):

            pred = self.model.predict(
                current_seq.reshape(
                    1,
                    current_seq.shape[0],
                    1
                ),
                verbose=0
            )

            predictions.append(pred[0][0])

            current_seq = current_seq.flatten()

            current_seq = current_seq[1:]

            current_seq = np.append(
                current_seq,
                pred[0][0]
            )

        predictions = self.scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        )

        return predictions.flatten()