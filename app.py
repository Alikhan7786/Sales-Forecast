from flask import Flask, jsonify, request

from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.models.arima_model import ARIMAModel


app = Flask(__name__)


@app.route("/")
def home():

    return jsonify({
        "message": "Sales Forecasting API Running"
    })


@app.route("/forecast", methods=["GET"])
def forecast():

    state = request.args.get("state")

    if not state:

        return jsonify({
            "error": "Please provide state name"
        })

    df = load_data()

    df = preprocess_data(df)

    state_df = df[df["State"] == state]

    if len(state_df) == 0:

        return jsonify({
            "error": "State not found"
        })

    state_df = state_df.sort_values("Date")

    model = ARIMAModel().train(
        state_df["Total"]
    )

    predictions = model.predict(8)

    result = {
        "state": state,
        "forecast_next_8_weeks": predictions.tolist()
    }

    return jsonify(result)


if __name__ == "__main__":

    app.run(debug=True)