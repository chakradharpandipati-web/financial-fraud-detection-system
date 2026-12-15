
from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import os

app = Flask(__name__)

BASE = "/content/drive/MyDrive/Financial_Fraud_Detection"
MODELS = BASE + "/models"

# Load trained models
credit_model = joblib.load(
    MODELS + "/best_credit_model.pkl"
)

upi_model = joblib.load(
    MODELS + "/best_upi_model.pkl"
)

# Load preprocessing objects
credit_scaler = joblib.load(
    MODELS + "/credit_scaler.pkl"
)

upi_preprocessor = joblib.load(
    MODELS + "/upi_preprocessor.pkl"
)

# Credit card feature order
credit_features = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)

upi_features = [
    "amount",
    "hour",
    "transactions_24h",
    "new_device",
    "location_mismatch",
    "payment_method",
    "status"
]


# Website homepage
@app.route("/")
def home():
    return render_template("index.html")


# Credit card prediction
@app.route("/predict/credit-card", methods=["POST"])
def credit_prediction():

    try:
        data = request.get_json()

        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON data"}), 400

        missing = [
            col for col in credit_features
            if col not in data
        ]

        if missing:
            return jsonify({
                "error": "Missing features",
                "missing": missing
            }), 400

        transaction = pd.DataFrame(
            [[float(data[col]) for col in credit_features]],
            columns=credit_features
        )

        transaction[["Time", "Amount"]] = (
            credit_scaler.transform(
                transaction[["Time", "Amount"]]
            )
        )

        prediction = int(
            credit_model.predict(transaction)[0]
        )

        probability = float(
            credit_model.predict_proba(transaction)[0][1]
        )

        return jsonify({
            "prediction": prediction,
            "result": (
                "Potentially Fraudulent"
                if prediction == 1 else "Legitimate"
            ),
            "fraud_probability": round(probability * 100, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


# UPI prediction
@app.route("/predict/upi", methods=["POST"])
def upi_prediction():

    try:
        data = request.get_json()

        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON data"}), 400

        missing = [
            col for col in upi_features
            if col not in data
        ]

        if missing:
            return jsonify({
                "error": "Missing features",
                "missing": missing
            }), 400

        transaction = pd.DataFrame([
            {
                "amount": float(data["amount"]),
                "hour": float(data["hour"]),
                "transactions_24h": float(data["transactions_24h"]),
                "new_device": float(data["new_device"]),
                "location_mismatch": float(data["location_mismatch"]),
                "payment_method": data["payment_method"],
                "status": data["status"]
            }
        ])

        processed = upi_preprocessor.transform(transaction)

        prediction = int(
            upi_model.predict(processed)[0]
        )

        probability = float(
            upi_model.predict_proba(processed)[0][1]
        )

        return jsonify({
            "prediction": prediction,
            "result": (
                "Potentially Fraudulent"
                if prediction == 1 else "Legitimate"
            ),
            "fraud_probability": round(probability * 100, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
