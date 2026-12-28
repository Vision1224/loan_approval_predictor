from math import isfinite
from numbers import Real
from pathlib import Path

from flask import Flask, jsonify, request
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().with_name("model.pkl")

app = Flask(__name__)
model = joblib.load(MODEL_PATH)
FEATURE_NAMES = list(model.feature_names_in_)


def _error(message):
    return jsonify({"error": message}), 400


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _error("Request body must be a JSON object")

    missing = [feature for feature in FEATURE_NAMES if feature not in data]
    if missing:
        return _error(f"Missing required feature(s): {', '.join(missing)}")

    unexpected = [key for key in data if key not in FEATURE_NAMES]
    if unexpected:
        return _error(f"Unexpected feature(s): {', '.join(unexpected)}")

    for feature in FEATURE_NAMES:
        if not _is_finite_number(data[feature]):
            return _error(f"Feature '{feature}' must be a finite number")

    df = pd.DataFrame([data], columns=FEATURE_NAMES)
    try:
        prediction = model.predict(df)
    except (TypeError, ValueError) as exc:
        return _error(f"Invalid input: {exc}")

    return jsonify({'prediction': prediction.tolist()})
