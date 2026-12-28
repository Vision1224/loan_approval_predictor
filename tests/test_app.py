import csv
import json
from pathlib import Path

import joblib
import pytest

import app as app_module

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATASET = ROOT / "sample_dataset.csv"
FEATURES = list(app_module.model.feature_names_in_)


def load_sample_rows():
    with SAMPLE_DATASET.open(newline="") as handle:
        return list(csv.DictReader(handle))


def build_payload(row, features=FEATURES):
    return {feature: int(row[feature]) for feature in features}


def test_app_loads_committed_model():
    assert app_module.MODEL_PATH == ROOT / "model.pkl"
    assert app_module.MODEL_PATH.is_file()

    loaded = joblib.load(app_module.MODEL_PATH)
    assert app_module.model is not None
    assert type(app_module.model) is type(loaded)
    assert list(app_module.model.feature_names_in_) == list(loaded.feature_names_in_)
    assert list(app_module.model.feature_names_in_) == [
        "income",
        "credit_score",
        "loan_amount",
    ]
    assert FEATURES == [column for column in load_sample_rows()[0] if column != "approved"]


def test_valid_sample_requests_return_prediction_list(client):
    rows = load_sample_rows()
    assert rows

    for row in rows:
        payload = build_payload(row)
        response = client.post("/predict", json=payload)

        assert response.status_code == 200
        body = response.get_json()
        assert list(body.keys()) == ["prediction"]
        assert isinstance(body["prediction"], list)
        assert len(body["prediction"]) == 1
        assert body["prediction"][0] in app_module.model.classes_.tolist()


def test_prediction_matches_loaded_model(client):
    payload = build_payload(load_sample_rows()[0])
    expected = app_module.model.predict(
        app_module.pd.DataFrame([payload], columns=FEATURES)
    ).tolist()

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.get_json()["prediction"] == expected


def test_same_input_gives_same_answer(client):
    payload = build_payload(load_sample_rows()[0])

    first = client.post("/predict", json=payload)
    second = client.post("/predict", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.get_json() == second.get_json()


@pytest.mark.parametrize("missing_feature", FEATURES)
def test_missing_feature_returns_400_json_error(client, missing_feature):
    payload = build_payload(load_sample_rows()[0])
    del payload[missing_feature]

    response = client.post("/predict", json=payload)

    assert response.status_code == 400
    assert response.is_json
    body = response.get_json()
    assert "error" in body
    assert missing_feature in body["error"]


def test_empty_object_returns_400_json_error(client):
    response = client.post("/predict", json={})

    assert response.status_code == 400
    assert response.is_json
    assert "error" in response.get_json()


def test_malformed_json_returns_400_json_error(client):
    response = client.post(
        "/predict",
        data='{"income": 50000,',
        content_type="application/json",
    )

    assert response.status_code == 400
    assert response.is_json
    assert "error" in response.get_json()


def test_non_json_content_type_returns_400_json_error(client):
    response = client.post(
        "/predict",
        data=json.dumps(build_payload(load_sample_rows()[0])),
        content_type="text/plain",
    )

    assert response.status_code == 400
    assert response.is_json
    assert "error" in response.get_json()


def test_missing_body_returns_400_json_error(client):
    response = client.post("/predict")

    assert response.status_code == 400
    assert response.is_json
    assert "error" in response.get_json()


@pytest.mark.parametrize("payload", [[1, 2, 3], "income", None, 42])
def test_non_object_json_returns_400_json_error(client, payload):
    response = client.post("/predict", json=payload)

    assert response.status_code == 400
    assert response.is_json
    assert "error" in response.get_json()


@pytest.mark.parametrize("bad_value", ["50000", None, True, [50000], float("nan")])
def test_non_numeric_feature_value_returns_400_json_error(client, bad_value):
    payload = build_payload(load_sample_rows()[0])
    payload["income"] = bad_value

    if isinstance(bad_value, float) and bad_value != bad_value:
        response = client.post(
            "/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
    else:
        response = client.post("/predict", json=payload)

    assert response.status_code == 400
    assert response.is_json
    body = response.get_json()
    assert "error" in body
    assert "income" in body["error"]


def test_unexpected_feature_returns_400_json_error(client):
    payload = build_payload(load_sample_rows()[0])
    payload["approved"] = 1

    response = client.post("/predict", json=payload)

    assert response.status_code == 400
    assert response.is_json
    body = response.get_json()
    assert "error" in body
    assert "approved" in body["error"]
