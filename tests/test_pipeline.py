import pickle
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import serve
from train import build_pipeline, prepare_data, read_s3_csv, save_pipeline


def test_read_and_prepare_data():
    body = BytesIO(b'beds,price\n1,"$80,50"\n2,invalid\n3,120\n')
    s3 = Mock()
    s3.get_object.return_value = {"Body": body}

    data = read_s3_csv(s3, "bucket", "listings.csv")
    X, y = prepare_data(data)

    s3.get_object.assert_called_once_with(Bucket="bucket", Key="listings.csv")
    assert body.closed
    assert X.to_dict("list") == {"beds": [1, 3]}
    assert y.tolist() == [80.5, 120.0]


@pytest.fixture
def model():
    X = pd.DataFrame({
        "accommodates": [1, 2, 3, np.nan],
        "room_type": ["Private", "Entire", "Entire", "Private"],
    })
    pipeline = build_pipeline(["accommodates"], ["room_type"], random_state=42)
    pipeline.set_params(regressor__n_estimators=5, regressor__n_jobs=1)
    return pipeline.fit(X, [50, 100, 150, 70])


def test_transforms_and_predictions(model):
    X = pd.DataFrame({"accommodates": [np.nan, 3], "room_type": ["New", "Entire"]})

    transformed = model.named_steps["preprocessor"].transform(X)
    np.testing.assert_allclose(transformed, [[0, 0, 0], [np.sqrt(2), 1, 0]])
    predictions = model.predict(X)
    assert len(predictions) == len(X)
    assert np.isfinite(predictions).all()


def test_save_and_load(model, tmp_path):
    X = pd.DataFrame({"accommodates": [1, 3], "room_type": ["Private", "Entire"]})
    path = tmp_path / "model.pkl"
    save_pipeline(model, path)

    with path.open("rb") as file:
        loaded = pickle.load(file)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


def test_predict(model, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    save_pipeline(model, path)
    monkeypatch.setattr(serve, "MODEL_PATH", path)
    listing = {
        "listing_id": 1,
        "snapshot_date": "2026-09-17",
        "latitude": 51.51,
        "longitude": -0.19,
        "accommodates": 2,
        "minimum_nights": 4,
        "neighbourhood_cleansed": "Kensington and Chelsea",
        "property_type": "Apartment",
        "room_type": "Entire",
    }
    expected = model.predict(pd.DataFrame([listing]))[0]

    with TestClient(serve.app) as client:
        response = client.post("/predict", json=listing)

    assert response.status_code == 200
    assert response.json() == {"price": round(expected, 2)}
