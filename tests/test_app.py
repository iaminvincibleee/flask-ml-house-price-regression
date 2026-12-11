from src.app import app
from src.model import FEATURE_COUNT


def test_health_and_metrics():
    client = app.test_client()
    assert client.get("/health").json["status"] == "ok"
    assert client.get("/metrics").json["mae"] >= 0


def test_prediction_and_validation():
    client = app.test_client()
    response = client.post("/predict", json={"features": [0.0] * FEATURE_COUNT})
    assert response.status_code == 200
    assert isinstance(response.json["predicted_price_index"], float)
    assert client.post("/predict", json={"features": [1]}).status_code == 400
