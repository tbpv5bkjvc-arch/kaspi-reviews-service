from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "model_path" in data


def test_predict_valid_payload():
    payload = {
        "category_slug": "Tires",
        "brand": "Нижнекамскшина",
        "min_price": 53750.0,
        "price_ratio_to_cat": 1.2,
        "rating": 4.8,
        "reviews_count": 17,
        "reviews_gain_prev_7d": 2,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "predicted_reviews_gain_7d" in data
        assert data["predicted_reviews_gain_7d"] >= 0.0


def test_predict_invalid_payload_returns_422():
    bad_payload = {
        "category_slug": "Tires",
        "min_price": -100,
        "rating": 9.5,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=bad_payload)
        assert response.status_code == 422
