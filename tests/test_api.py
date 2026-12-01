from fastapi.testclient import TestClient

from api.app import app
import api.app as api_module

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert "GraphShield AI" in response.json()["message"]


def test_health_reports_model_state():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert isinstance(response.json()["model_available"], bool)


def test_predict_validates_required_fields():
    response = client.post("/predict", json={"type": "TRANSFER"})
    assert response.status_code == 422


def test_predict_uses_prediction_service(monkeypatch):
    expected = {
        "prediction": 0,
        "fraud_probability": 0.12,
        "risk_level": "Low",
    }
    monkeypatch.setattr(api_module, "load_model", lambda: object())
    monkeypatch.setattr(api_module, "predict_transaction", lambda payload, model=None: expected)
    payload = {
        "type": "TRANSFER",
        "amount": 1000,
        "oldbalanceOrg": 5000,
        "newbalanceOrig": 4000,
        "oldbalanceDest": 0,
        "newbalanceDest": 1000,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json() == expected
