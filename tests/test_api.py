import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from src import api  # noqa: E402

VALID = {
    "step": 10,
    "type": "TRANSFER",
    "amount": 5000.0,
    "oldbalanceOrg": 5000.0,
    "oldbalanceDest": 0.0,
}


@pytest.fixture
def client(use_trained_models):
    api._artifacts.cache_clear()
    yield TestClient(api.app)
    api._artifacts.cache_clear()


def test_root_redirects_to_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/docs"


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert 0 <= body["threshold"] <= 1


def test_predict_batch(client):
    response = client.post("/predict", json=[VALID, {**VALID, "type": "PAYMENT"}])
    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 2
    assert all(0 <= r["fraud_probability"] <= 1 for r in rows)
    assert all(isinstance(r["is_fraud"], bool) for r in rows)


def test_rejects_invalid_input(client):
    assert client.post("/predict", json=[{**VALID, "type": "GIFT"}]).status_code == 422
    assert client.post("/predict", json=[{**VALID, "amount": -5}]).status_code == 422
    assert client.post("/predict", json=[]).status_code == 422


def test_api_key_is_enforced_when_configured(client, monkeypatch):
    monkeypatch.setenv("FRAUD_API_KEY", "s3cret")
    assert client.get("/health").json()["auth_required"] is True  # health stays open
    assert client.post("/predict", json=[VALID]).status_code == 401
    assert client.post("/predict", json=[VALID], headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/predict", json=[VALID], headers={"X-API-Key": "s3cret"}).status_code == 200


def test_api_is_open_without_a_configured_key(client, monkeypatch):
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)
    assert client.get("/health").json()["auth_required"] is False
    assert client.post("/predict", json=[VALID]).status_code == 200


def test_missing_model_returns_503(tmp_path, monkeypatch):
    import src.config as cfg

    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path)
    api._artifacts.cache_clear()
    try:
        assert TestClient(api.app).post("/predict", json=[VALID]).status_code == 503
    finally:
        api._artifacts.cache_clear()