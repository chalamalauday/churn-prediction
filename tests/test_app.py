import pytest

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_index(client):
    response = client.get("/")
    assert response.status_code == 200


def test_api_rejects_missing_json(client):
    response = client.post("/api/predict", json={})
    assert response.status_code == 400


def test_health_endpoint_has_valid_shape(client):
    response = client.get("/health")
    assert response.status_code in {200, 503}
    assert "status" in response.get_json()
