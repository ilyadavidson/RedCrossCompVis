from fastapi.testclient import TestClient

from damage_classifier.api.app import create_app


def test_health():
    response = TestClient(create_app()).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
