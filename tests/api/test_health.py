from fakes import FakeKobo, fake_services, good_photo
from fastapi.testclient import TestClient

from damage_classifier.api.app import create_app


def test_health():
    with TestClient(create_app(fake_services(FakeKobo(good_photo())))) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
