from fakes import FakeKobo, fake_services, good_photo, submission
from fastapi.testclient import TestClient

from damage_classifier.api.app import create_app


def client_with(kobo: FakeKobo) -> TestClient:
    # "with" runs the app's startup, which installs the fake services.
    return TestClient(create_app(fake_services(kobo)))


def test_webhook_scores_the_submission_and_writes_back():
    kobo = FakeKobo(good_photo())
    with client_with(kobo) as client:
        response = client.post("/webhook/kobo", json=submission(7), headers={"X-API-Key": "secret"})

    assert response.status_code == 202
    assert response.json() == {"status": "accepted", "submission_id": 7}
    # The test client runs background tasks before returning, so the result is already written.
    assert kobo.written[7]["ai_damage"] == "damaged"


def test_webhook_refuses_a_wrong_api_key():
    kobo = FakeKobo(good_photo())
    with client_with(kobo) as client:
        response = client.post("/webhook/kobo", json=submission(7), headers={"X-API-Key": "wrong"})

    assert response.status_code == 401
    assert kobo.written == {}


def test_webhook_refuses_a_submission_without_id():
    kobo = FakeKobo(good_photo())
    with client_with(kobo) as client:
        response = client.post("/webhook/kobo", json={}, headers={"X-API-Key": "secret"})

    assert response.status_code == 422
