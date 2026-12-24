"""Talks to the KoboToolbox API. Behaviour verified in docs/kobo_integration_findings.md."""

import httpx

from damage_classifier.settings import Settings


class KoboClient:
    @classmethod
    def from_settings(cls, settings: Settings) -> "KoboClient":
        token = settings.kobo_token.get_secret_value()
        return cls(settings.kobo_url, token, settings.kobo_asset_uid)

    def __init__(self, url: str, token: str, asset_uid: str):
        self.data_url = f"{url}/api/v2/assets/{asset_uid}/data"
        self.http = httpx.Client(
            headers={"Authorization": f"Token {token}"},
            timeout=60,
            follow_redirects=True,
        )

    def get_submissions(self) -> list[dict]:
        """All submissions of the project. Kobo returns them in pages; follow "next" to the end."""
        submissions = []
        url = f"{self.data_url}/?format=json"
        while url:
            response = self.http.get(url)
            response.raise_for_status()
            page = response.json()
            submissions += page["results"]
            url = page["next"]
        return submissions

    def download(self, url: str) -> bytes:
        response = self.http.get(url)
        response.raise_for_status()
        return response.content

    def write_results(self, submission_id: int, fields: dict[str, str]) -> None:
        # The bulk-edit endpoint expects the body wrapped in "payload". The fields must exist
        # in the form (as hidden questions) to show up in the Kobo data table.
        body = {"payload": {"submission_ids": [submission_id], "data": fields}}
        response = self.http.patch(f"{self.data_url}/bulk/", json=body)
        response.raise_for_status()

    def set_validation_status(self, submission_id: int, status: str) -> None:
        body = {"validation_status.uid": status}
        response = self.http.patch(f"{self.data_url}/{submission_id}/validation_status/", json=body)
        response.raise_for_status()
