"""Week 1: check that we can integrate with KoboToolbox (IFRC instance).

Runs against the test project only. For the first submission it:
  1. reads the submissions
  2. downloads the photo
  3. writes dummy AI results back into the hidden form fields
  4. sets the Validation status to "on hold"
  5. reads the submission again to see what changed

Usage:  .venv/bin/python scripts/kobo_integration_test.py
Needs KOBO_URL, KOBO_TOKEN and KOBO_ASSET_UID in .env.
"""

import httpx

from damage_classifier.settings import get_settings

settings = get_settings()

api_url = f"{settings.kobo_url}/api/v2/assets/{settings.kobo_asset_uid}"
auth_header = {"Authorization": f"Token {settings.kobo_token.get_secret_value()}"}
client = httpx.Client(headers=auth_header, timeout=60, follow_redirects=True)

# Dummy results, written to the hidden fields that exist in the test form.
dummy_results = {
    "ai_damage": "needs_review",
    "ai_confidence": "0.55",
    "ai_flag_reason": "low_confidence",
    "ai_model_version": "integration-test",
}


def get_submissions() -> list[dict]:
    response = client.get(f"{api_url}/data/", params={"format": "json"})
    response.raise_for_status()
    return response.json()["results"]


def get_submission(submission_id: int) -> dict:
    response = client.get(f"{api_url}/data/{submission_id}/", params={"format": "json"})
    response.raise_for_status()
    return response.json()


print("1. Read submissions")
submissions = get_submissions()
print(f"   {len(submissions)} submission(s) found")
if not submissions:
    raise SystemExit("   Submit at least one test entry with a photo first.")

before = submissions[0]
submission_id = before["_id"]
print(f"   Using submission _id={submission_id}, _uuid={before['_uuid']}")


print("2. Download photo")
attachments = before.get("_attachments", [])
if not attachments:
    raise SystemExit("   This submission has no attachments.")

photo_url = attachments[0]["download_url"]
photo = client.get(photo_url)
photo.raise_for_status()

photo_path = settings.data_dir / "kobo_test" / f"{submission_id}.jpg"
photo_path.parent.mkdir(parents=True, exist_ok=True)
photo_path.write_bytes(photo.content)
print(f"   OK: {len(photo.content) / 1024:.0f} KB saved to {photo_path}")


print("3. Write results back (bulk edit)")
# Kobo's bulk-edit endpoint expects the body wrapped in a "payload" key.
bulk_edit = {"payload": {"submission_ids": [submission_id], "data": dummy_results}}
response = client.patch(f"{api_url}/data/bulk/", json=bulk_edit)
print(f"   HTTP {response.status_code}: {response.text[:300]}")


print("4. Set Validation status to 'on hold'")
response = client.patch(
    f"{api_url}/data/{submission_id}/validation_status/",
    json={"validation_status.uid": "validation_status_on_hold"},
)
print(f"   HTTP {response.status_code}: {response.text[:300]}")


print("5. Read the submission again")
# If this fails with 404, the edit gave the submission a new _id, and we can't use _id as key.
after = get_submission(submission_id)

for field in dummy_results:
    print(f"   {field}: {after.get(field)!r}")
print(f"   _validation_status: {after.get('_validation_status')}")
print(f"   _uuid unchanged: {after['_uuid'] == before['_uuid']}")
print(f"   instanceID before: {before.get('meta/instanceID')}")
print(f"   instanceID after:  {after.get('meta/instanceID')}")
print(f"   deprecatedID:      {after.get('meta/deprecatedID')}")
