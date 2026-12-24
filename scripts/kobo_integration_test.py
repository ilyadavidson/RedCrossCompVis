"""Check that we can work with a Kobo project: read, download, write back, set Validation status.

Use it on a test project only: it writes dummy AI results into the first submission. Useful for
checking a new token (e.g. the service account's) and a new form before pointing the service at it.
  1. read the submissions
  2. download the first submission's photo
  3. write dummy AI results into the hidden form fields
  4. set the Validation status to "on hold"
  5. read the submission again to see what changed

Usage:  .venv/bin/python scripts/kobo_integration_test.py
Needs KOBO_URL, KOBO_TOKEN and KOBO_ASSET_UID in .env. Findings: docs/kobo_integration_findings.md
"""

from damage_classifier.adapters.kobo_client import KoboClient
from damage_classifier.services.scoring import ON_HOLD, find_photo_url
from damage_classifier.settings import get_settings

# Dummy results, written to the hidden fields that must exist in the form.
DUMMY_RESULTS = {
    "ai_damage": "needs_review",
    "ai_confidence": "0.55",
    "ai_flag_reason": "low_confidence",
    "ai_model_version": "integration-test",
}

kobo = KoboClient.from_settings(get_settings())


def read_submission(submission_id: int) -> dict:
    return next(s for s in kobo.get_submissions() if s["_id"] == submission_id)


print("1. Read submissions")
submissions = kobo.get_submissions()
print(f"   {len(submissions)} submission(s) found")
if not submissions:
    raise SystemExit("   Submit at least one test entry with a photo first.")

before = submissions[0]
submission_id = before["_id"]
print(f"   Using submission _id={submission_id}")

print("2. Download the photo")
photo_url = find_photo_url(before)
if photo_url is None:
    raise SystemExit("   This submission has no photo.")
print(f"   OK: {len(kobo.download(photo_url)) / 1024:.0f} KB")

print("3. Write dummy results into the hidden fields")
kobo.write_results(submission_id, DUMMY_RESULTS)
print("   OK")

print("4. Set Validation status to 'on hold'")
kobo.set_validation_status(submission_id, ON_HOLD)
print("   OK")

print("5. Read the submission again")
# Kobo keeps _id on an edit (but gives the submission a new _uuid), so we can find it again.
after = read_submission(submission_id)
for field in DUMMY_RESULTS:
    print(f"   {field}: {after.get(field)!r}")
print(f"   _validation_status: {after.get('_validation_status', {}).get('uid')}")
