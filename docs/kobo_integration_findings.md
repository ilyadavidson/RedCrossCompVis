# Kobo integration test: findings

Tested on 2026-11-22 against `kobo.ifrc.org`, test project "Damage photos - API test"
(form: `forms/damage_photos_api_test.xlsx`, script: `scripts/kobo_integration_test.py`).

| Check | Result |
|---|---|
| Read submissions with API token | Works |
| Download photo attachment | Works (`download_url` + token header) |
| Write results to hidden form fields (bulk edit) | Works, HTTP 200. Values visible when reading the submission again. |
| Set Validation status to "on hold" | Works, HTTP 200 |
| AI fields and Validation status visible in the Kobo data table | Yes |
| `_id` after an edit | **Unchanged** |
| `_uuid` / `meta/instanceID` after an edit | **Changes** on every edit; the old value moves to `meta/deprecatedID` |

## Consequences for the design

- Use **`_id`** as the key to link our predictions and embeddings to a submission, not `_uuid`.
- Writing back creates a new version of the submission. To avoid processing the same submission
  twice (for example if the webhook fires on edits), skip submissions whose `ai_model_version`
  already matches the current model.

## Webhook (REST Service)

- Fires on a new submission within the same second (seen in the REST Service log).
- Does **not** fire on an API edit (bulk edit) or on a Validation status change.
  - Good: writing results back cannot cause an endless loop.
  - Consequence: new labels (reviews) don't trigger anything, so retraining must run on a
    schedule (e.g. nightly), not from the webhook.
- The payload is the full submission as JSON, including `_id` and `_attachments`
  with download URLs.
- The endpoint must be the receiving URL itself. A wrong URL fails silently for the enumerator;
  the failure only shows in the REST Service log (here: HTTP 404).

## Photos

- The original photo is stored at full size. An iPhone photo arrived as **HEIC**,
  5712x4284 px, 2.9 MB.
- Each attachment also has `download_large_url`, `download_medium_url` and `download_small_url`.
  These are **JPEG** thumbnails made by Kobo, with the phone's rotation already applied:
  large = 1280 px long side (212 KB), medium = 640 px, small = 240 px.
- **Use `download_large_url`**: no HEIC handling needed, 14x smaller download, and still far more
  than the 224 px the foundation model uses.
