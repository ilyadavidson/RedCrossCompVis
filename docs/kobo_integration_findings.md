# Kobo integration test: findings

Tested on 2026-11-22 against `kobo.ifrc.org`, test project "Damage photos - API test"
(form: `forms/damage_photos_api_test.xlsx`, script: `scripts/kobo_integration_test.py`).

| Check | Result |
|---|---|
| Read submissions with API token | Works |
| Download photo attachment | Works (`download_url` + token header) |
| Write results to hidden form fields (bulk edit) | Works, HTTP 200. Values visible when reading the submission again. |
| Set Validation status to "on hold" | Works, HTTP 200 |
| `_id` after an edit | **Unchanged** |
| `_uuid` / `meta/instanceID` after an edit | **Changes** on every edit; the old value moves to `meta/deprecatedID` |

## Consequences for the design

- Use **`_id`** as the key to link our predictions and embeddings to a submission, not `_uuid`.
- Writing back creates a new version of the submission. To avoid processing the same submission
  twice (for example if the webhook fires on edits), skip submissions whose `ai_model_version`
  already matches the current model.

## Still to check

- Does the REST Service (webhook) fire on edits and Validation changes, or only on new submissions?
- Are edits visible in the data table and exports, and is there an edit history?
- Photo size: the test photo downloaded at 800x534 px. Check whether Kobo/Enketo downscales photos.
