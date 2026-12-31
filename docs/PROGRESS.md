# Progress log

Shared memory between work sessions and laptops. **Claude: read this at the start of every
session, and add an entry at the end** (newest at the bottom of the log). Keep entries short:
what was done, what was decided and why, what is open.

## Project in one paragraph

Volunteer feasibility prototype for the Malagasy Red Cross (~5 h/week, no deadline). Classify
household damage photos collected in KoboToolbox (`kobo.ifrc.org`), give a calibrated confidence
score, write it back into Kobo, and send uncertain cases to a person (Validation "On Hold").
Not a production system: the results feed a go/no-go decision on further investment.
Damage labels feed aid (grant) decisions, so a wrong "not damaged" is the worst error.
Full proposal: `docs/proposal.pdf`.

## Key decisions

| Decision | Why |
|---|---|
| Frozen foundation model + calibrated logistic regression (no fine-tuning, no LLM) | Cheap, retrains in seconds, reliable confidence scores; LLM descriptions add cost without helping the decision |
| Thresholds: >= 0.8 damaged (automatic), <= 0.2 likely not damaged, in between needs review | Starting point; final values to be chosen from the Madagascar test curve |
| Only "damaged" is automatic; everything else is set to On Hold | A wrong "not damaged" can deny someone aid |
| Kobo `_id` is the key, not `_uuid` | `_uuid` changes on every edit |
| Use Kobo's `download_large_url` (1280 px JPEG) | No HEIC handling, 14x smaller than the original |
| Retraining runs on a schedule, not from the webhook | Kobo's webhook does not fire on edits or reviews |
| Review labels: `human_damage` (reviewer question) wins; "Approved" confirms the AI label | Approving a "needs_review" says nothing about which way |
| Evaluate per event/region (leave-one-event-out) | The model will always meet a disaster it hasn't seen |
| Success targets: "see how good we can get" | Agreed with the user; report missed damage, review share and AUC per region |

## Open items (update as they change)

- [ ] Madagascar data: owner confirmed it is coming (2026-12-24)
- [x] Azure deployed (2026-12-31) in resource group `kobo-vision`. Webhook URL:
  `https://damage-classifier.blackwater-c4e1f60b.westeurope.azurecontainerapps.io/webhook/kobo`
  **Switched off** (2026-12-31) while waiting for the data: `deploy/azure.sh start` to resume.
- [ ] Point the Kobo test project's REST Service at that URL (header `X-API-Key`) and test with a
  submission
- [ ] Kobo service account with edit rights: confirmed, to receive; then put its token in `.env`
  and run `deploy/azure.sh update`
- [ ] Large image models (SigLIP 2-large etc.): need more disk locally, or run on Azure
- [ ] Desk review (separate deliverable), not started
- [ ] Weight local Kobo examples higher in training (tune on Madagascar data)
- [ ] Duplicate-photo check in the live service (needs storage, comes with Azure)

## Log

### 2026-11-22: setup, Kobo integration, model pipeline, service, learning loop

- Repo structure following the rodekruis FastAPI guide; coding rules in `CLAUDE.md`.
- **Kobo integration test** on test project `arXhGvQfoYhQU8NAHWTjDJ` (form
  `forms/damage_photos_api_test.xlsx`): read, photo download, write-back to hidden fields,
  Validation status and webhook all work. Details: `docs/kobo_integration_findings.md`.
- **Data request** written (`docs/data_request.md`) and sent.
- **Model pipeline on CrisisMMD** (public stand-in, 3,526 photos, 7 disasters):
  `prepare_crisismmd.py` -> `compute_embeddings.py` -> `train_evaluate.py`.
  SigLIP 2-base and CLIP-base (mean AUC 0.81 on unseen events) beat DINOv2-base (0.73).
  CrisisMMD labels are noisy (contact sheets, 64 duplicate pairs with conflicting labels), so it
  says little about Madagascar. Details: `docs/experiments_crisismmd.md`.
  Large models not run: disk full.
- **Quality check** (`services/quality_check.py`, `scripts/quality_report.py`): resolution, blur,
  exposure, contrast, perceptual hash for duplicates. Fixed: blur measured only on shrunk photos,
  never enlarged ones.
- **Service**: `POST /webhook/kobo` (X-API-Key) -> background scoring -> write-back. Tested live
  with Kobo through a temporary Cloudflare tunnel (now stopped; REST Service in Kobo deleted).
- **Learning loop** (`scripts/retrain_from_kobo.py`): reviewed Kobo submissions -> challenger
  model -> kept only if at least as good on the fixed test set (1 in 5 photos by checksum).
  `human_damage` changed from hidden to a reviewer-only question (hidden fields can't be edited
  in Kobo). Tested with 1 review: works, no measurable change (expected).
- **Dockerfile** written, not built yet (no Docker, too little disk).
- Current model: `2026-11-22T1726-crisismmd+kobo-siglip2-base-patch16-224` (only on the main
  laptop; `models/` is not in git).

### 2026-11-22 (later): cleanup into pipeline.py

- New `src/damage_classifier/pipeline.py`: the three pipelines as readable step lists, each
  step a function in its own module. **Read this file first to understand the project.**
  - `evaluate_model` / `build_model` (offline), `score_submission` (live, called by the
    webhook), `learn_from_reviews` (nightly).
  - Command line: `python -m damage_classifier.pipeline evaluate|build|learn ...`
- Logic from the old scripts moved into step modules: `services/datasets.py`,
  `services/embeddings.py` (cached per image model), `services/evaluation.py`,
  `services/training.py`, `services/learning.py`, `services/scoring.py`.
  Removed: `compute_embeddings.py`, `train_evaluate.py`, `train_model.py`, `retrain_from_kobo.py`
  (replaced by `pipeline evaluate/build/learn`).
- Fixed: model versions now include seconds (`2026-11-22T174117-...`). With minutes only, two
  models saved in the same minute could sort the wrong way, so the service loaded the wrong one.
- Verified: evaluate/build/learn give the same results as before (SigLIP 2 mean AUC 0.81; learn
  compares 0.8405 vs 0.8405). 26 tests pass.

### 2026-12-24: Azure deployment prepared

- Owner meeting: Madagascar data is coming; an Azure subscription and a Kobo service account with
  edit rights are available.
- **Azure setup** (`deploy/`): Container Apps (API, always on, 2 vCPU / 4 GB) + a nightly
  Container Apps Job (`pipeline learn`, 01:00 UTC) + Azure Files share for `models/` and
  `data/<dataset>/` (labels + cached embeddings only) + registry (image built in the cloud with
  `az acr build`, so no local Docker or disk needed). `deploy/azure.sh setup|update|upload`.
  Bicep validated locally; **not deployed yet** (needs `az login` on the Red Cross subscription).
- Dockerfile: the image model is now baked into the image; trained models come from the share.
- The API switches to a newer model on the next submission (`use_newest_model`), so the nightly
  job's model is used without a restart.
- Fixed: `pipeline learn` saves a new model only when the reviews changed (each model stores the
  reviews it was trained on). Old model files lack this field: rebuilt `models/` locally.
- Estimated cost ~40-50 euro/month (always-on container; `minReplicas=0` is almost free but adds
  a ~1 minute cold start).
- 28 tests pass.

### 2026-12-24 (later): cleanup while waiting for Microsoft.App registration

- Sent the 510 admin the request to register `Microsoft.App` on the subscription.
- Readability: every pipeline in `pipeline.py` is now only a list of named steps. New steps
  `has_new_reviews` and `embed_reviewed_photos` (learning.py, the latter in batches of 32 to
  limit memory); `evaluate_per_event` split into `leave_one_event_out` + `random_split`.
- One place for each thing: `Settings.thresholds()`, `KoboClient.from_settings()`,
  `open_photo` (in image_embedder.py; used by the quality check too).
- Removed dead code: `DATA_DIR` setting, empty `notebooks/` and its install option, empty
  `tests/adapters/`. `scripts/kobo_integration_test.py` now uses `KoboClient` (use it to check
  the service account token; it writes dummy results into the first test submission).
- Verified: 30 tests pass; evaluate gives the same scores (mean AUC 0.81); learn keeps the
  current model (no new reviews); Kobo check passes.

### 2026-12-31: deployed to Azure

- The 510 admin registered `Microsoft.App`; `deploy/azure.sh setup` ran without errors (image build
  ~4 min in the cloud).
- Checked: `/health` answers, the webhook refuses a call without the key (401), SigLIP 2 loads at
  startup, nightly job scheduled at 01:00 UTC.
- Not yet tested end to end with a real Kobo submission.
- Switched the API off (`deploy/azure.sh stop`) while waiting for the Madagascar data; added
  `stop`/`start` to the script. Still running: registry (~5 euro/month), file share, and the
  nightly job (a few minutes a day, but with no new reviews it saves nothing).
