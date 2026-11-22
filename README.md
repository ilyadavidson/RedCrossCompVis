# RedCrossCompVis

Feasibility prototype for the Malagasy Red Cross: classify household damage photos collected in
KoboToolbox, give a calibrated confidence score, and flag uncertain cases for human review.
Exploratory, not a production system. See `docs/` for the proposal.

## How it works

1. A photo arrives from Kobo (REST Service webhook).
2. Quality check: blur, exposure, resolution, "building present?", duplicates.
3. A frozen foundation model (DINOv2 / SigLIP) turns the photo into an embedding.
4. A logistic regression trained on our labelled photos gives a calibrated probability of damage.
5. Thresholds: `>= 0.8` damaged, `<= 0.2` likely not damaged (spot-checked), in between needs review.
6. Results are written back to hidden fields in the Kobo form; uncertain cases are set to "on hold".

## Layout

Follows the [rodekruis FastAPI guide](https://github.com/rodekruis/python-knowledge-base/tree/main/fastapi):

```
src/damage_classifier/
  domain/      pure logic: models, decision thresholds, ports (interfaces)
  services/    use cases (score a submission, retrain)
  adapters/    Kobo, embedding models, classifier, storage
  api/         FastAPI app, routes, schemas
  settings.py  configuration from environment / .env
scripts/       one-off scripts (e.g. week 1 Kobo integration test)
notebooks/     experiments (model comparison, calibration, thresholds)
forms/         XLSForm with the AI fields
docs/          proposal, decisions, report
data/, models/ local only, not in git
```

## Setup

```bash
cp .env.example .env      # fill in KOBO_TOKEN etc.
make install              # API, image models, dev tools (several GB: torch)
make install-notebooks    # + Jupyter, matplotlib
make test
make run                  # http://localhost:8000/health
```

## Working on two laptops

Start with `git pull`, end with `git push`. Data and models are not in git; sync `data/` separately.
