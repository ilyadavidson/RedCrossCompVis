# RedCrossCompVis

Feasibility prototype for the Malagasy Red Cross: classify household damage photos collected in
KoboToolbox, give a calibrated confidence score, and flag uncertain cases for human review.
Exploratory, not a production system. Proposal: `docs/proposal.pdf`. Progress and decisions:
`docs/PROGRESS.md`.

## How it works

**Start with [`src/damage_classifier/pipeline.py`](src/damage_classifier/pipeline.py)**: it lists
every step of the three pipelines (build a model, score a submission, learn from reviews) as
readable function calls, each pointing to its own module.

1. A photo arrives from Kobo (REST Service webhook, `POST /webhook/kobo`).
2. Quality check: blur, exposure, contrast, resolution.
3. A frozen foundation model (currently SigLIP 2) turns the photo into an embedding.
4. A logistic regression trained on labelled photos gives a calibrated probability of damage.
5. Thresholds: `>= 0.8` damaged, `<= 0.2` likely not damaged, in between needs review.
6. Results are written to hidden fields in the Kobo form; everything except "damaged" is set to
   "On Hold" for a person to check.
7. Nightly (`pipeline learn`): reviews done in Kobo become new training labels.

## Setting up a new laptop

**1. Get the code**

```bash
ssh-keygen -t ed25519            # only if this laptop has no SSH key yet
cat ~/.ssh/id_ed25519.pub        # add this to GitHub -> Settings -> SSH and GPG keys
git clone git@github.com:ilyadavidson/RedCrossCompVis.git
cd RedCrossCompVis
make install                     # Python packages incl. torch (a few GB)
make test
```

**2. Secrets**: copy `.env` from the other laptop (via a password manager, never via git or
email), or create it from the template and fill it in:

```bash
cp .env.example .env
```

**3. Data and a trained model** (not in git; about 0.5 GB of photos):

```bash
.venv/bin/python scripts/prepare_crisismmd.py          # download the photos
.venv/bin/python -m damage_classifier.pipeline build data/crisismmd google/siglip2-base-patch16-224
```

Or copy the `data/` and `models/` folders from the other laptop.

**4. Run the service locally**

```bash
make run                         # http://localhost:8000/health
```

## Working with Claude Code on this project

Claude's memory of earlier sessions lives on each laptop separately. The shared history is in
the repo: `docs/PROGRESS.md`. `CLAUDE.md` tells Claude to read it at the start and update it at
the end of each session, so the two laptops stay in sync through git.

```bash
cd RedCrossCompVis
git pull
claude                           # opens a session; CLAUDE.md is loaded automatically
```

Good first message: *"Read docs/PROGRESS.md and tell me where we are."*
When you stop: *"Let's wrap up"*: Claude then adds a log entry, commits and pushes.
Always `git pull` before starting and make sure the last session pushed before switching laptops.

## Useful commands

The pipelines (`python -m damage_classifier.pipeline ...`, run with `.venv/bin/python`):

| What | Command |
|---|---|
| How well does an image model work on unseen events? | `pipeline evaluate <data_dir> <image_model>` |
| Train and save the model the service uses | `pipeline build <data_dir> <image_model>` |
| Retrain with Kobo reviews (keeps it only if at least as good) | `pipeline learn <data_dir>` |

Image models tried so far: `google/siglip2-base-patch16-224` (best), `openai/clip-vit-base-patch16`,
`facebook/dinov2-base`.

Other tools:

| What | Command |
|---|---|
| Tests / lint | `make test` / `make lint` |
| Check photo quality, find duplicates | `scripts/quality_report.py <data_dir>` |
| Look at random photos per label | `scripts/contact_sheet.py <data_dir> label` |
| Download the CrisisMMD stand-in dataset | `scripts/prepare_crisismmd.py` |
| Test the Kobo connection | `scripts/kobo_integration_test.py` |

A dataset folder needs a `labels.csv` with columns `image_path, label, group`
(`label` is `damaged` / `not_damaged`, `group` is the event or region used for splitting).

## Layout

Follows the [rodekruis FastAPI guide](https://github.com/rodekruis/python-knowledge-base/tree/main/fastapi):

```
src/damage_classifier/
  pipeline.py  the three pipelines, step by step: read this first
  domain/      pure logic: labels, thresholds, decision rule, interfaces (ports)
  services/    one module per step: datasets, embeddings, evaluation, training, quality check,
               scoring, learning from reviews
  adapters/    Kobo client, image embedder, model files
  api/         FastAPI app, webhook route, startup
scripts/       one-off tools: dataset download, quality report, contact sheets, Kobo test
forms/         XLSForm for the Kobo test project
docs/          proposal, progress log, findings, experiments, data request
data/, models/ local only, not in git
```
