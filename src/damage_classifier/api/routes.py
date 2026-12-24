import secrets

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Request

from damage_classifier import __version__
from damage_classifier.api.dependencies import use_newest_model
from damage_classifier.api.schemas import HealthResponse, WebhookResponse
from damage_classifier.pipeline import score_submission

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@router.post("/webhook/kobo", status_code=202, response_model=WebhookResponse)
def kobo_webhook(
    submission: dict,
    request: Request,
    background_tasks: BackgroundTasks,
    x_api_key: str = Header(default=""),
) -> WebhookResponse:
    """Called by Kobo's REST Service for every new submission (not for edits)."""
    services = request.app.state.services

    expected_key = services.settings.webhook_api_key.get_secret_value()
    # compare_digest takes the same time for any wrong key, so the key can't be guessed by timing.
    if not expected_key or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(status_code=401, detail="Invalid API key")

    if "_id" not in submission:
        raise HTTPException(status_code=422, detail="Submission has no _id")

    # The nightly retraining may have saved a better model since the service started.
    use_newest_model(services)

    # Reply straight away and score afterwards, so Kobo doesn't time out and retry.
    background_tasks.add_task(
        score_submission,
        submission,
        services.kobo,
        services.embedder,
        services.model,
        services.thresholds,
        services.limits,
    )
    return WebhookResponse(status="accepted", submission_id=submission["_id"])
