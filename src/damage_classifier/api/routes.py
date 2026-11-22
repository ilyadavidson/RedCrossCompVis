from fastapi import APIRouter

from damage_classifier import __version__
from damage_classifier.api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


# POST /webhook/kobo is added once the week 1 Kobo integration test confirms the payload format.
