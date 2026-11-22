from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    version: str


class WebhookResponse(BaseModel):
    status: str
    submission_id: int
