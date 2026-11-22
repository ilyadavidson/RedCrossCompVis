import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from damage_classifier import __version__
from damage_classifier.api.dependencies import Services, build_services
from damage_classifier.api.routes import router
from damage_classifier.settings import get_settings


def create_app(services: Services | None = None) -> FastAPI:
    """Build the app. Tests pass fake services; normally they are built from .env at startup."""
    logging.basicConfig(level=logging.INFO)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or build_services(get_settings())
        yield

    app = FastAPI(title="Damage classifier", version=__version__, lifespan=lifespan)
    app.include_router(router)
    return app
