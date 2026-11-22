from fastapi import FastAPI

from damage_classifier import __version__
from damage_classifier.api.routes import router


def create_app() -> FastAPI:
    app = FastAPI(title="Damage classifier", version=__version__)
    app.include_router(router)
    return app
