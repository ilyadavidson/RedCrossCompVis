# Entry point for uvicorn: `uvicorn damage_classifier.main:app` (see `make run`).
from damage_classifier.api.app import create_app

app = create_app()
