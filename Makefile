.PHONY: install install-ml test lint run

install:
	python3 -m venv .venv
	.venv/bin/pip install -e ".[dev]"

install-ml:
	.venv/bin/pip install -e ".[dev,ml,notebooks]"

test:
	.venv/bin/pytest

lint:
	.venv/bin/ruff check src tests scripts

run:
	.venv/bin/uvicorn damage_classifier.main:app --reload
