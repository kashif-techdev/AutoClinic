.PHONY: install up down test lint format typecheck api pre-commit

install:
	python -m pip install -e ".[dev]"

up:
	docker compose up -d

down:
	docker compose down

test:
	python -m pytest

lint:
	ruff check backend

format:
	ruff format backend

typecheck:
	mypy backend/app

api:
	uvicorn app.main:app --app-dir backend --reload

pre-commit:
	pre-commit run --all-files
