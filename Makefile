.PHONY: install up down migrate demo test lint format typecheck api web test-web build-web worker beat seed eval \
	rag-ingest rag-eval pre-commit

install:
	python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev,rag]"

up:
	docker compose up -d

down:
	docker compose down

migrate:
	alembic upgrade head

demo:
	docker compose up -d --build
	$(MAKE) seed
	python scripts/demo.py

test:
	python -m pytest

lint:
	ruff check backend eval scripts

format:
	ruff format backend eval scripts

typecheck:
	mypy backend/app eval/run_eval.py scripts/demo.py

api:
	uvicorn app.main:app --app-dir backend --reload

web:
	npm run dev --prefix web

test-web:
	npm test --prefix web

build-web:
	npm run build --prefix web

worker:
	celery -A app.reminders.celery_app:celery_app worker --loglevel=INFO

beat:
	celery -A app.reminders.celery_app:celery_app beat --loglevel=INFO

seed:
	python -c 'from app.config import settings; import sys; sys.exit("make seed requires ENV=dev") if settings.environment != "dev" else None'
	$(MAKE) migrate
	python -m app.db.seed

eval:
	python eval/run_eval.py

rag-ingest:
	python -m app.rag.ingest

rag-eval:
	python -m app.rag.evaluation

pre-commit:
	pre-commit run --all-files
