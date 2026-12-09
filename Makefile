.PHONY: all setup lint test test-a test-b api web demo clean docker-build

SHELL := /bin/bash

all: lint test

setup:
	uv python install 3.11
	uv sync --all-packages --extra dev
	uv run python -m criclens_contracts.schema_check --update
	cd apps/web && npm install

lint:
	uv run ruff check contracts packages apps tests fixtures
	uv run mypy contracts packages apps tests fixtures
	uv run python -m criclens_contracts.schema_check

test:
	uv run pytest tests contracts packages apps
	cd apps/web && npm run test:run

test-a:
	uv run pytest packages/perception apps/labeling tests/test_invariance.py

test-b:
	uv run pytest packages/assessment apps/api
	cd apps/web && npm run test:run

api:
	uv run uvicorn criclens_api.main:app --reload --host 0.0.0.0 --port 8000

web:
	cd apps/web && npm run dev

demo:
	uv run python scripts/run_demo.py

docker-build:
	docker compose -f infra/compose.yml build

clean:
	rm -rf .venv .pytest_cache .mypy_cache .ruff_cache dist build *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
