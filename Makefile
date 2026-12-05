.PHONY: install up down verify logs

install:
	pip install -r requirements.txt

up:
	docker compose up -d

down:
	docker compose down

verify:
	python scripts/verify_environment.py

logs:
	docker compose logs -f

test:
	pytest

test-integration:
	pytest -m integration -v

test-cov:
	pytest --cov=. --cov-report=term-missing
