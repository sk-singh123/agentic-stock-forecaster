.PHONY: install install-dev test lint demo api snapshot study backtest evals loadtest report notebook up up-full down

PY ?= python

install:
	$(PY) -m pip install -r requirements-lock.txt

install-dev:
	$(PY) -m pip install -r requirements-dev.txt

test:
	LLM_PROVIDER=none $(PY) -m pytest -q --cov=. --cov-report=term

lint:
	ruff check .

# Dashboard in light mode on http://localhost:7860, no keys or services needed.
demo:
	DEMO_MODE=true LLM_PROVIDER=none QDRANT_MODE=local EMBEDDING_PROVIDER=hash \
	DATABASE_URL=sqlite:///data/runs/app.db streamlit run dashboard/app.py --server.port 7860

api:
	DEMO_MODE=true LLM_PROVIDER=none QDRANT_MODE=local EMBEDDING_PROVIDER=hash \
	DATABASE_URL=sqlite:///data/runs/api.db uvicorn api.main:app --port 8000

# Needs internet access to Yahoo. Writes data/snapshots/<end>/.
snapshot:
	$(PY) scripts/snapshot_market_data.py

# Forecast study with NHITS needs torch + neuralforecast (requirements.txt).
study:
	$(PY) -m research.forecast_study --nhits
	$(PY) -m research.forecast_summary --mlflow

backtest:
	$(PY) -m research.portfolio_backtest

evals:
	$(PY) evals/agent_eval.py --snapshot real
	$(PY) evals/build_rag_gold.py
	EMBEDDING_PROVIDER=hash $(PY) evals/rag_eval.py

loadtest:
	locust -f loadtests/locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 60s --csv locust_cached

report:
	DEMO_MODE=true $(PY) scripts/weekly_report.py customers/sample-advisory/customer.toml

notebook:
	jupyter nbconvert --to notebook --execute --inplace notebooks/research_report.ipynb

up:
	docker compose up --build

up-full:
	docker compose --profile full up --build

down:
	docker compose --profile full down
