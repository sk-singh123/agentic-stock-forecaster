.PHONY: install install-dev install-full test lint demo api snapshot snapshot-macro study forecast-study var-study implied-vol tune backtest evals loadtest report notebook up up-full down

PY ?= python

install:
	$(PY) -m pip install -r requirements-lock.txt

install-dev:
	$(PY) -m pip install -r requirements-dev.txt

# Everything, including PyTorch, RL, LightGBM and SHAP. Needed for `make study` and `make backtest`.
install-full:
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt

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

# Refresh VIX, India VIX and crude oil in the bundled snapshot, from public files on GitHub.
snapshot-macro:
	$(PY) scripts/snapshot_macro.py

# Every forecasting and VaR result, from the bundled snapshot with fixed seeds. About 30 minutes on 2 CPUs.
study: forecast-study var-study implied-vol

forecast-study:
	$(PY) -m research.forecast_study
	$(PY) -m research.forecast_summary

var-study:
	$(PY) -m research.var_study

# VIX and India VIX against the GARCH models. Half a minute.
implied-vol:
	$(PY) -m research.implied_vol_study

# Hyperparameter search for the networks and RL agents, on data before the test period. About an hour.
tune:
	$(PY) -m research.tune

# The app's own selector, then portfolio methods and RL on the locked test period (uses forecast-study's output).
backtest:
	$(PY) -m research.portfolio_backtest
	$(PY) -m research.strategy_study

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
