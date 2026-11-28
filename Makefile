.PHONY: run quick test lint app

run:
	python scripts/run_experiments.py

quick:
	python scripts/run_experiments.py --quick

test:
	pytest -q

lint:
	ruff check bcd scripts tests app

app:
	streamlit run app/streamlit_app.py
