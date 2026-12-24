.PHONY: install study federate test lint
install:
	pip install -e ".[dev]"
study:  # needs data/features.npz; about 45 minutes on 4 CPU cores
	python scripts/run_study.py leak methods new_hospital privacy && python scripts/plot_study.py
federate:  # a real server and six hospital containers
	python scripts/split_data.py && docker compose up --build
test:
	pytest -q
lint:
	ruff check .
