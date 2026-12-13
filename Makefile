.PHONY: install install-dev test download smoke run-paysim run-ulb clean

PY ?= python

install:
	$(PY) -m pip install -r requirements.txt

install-dev: install
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

download:
	$(PY) scripts/download_data.py --data-dir data/raw

smoke:
	$(PY) run_experiment.py --config configs/smoke.yaml

run-paysim:
	$(PY) run_experiment.py --config configs/paysim.yaml

run-ulb:
	$(PY) run_experiment.py --config configs/ulb.yaml

clean:
	rm -rf results .pytest_cache
