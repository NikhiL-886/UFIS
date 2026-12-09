.PHONY: setup test demo eval all

PYTHON := .venv/bin/python

setup:
	bash setup.sh

test:
	bash -o pipefail -c '$(PYTHON) -m pytest -v -s tests/ 2>&1 | tee docs/test_log.txt'

demo:
	$(PYTHON) -m src.app

eval:
	$(PYTHON) -m src.evaluate --eval-dir data/eval --out-dir outputs

all: setup test eval
