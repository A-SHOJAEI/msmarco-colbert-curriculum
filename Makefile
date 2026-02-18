PYTHON ?= python
CONFIG ?= configs/smoke.yaml

export PYTHONPATH := src

.PHONY: setup data train eval report all clean

setup: requirements.txt
	$(PYTHON) -m pip install -r requirements.txt

data: setup
	$(PYTHON) -m msmarco_colbert_curriculum.cli data --config $(CONFIG)

train: setup
	$(PYTHON) -m msmarco_colbert_curriculum.cli train --config $(CONFIG)

eval: setup
	$(PYTHON) -m msmarco_colbert_curriculum.cli eval --config $(CONFIG)

report: setup
	$(PYTHON) -m msmarco_colbert_curriculum.cli report --config $(CONFIG)

all: setup data train eval report

clean:
	rm -rf artifacts/*
