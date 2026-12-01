# Cross-platform Makefile. Uses the local virtualenv when present.
# On Windows: GNU make (e.g. ezwinports) is required; recipes use Python for
# portability instead of rm/cp.

PYTHON ?= $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,$(if $(wildcard .venv/bin/python),.venv/bin/python,python))

SLIDE ?= data/raw/openslide-sample/CMU-1-Small-Region.svs
CONFIG ?= configs/default.yaml
OUT ?= outputs/demo

.PHONY: help setup test lint format run train smoke-train tiles qc stain figures export benchmark docker-build docker-run clean reproduce

help:
	@echo "Targets: setup test lint format run train smoke-train tiles qc stain figures export benchmark docker-build docker-run clean"

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e . --no-deps
	-$(PYTHON) -m pre_commit install

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m black --check src tests scripts

format:
	$(PYTHON) -m ruff check --fix src tests scripts
	$(PYTHON) -m black src tests scripts

run:
	$(PYTHON) -m wsipipe run --slide $(SLIDE) --config $(CONFIG) --out $(OUT)

train:
	$(PYTHON) -m wsipipe.train --config configs/train_camelyon.yaml

smoke-train:
	$(PYTHON) -m wsipipe.train --config configs/train_smoke.yaml

tiles:
	$(PYTHON) -m wsipipe tiles --slide $(SLIDE) --out $(OUT) --config $(CONFIG)

qc:
	$(PYTHON) -m wsipipe qc --slide $(SLIDE) --out $(OUT) --config $(CONFIG)

stain:
	$(PYTHON) -m wsipipe stain-compare --slides data/raw/openslide-sample --out $(OUT)/stain --config $(CONFIG)

figures:
	$(PYTHON) scripts/make_figures.py --config $(CONFIG)

export:
	$(PYTHON) scripts/export_onnx.py --weights weights/best.pt --out weights/model.onnx

benchmark:
	$(PYTHON) scripts/benchmark_edge.py --onnx weights/model.onnx --out outputs/edge

docker-build:
	docker build -t wsipipe:cpu .

docker-run:
	docker run --rm -v "$(CURDIR)/data:/data" -v "$(CURDIR)/outputs:/outputs" wsipipe:cpu run --slide /data/raw/openslide-sample/CMU-1-Small-Region.svs --config configs/default.yaml --out /outputs/docker-demo

reproduce: test lint figures

clean:
	$(PYTHON) -c "import shutil,glob; [shutil.rmtree(p, ignore_errors=True) for p in ['.pytest_cache','.ruff_cache','htmlcov']]; [shutil.rmtree(p, ignore_errors=True) for p in glob.glob('src/*.egg-info')]"
