# Cross-platform Makefile. Uses the local virtualenv when present.
# On Windows: GNU make (e.g. ezwinports) is required; recipes use Python for
# portability instead of rm/cp.

PYTHON ?= $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,$(if $(wildcard .venv/bin/python),.venv/bin/python,python))

SLIDE ?= data/raw/openslide-sample/CMU-1-Small-Region.svs
CONFIG ?= configs/default.yaml
OUT ?= outputs/demo
WEIGHTS ?= weights/smoke/best.pt

.PHONY: help setup test lint format run train smoke-train tiles qc stain figures export benchmark app test-app web-install web-build serve test-api docker-build docker-run docker-web clean reproduce

help:
	@echo "Targets: setup test lint format run train smoke-train tiles qc stain figures export benchmark"
	@echo "         app test-app web-install web-build serve test-api docker-build docker-run docker-web clean"

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e . --no-deps
	-$(PYTHON) -m pre_commit install

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check app src tests scripts
	$(PYTHON) -m black --check app src tests scripts

format:
	$(PYTHON) -m ruff check --fix app src tests scripts
	$(PYTHON) -m black app src tests scripts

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

app:
	$(PYTHON) -m streamlit run app/Home.py

test-app:
	$(PYTHON) -m pytest tests/test_app.py tests/test_app_services.py -q

# PathoLens web app (React frontend + Starlette API). Needs Node.js 20+.
web-install:
	cd web && npm install --no-audit --no-fund

web-build:
	cd web && npm run build

serve:
	$(PYTHON) -m patholens --port 8000

test-api:
	$(PYTHON) -m pytest tests/test_api.py tests/test_regressions.py -q

docker-web:
	docker build -f Dockerfile.web -t patholens .

figures:
	$(PYTHON) scripts/make_figures.py --config $(CONFIG)

export:
	$(PYTHON) scripts/export_onnx.py --weights $(WEIGHTS) --out weights/edge/model.onnx
	$(PYTHON) scripts/quantize_onnx.py --onnx weights/edge/model.onnx --out weights/edge/model_int8.onnx --limit 300

benchmark:
	$(PYTHON) scripts/benchmark_edge.py --fp32 weights/edge/model.onnx --int8 weights/edge/model_int8.onnx --manifest data/processed/synthetic_smoke/tiles_with_split.parquet --split test --out outputs/edge

docker-build:
	docker build -t wsipipe:cpu .

docker-run:
	docker run --rm -v "$(CURDIR)/data:/data" -v "$(CURDIR)/outputs:/outputs" -v "$(CURDIR)/weights:/app/weights" wsipipe:cpu run --slide /data/raw/openslide-sample/CMU-1-Small-Region.svs --config configs/default.yaml --out /outputs/docker-demo

reproduce: test lint figures

clean:
	$(PYTHON) -c "import shutil,glob; [shutil.rmtree(p, ignore_errors=True) for p in ['.pytest_cache','.ruff_cache','htmlcov']]; [shutil.rmtree(p, ignore_errors=True) for p in glob.glob('src/*.egg-info')]"


