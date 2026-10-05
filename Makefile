export DATABASE_URL ?= postgresql://app:app-dev-only@127.0.0.1:55110/app
PY = ./venv/bin/python
BASE = http://127.0.0.1:8110

bootstrap:      ## local virtualenv + database container
	python3 -m venv venv && ./venv/bin/pip install -q -r requirements-dev.txt
	docker compose up -d db
seed:           ## migrate and load the synthetic world (no-op if already seeded)
	$(PY) -m cc.seed --if-empty
dev:            ## API with reload on :8110, jobs run by a local worker
	($(PY) -m core.jobs cc.api &) && $(PY) -m uvicorn cc.api:app --reload --port 8110
test:
	$(PY) -m pytest --cov=cc --cov=core --cov-report=term-missing
demo:           ## the full stack in Docker, then the seven-step scenario against it
	docker compose up --build -d --wait && $(PY) -m core.scenario $(BASE)
load-test:      ## run `make demo` first
	$(PY) -m core.loadtest $(BASE) acme-viewer-demo 32 10 "GET /v1/map/tiles/12/930/1560" "GET /v1/map/tiles/14/3723/6243" "GET /v1/assets?asset_class=water_main&limit=20" "GET /v1/complaints/clusters?category=water_leak"
reset:          ## drop all data (volume included)
	docker compose down -v
.PHONY: bootstrap seed dev test demo load-test reset
