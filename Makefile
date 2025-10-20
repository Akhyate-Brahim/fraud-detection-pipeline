SHELL := /bin/bash

.PHONY: help build up down train metrics figures-synth figures-ulb showcase showcase-ulb showcase-all stream clean

help:
	@echo "make build         - Build Docker images"
	@echo "make up            - Start API + DB"
	@echo "make down          - Stop and remove containers"
	@echo "make train         - Train synthetic model (inside build)"
	@echo "make metrics       - Show metrics.json from synthetic training (if available)"
	@echo "make figures-synth - Generate synthetic figures locally"
	@echo "make figures-ulb   - Generate ULB figures locally (needs data/creditcard.csv)"
	@echo "make showcase      - Generate synth figures and inject metrics into README"
	@echo "make showcase-ulb  - Generate ULB figures and inject metrics into README"
	@echo "make showcase-all  - Generate both, then inject metrics into README"
	@echo "make stream        - Stream ULB dataset to API (docker)"
	@echo "make clean         - Remove reports/figures outputs"

build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down -v

train:
	@echo "Synthetic model is trained at image build stage. Re-run 'make build' to retrain."

metrics:
	@cat model/artifacts/metrics.json || echo "metrics.json not found. Run build or python model/train.py"

figures-synth:
	python scripts/generate_figures.py --synth --n 50000

figures-ulb:
	python scripts/generate_figures.py --ulb --ulb-path data/creditcard.csv

showcase: figures-synth
	python scripts/update_readme_metrics.py --readme README.md

showcase-ulb: figures-ulb
	python scripts/update_readme_metrics.py --readme README.md

showcase-all:
	python scripts/generate_figures.py --all --n 50000 --ulb-path data/creditcard.csv
	python scripts/update_readme_metrics.py --readme README.md

stream:
	docker compose run --rm streamer

clean:
	rm -rf reports/figures
	mkdir -p reports/figures
