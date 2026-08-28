.PHONY: help install install-gpu install-gptq test audit audit-full analysis analysis-tables env-check tree clean-generated

help:
	@echo "PromptKeeper quantization reproducibility commands"
	@echo "  make install          Install CPU analysis/test requirements"
	@echo "  make install-gpu      Install FP16/BitsAndBytes requirements"
	@echo "  make install-gptq     Install GPTQ/AWQ dedicated requirements"
	@echo "  make test             Run fast pytest suite"
	@echo "  make audit            Run fast repository audit"
	@echo "  make audit-full       Run full CPU audit"
	@echo "  make analysis         Reproduce tables + figures"
	@echo "  make analysis-tables  Reproduce tables only"
	@echo "  make env-check        Print software/GPU preflight"
	@echo "  make tree             Print compact repository tree"

install:
	python -m pip install --upgrade pip
	pip install -r requirements.txt

install-gpu:
	python -m pip install --upgrade pip
	pip install -r requirements-gpu.txt

install-gptq:
	python -m pip install --upgrade pip
	pip install -r requirements-gptq-awq.txt

test:
	pytest -q

audit:
	python validation/final_audit.py --repo-root .

audit-full:
	python validation/final_audit.py --repo-root . --full

analysis:
	python analysis/run_all.py --repo-root .

analysis-tables:
	python analysis/run_all.py --repo-root . --no-figures

env-check:
	python scripts/00_setup/check_environment.py

tree:
	@find . -maxdepth 2 -not -path './.git*' -not -path './.venv*' | sort | sed -n '1,220p'

clean-generated:
	rm -rf results/generated results/reproduced
