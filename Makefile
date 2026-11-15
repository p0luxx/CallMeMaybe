.PHONY: install run debug clean fclean lint lint-strict

VENV := .venv
PYTHON := uv run python3
SRC_DIR := src
MYPY_FLAGS := --warn-return-any \
              --warn-unused-ignores \
              --ignore-missing-imports \
              --disallow-untyped-defs \
              --check-untyped-defs

install:
	uv venv --clear $(VENV)
	uv sync

run:
	$(PYTHON) -m $(SRC_DIR)

debug:
	$(PYTHON) -m pdb -m $(SRC_DIR)

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

fclean: clean
	rm -rf $(VENV)
	rm -rf data/output/function_calling_results.json

lint:
	uv run flake8 $(SRC_DIR)
	uv run mypy $(SRC_DIR) $(MYPY_FLAGS)

lint-strict:
	uv run flake8 $(SRC_DIR)
	uv run mypy $(SRC_DIR) --strict $(MYPY_FLAGS)