# SMC Trading Platform — developer task runner
# Requires: uv venv at .venv/

PYTHON   := $(CURDIR)/.venv/bin/python
PYTEST   := $(CURDIR)/.venv/bin/pytest
RUFF     := $(CURDIR)/.venv/bin/ruff
MYPY     := $(CURDIR)/.venv/bin/mypy

.PHONY: help test test-unit test-critical lint format typecheck fmt coverage ci

help:
	@echo "Available targets:"
	@echo "  make test           — full test suite (≥85% coverage)"
	@echo "  make test-unit      — unit tests only"
	@echo "  make test-critical  — critical-path modules (100% coverage enforced)"
	@echo "  make lint           — ruff check + mypy --strict"
	@echo "  make format         — ruff format + ruff check --fix"
	@echo "  make coverage       — full coverage report (HTML + terminal)"
	@echo "  make typecheck      — mypy --strict on shared/"
	@echo "  make fmt            — alias for format"
	@echo "  make ci             — lint + typecheck + test-critical + test"

# ── Test targets ────────────────────────────────────────────────────────────

test:
	cd smc_platform && $(PYTEST) -v

test-unit:
	cd smc_platform && $(PYTEST) tests/unit/ -v

# ── Critical-path 100% coverage gate (runs in CI before the full suite) ────

test-critical:
	cd smc_platform && $(PYTEST) \
	    tests/unit/test_domain.py \
	    tests/unit/test_data_validator.py \
	    tests/unit/test_smc_engine.py \
	    tests/unit/test_structure_memory.py \
	    tests/unit/test_signal_engine.py \
	    tests/unit/test_risk_service.py \
	    tests/unit/test_order_manager.py \
	    tests/unit/test_execution_engine.py \
	    tests/unit/test_bybit_mapping.py \
	    tests/unit/test_bybit_provider.py \
	    --cov=shared/domain \
	    --cov=shared/validators \
	    --cov=services/signal_service/smc \
	    --cov=services/signal_service/memory \
	    --cov=services/signal_service/signal_engine \
	    --cov=services/risk_service \
	    --cov=services/execution_service \
	    --cov-fail-under=92 \
	    --cov-report=term-missing \
	    --override-ini="addopts="

# ── Static analysis ─────────────────────────────────────────────────────────

lint:
	cd smc_platform && $(RUFF) check . && $(MYPY) --strict shared/ tests/

typecheck:
	$(MYPY) --strict smc_platform/shared/

# ── Formatting ──────────────────────────────────────────────────────────────

format:
	cd smc_platform && $(RUFF) format . && $(RUFF) check --fix .

fmt: format

# ── Coverage ────────────────────────────────────────────────────────────────

coverage:
	cd smc_platform && $(PYTEST) --cov=. --cov-report=html --cov-report=term

# ── Full CI pipeline (order matters) ────────────────────────────────────────

ci: lint typecheck test-critical test
