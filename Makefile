# SMC Trading Platform — developer task runner
# Requires: uv venv at .venv/

PYTHON   := .venv/bin/python
PYTEST   := .venv/bin/pytest
RUFF     := .venv/bin/ruff
MYPY     := .venv/bin/mypy

.PHONY: help test test-critical lint typecheck fmt ci

help:
	@echo "Available targets:"
	@echo "  make test           — full test suite (≥85% coverage)"
	@echo "  make test-critical  — critical-path modules (100% coverage enforced)"
	@echo "  make lint           — ruff check"
	@echo "  make typecheck      — mypy --strict on shared/"
	@echo "  make fmt            — ruff format + ruff check --fix"
	@echo "  make ci             — lint + typecheck + test-critical + test"

# ── Full suite ──────────────────────────────────────────────────────────────

test:
	$(PYTEST) smc_platform/tests/unit/

# ── Critical-path 100% coverage gate (runs in CI before the full suite) ────

test-critical:
	$(PYTEST) \
	    smc_platform/tests/unit/test_data_validator.py \
	    smc_platform/tests/unit/test_domain.py \
	    smc_platform/tests/unit/test_interfaces.py \
	    --override-ini="addopts=" \
	    --cov=smc_platform/shared/validators \
	    --cov=smc_platform/shared/domain \
	    --cov=smc_platform/shared/interfaces \
	    --cov-report=term-missing \
	    --cov-fail-under=100

# ── Static analysis ─────────────────────────────────────────────────────────

lint:
	$(RUFF) check smc_platform/

typecheck:
	$(MYPY) --strict smc_platform/shared/

fmt:
	$(RUFF) format smc_platform/
	$(RUFF) check --fix smc_platform/

# ── Full CI pipeline (order matters) ────────────────────────────────────────

ci: lint typecheck test-critical test
