# SMC Trading Platform — Context for Claude Code

## Project Overview
Production-grade автономная торговая платформа на основе Smart Money Concepts (SMC).
Гибридная архитектура: Pine Script на TradingView для первичной генерации сигналов +
Python-бэкенд для верификации, риск-менеджмента и исполнения через брокерские API.

## Technology Stack
- Language: Python 3.11+
- Async runtime: asyncio
- Web framework: FastAPI
- Validation: Pydantic v2
- ORM: SQLAlchemy 2.0 (async)
- Database: PostgreSQL 15
- Cache: Redis 7
- Message bus: NATS JetStream
- ML: LightGBM, scikit-learn, hmmlearn, stable-baselines3
- Testing: pytest, pytest-asyncio, hypothesis
- Observability: OpenTelemetry, Prometheus, Grafana, Loki
- Container: Docker + Kubernetes

## Coding Rules
1. Все денежные значения — `decimal.Decimal`, никогда float.
2. Все timestamps — `datetime` с `tz=UTC`.
3. Type hints обязательны везде.
4. Pydantic models с `frozen=True` для иммутабельности доменных объектов.
5. Async/await для всех I/O операций.
6. Docstrings в Google style для всех публичных функций.
7. Покрытие тестами ≥ 85% для бизнес-логики, 100% для critical-path.
8. Никаких `print()` — только `structlog`.
9. Никаких magic numbers — все константы в config или enum.

## Critical-Path Modules (требуют двойного ревью)
- services/risk_service/manager.py
- services/risk_service/sizing.py
- services/risk_service/limits.py
- services/risk_service/state_tracker.py
- services/risk_service/emergency/protection.py
- services/risk_service/emergency/triggers.py
- services/execution_service/order_manager.py
- governance/policy_enforcer.py
- ml/signal_model.py (inference path)

В этих модулях:
- Property-based тесты через hypothesis обязательны
- Никаких изменений без явного подтверждения от меня
- План реализации должен быть согласован ДО написания кода

## Project Structure
[здесь будет финальная структура из обсуждения]

## Reference Documents
- `reports/regression_analysis.md` — Iter 6.5a baseline performance characterization.
  Side-by-side Iter 6 vs Iter 6.5 profiling (no regression found; 0.288→0.51 ms claim
  was a measurement artifact between non-comparable benchmark configurations).
  Contains ranked emit-path hotspots (structlog, fvg_in_zone, dedup O(N) scans) with
  estimated savings. **Do not act on the hotspot list without empirical justification
  from backtest data — see §9 of the report.**

## Architecture Decisions
- Микросервисная архитектура с NATS JetStream как event bus
- Event sourcing для аудита и replay
- Provider abstraction для брокеров и data-источников
- HotConfig через etcd для runtime-конфигурации
- ML pipeline: features → LightGBM → isotonic calibration → SignalScore
- Regime classification через Gaussian HMM
- Exit management через PPO RL-агента
- Purged k-fold CV (López de Prado) для валидации моделей
- Investment Policy Statement как код с machine-enforced правилами

## Forbidden Actions
- Никогда не выполняй rm, git push, git reset --hard без явного подтверждения
- Никогда не модифицируй файлы вне каталога проекта
- Никогда не коммить секреты или API-ключи
- Никогда не используй float для финансовых расчётов
- Никогда не пропускай валидацию входных данных в публичных API
- Никогда не используй look-ahead данные в backtest и ML-обучении

## Exception Handling Rules
1. Всегда импортируй исключения провайдеров явно из `shared.interfaces.exceptions`:
   ```python
   from smc_platform.shared.interfaces.exceptions import ProviderConnectionError, RateLimitError
   ```
2. Никогда не используй голый `except:` или `except Exception:` — лови конкретные типы.
3. Никогда не лови встроенный `ConnectionError` — используй `ProviderConnectionError`.
4. Кастомные исключения должны содержать машиночитаемый контекст:
   ```python
   raise OrderRejectedError(
       message="Limit price outside allowed range",
       reason="PRICE_OUT_OF_RANGE",
   )  # order_id, symbol, reason — в kwargs или подклассе
   ```
5. Логируй исключения через `structlog.exception`, а не `logger.error(str(e))`:
   ```python
   log.exception("order_placement_failed", order_id=order.order_id, symbol=order.symbol)
   ```

## Workflow
1. Перед началом работы над модулем — показать план реализации
2. После написания кода — запустить ruff, mypy, pytest
3. После прохождения тестов — git commit с осмысленным сообщением
4. Не переходить к следующему модулю до зелёного CI
5. After each iteration, verify:
   ```bash
   git status            # no untracked or modified files outside the iteration scope
   git diff --cached     # all planned changes are staged
   git log --stat -1     # verify what's in the last commit
   pytest --tb=short     # all tests still green
   make test-critical    # critical-path coverage: --cov-fail-under=100 for critical modules
   ```
   If orphan changes exist — either commit them immediately with a "follow-up" tag,
   or explicitly `git stash` them with a note.
