"""Global decimal arithmetic context for the SMC trading platform.

Why this file exists
--------------------
Python's ``decimal`` module is thread-local: each thread starts with a copy
of ``decimal.DefaultContext``.  Without explicit configuration that context uses
``prec=28`` but leaves all traps *disabled* — silent rounding to float-like
precision and silent NaN propagation are both possible.

This module provides a single ``configure_decimal_context()`` function that must
be called **once, at application startup, before any Decimal arithmetic**.  It:

1. Patches ``decimal.DefaultContext`` so every future thread (e.g. a
   ``ThreadPoolExecutor`` worker) inherits the correct settings.
2. Replaces the calling thread's (the asyncio event-loop thread) live context.

Arithmetic guarantees after configuration
-----------------------------------------
* ``prec = 28``           — 28 significant digits; covers all crypto and FX
                            prices with full precision.
* ``rounding = ROUND_HALF_EVEN`` — IEEE 754 banker's rounding; minimises
                            cumulative bias across many rounding operations.
* Trap ``DivisionByZero`` — raises ``decimal.DivisionByZero`` instead of
                            returning ``Infinity``.
* Trap ``InvalidOperation`` — raises ``decimal.InvalidOperation`` instead of
                            returning ``NaN``.
* Trap ``Overflow``        — raises ``decimal.Overflow`` instead of returning
                            ``Infinity``.

Do NOT use ``decimal.localcontext()`` around trading calculations — it creates
a *temporary* context and silently reverts when the ``with`` block exits.
"""
import decimal
from decimal import ROUND_HALF_EVEN

PRECISION: int = 28
ROUNDING: str = ROUND_HALF_EVEN

_TRAPS: dict[type[decimal.DecimalException], bool] = {
    decimal.DivisionByZero: True,
    decimal.InvalidOperation: True,
    decimal.Overflow: True,
}


def configure_decimal_context() -> None:
    """Configure the process-wide decimal context for financial arithmetic.

    Call this as the *very first* statement in each service's startup sequence,
    before any other imports or initialisation that may perform Decimal arithmetic.

    Args: none

    Returns: None

    Side effects:
        - Mutates ``decimal.DefaultContext`` (affects all future threads).
        - Replaces the current thread's context via ``decimal.setcontext()``.

    Example::

        # services/signal_service/main.py
        from smc_platform.shared.domain.precision import configure_decimal_context

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
            configure_decimal_context()   # ← first line of startup
            await _init_db()
            await _init_nats()
            yield
            await _shutdown()

        app = FastAPI(lifespan=lifespan)
    """
    # 1. Patch the prototype — inherited by every new thread.
    decimal.DefaultContext.prec = PRECISION
    decimal.DefaultContext.rounding = ROUNDING
    for exc, flag in _TRAPS.items():
        decimal.DefaultContext.traps[exc] = flag

    # 2. Replace the current thread's live context (event-loop thread).
    ctx = decimal.Context(prec=PRECISION, rounding=ROUNDING)
    for exc, flag in _TRAPS.items():
        ctx.traps[exc] = flag
    decimal.setcontext(ctx)


def get_context() -> decimal.Context:
    """Return the active decimal context for the calling thread.

    Useful in tests to assert that configuration was applied.

    Returns:
        The thread-local ``decimal.Context`` instance.
    """
    return decimal.getcontext()
