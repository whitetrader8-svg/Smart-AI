"""Risk Service domain exception hierarchy.

All risk-level errors inherit from :class:`RiskError` so callers can catch the
entire family with a single ``except`` clause.  Each exception carries
machine-readable context for audit and downstream automation.
"""

from __future__ import annotations

from decimal import Decimal


class RiskError(Exception):
    """Base class for all Risk Service errors."""


class RiskConfigError(RiskError):
    """Risk configuration is internally inconsistent or invalid."""


class ReservationNotFoundError(RiskError):
    """Reservation id is unknown to the state tracker.

    Args:
        reservation_id: The id that was looked up.
    """

    def __init__(self, reservation_id: str) -> None:
        super().__init__(f"Reservation not found: {reservation_id}")
        self.reservation_id = reservation_id


class ReservationStateError(RiskError):
    """Reservation lifecycle was violated (e.g. confirming twice).

    Args:
        reservation_id: The id involved.
        current_state: Current reservation state.
        attempted_transition: The illegal transition that was attempted.
    """

    def __init__(
        self,
        reservation_id: str,
        current_state: str,
        attempted_transition: str,
    ) -> None:
        super().__init__(
            f"Reservation {reservation_id} in state {current_state} "
            f"cannot transition via {attempted_transition}"
        )
        self.reservation_id = reservation_id
        self.current_state = current_state
        self.attempted_transition = attempted_transition


class PersistenceError(RiskError):
    """Error persisting or restoring risk state to/from disk.

    Args:
        message: Human-readable description.
        path: File-system path involved, if any.
    """

    def __init__(self, message: str, path: str | None = None) -> None:
        super().__init__(message)
        self.path = path


class PersistenceCorruptedError(PersistenceError):
    """Persisted state failed integrity check (hash mismatch / parse error)."""


class ReconciliationError(RiskError):
    """Restored state does not match broker reality at startup.

    Args:
        message: Human-readable description.
        local_count: Position count according to local state.
        broker_count: Position count according to broker.
    """

    def __init__(self, message: str, local_count: int, broker_count: int) -> None:
        super().__init__(message)
        self.local_count = local_count
        self.broker_count = broker_count


class SizingError(RiskError):
    """Position sizer cannot produce a valid quantity.

    Args:
        message: Human-readable description.
        reason: Machine-readable reason code.
    """

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


class InvariantViolationError(RiskError):
    """An internal invariant was broken — indicates a bug, not user input.

    Args:
        message: Human-readable description.
        invariant: Identifier of the broken invariant.
        observed: Snapshot of the values that violated the invariant.
    """

    def __init__(
        self,
        message: str,
        invariant: str,
        observed: dict[str, Decimal | int | str] | None = None,
    ) -> None:
        super().__init__(message)
        self.invariant = invariant
        self.observed = observed or {}


class EmergencyHaltError(RiskError):
    """Operation was refused because EmergencyProtection is engaged.

    Args:
        message: Human-readable description.
        emergency_state: The active emergency state name.
        trigger: Trigger code that engaged the protection.
    """

    def __init__(self, message: str, emergency_state: str, trigger: str) -> None:
        super().__init__(message)
        self.emergency_state = emergency_state
        self.trigger = trigger
