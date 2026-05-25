"""Risk Service public surface.

Imports of this package should restrict themselves to the names re-exported
here.  Internal symbols (anything not in :data:`__all__`) are subject to
breaking changes between iterations.
"""

from .config import RiskConfig
from .dto import (
    AccountState,
    ClosedTradeRecord,
    EmergencyState,
    EmergencyStateName,
    EmergencyTrigger,
    LimitsResult,
    OpenPositionRecord,
    RejectionReason,
    ReservationRecord,
    ReservationState,
    RiskDecision,
    RiskOutcome,
    SizingResult,
)
from .emergency import EmergencyProtection, EmergencyTriggers, TriggerEvaluation
from .exceptions import (
    EmergencyHaltError,
    InvariantViolationError,
    PersistenceCorruptedError,
    PersistenceError,
    ReconciliationError,
    ReservationNotFoundError,
    ReservationStateError,
    RiskConfigError,
    RiskError,
    SizingError,
)
from .limits import RiskLimits
from .manager import RiskManager
from .persistence import (
    FileBasedRiskStatePersistence,
    InMemoryRiskStatePersistence,
    RiskStatePersistence,
    RiskStateSnapshot,
)
from .sizing import PositionSizer
from .state_tracker import RiskStateTracker

__all__ = [
    "AccountState",
    "ClosedTradeRecord",
    "EmergencyHaltError",
    "EmergencyProtection",
    "EmergencyState",
    "EmergencyStateName",
    "EmergencyTrigger",
    "EmergencyTriggers",
    "FileBasedRiskStatePersistence",
    "InMemoryRiskStatePersistence",
    "InvariantViolationError",
    "LimitsResult",
    "OpenPositionRecord",
    "PersistenceCorruptedError",
    "PersistenceError",
    "PositionSizer",
    "ReconciliationError",
    "RejectionReason",
    "ReservationNotFoundError",
    "ReservationRecord",
    "ReservationState",
    "ReservationStateError",
    "RiskConfig",
    "RiskConfigError",
    "RiskDecision",
    "RiskError",
    "RiskLimits",
    "RiskManager",
    "RiskOutcome",
    "RiskStatePersistence",
    "RiskStateSnapshot",
    "RiskStateTracker",
    "SizingError",
    "SizingResult",
    "TriggerEvaluation",
]
