"""Risk Service public surface.

Imports of this package should restrict themselves to the names re-exported
here.  Internal symbols (anything not in :data:`__all__`) are subject to
breaking changes between iterations.
"""

from .config import RiskConfig
from .dto import (
    AccountState,
    CalculationBreakdown,
    ClosedTradeRecord,
    EmergencyState,
    EmergencyStateName,
    EmergencyTrigger,
    LimitsResult,
    OpenPositionRecord,
    Order,
    RejectionReason,
    RejectReason,
    ReservationRecord,
    ReservationState,
    RiskDecision,
    RiskOutcome,
    SizingResult,
)
from .emergency import (
    CloseAllRequest,
    EmergencyProtection,
    EmergencyTriggers,
    TriggerEvaluation,
)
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
    BootstrapMode,
    FileBasedRiskStatePersistence,
    InMemoryRiskStatePersistence,
    RiskStatePersistence,
    RiskStateSnapshot,
)
from .sizing import PositionSizer
from .state_tracker import RiskStateTracker

__all__ = [
    "AccountState",
    "BootstrapMode",
    "CalculationBreakdown",
    "CloseAllRequest",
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
    "Order",
    "PersistenceCorruptedError",
    "PersistenceError",
    "PositionSizer",
    "ReconciliationError",
    "RejectReason",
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
