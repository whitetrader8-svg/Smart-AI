"""Structure Memory — hybrid in-process module with service-ready API."""

from .config import StructureMemoryConfig
from .dto import (
    FiredSignalRecord,
    MemorySnapshot,
    SignalDedupRequest,
    SignalDedupResponse,
    SignalDirectionLiteral,
    StructureQuery,
    StructureTypeLiteral,
    StructureView,
    TrendLiteral,
)
from .exceptions import (
    DuplicateEventError,
    MemoryError,
    RepositoryError,
    SnapshotCorruptedError,
)
from .repositories.in_memory import InMemoryRepository
from .repository import StructureMemoryRepository
from .structure_memory import StructureMemory

__all__ = [
    "DuplicateEventError",
    "FiredSignalRecord",
    "InMemoryRepository",
    "MemoryError",
    "MemorySnapshot",
    "RepositoryError",
    "SignalDedupRequest",
    "SignalDedupResponse",
    "SignalDirectionLiteral",
    "SnapshotCorruptedError",
    "StructureMemory",
    "StructureMemoryConfig",
    "StructureMemoryRepository",
    "StructureQuery",
    "StructureTypeLiteral",
    "StructureView",
    "TrendLiteral",
]
