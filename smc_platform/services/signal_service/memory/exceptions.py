"""Structure Memory exception hierarchy."""


class MemoryError(Exception):
    """Base exception for the Structure Memory module."""


class DuplicateEventError(MemoryError):
    """Raised in strict mode when the same event is applied twice.

    By default, ``StructureMemory.apply()`` is idempotent and silently returns
    ``False`` on duplicates — this exception is reserved for explicit strict
    diagnostics paths.
    """


class SnapshotCorruptedError(MemoryError):
    """Raised when a snapshot fails integrity validation during restore."""


class RepositoryError(MemoryError):
    """Raised when the underlying repository fails an operation."""
