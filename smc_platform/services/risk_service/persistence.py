"""Pluggable persistence backend for Risk Service state.

The default implementation, :class:`FileBasedRiskStatePersistence`, writes a
JSON snapshot atomically via temp-file + rename and verifies integrity on
restore through a SHA-256 hash embedded in the payload (Q-S1).  Implementors
of :class:`RiskStatePersistence` may swap in PostgreSQL, etcd, etc. without
touching higher layers — the contract is the snapshot shape and the
exception types.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from smc_platform.shared.domain.enums import SignalDirection

from .dto import (
    EmergencyState,
    EmergencyStateName,
    EmergencyTrigger,
    OpenPositionRecord,
    ReservationRecord,
    ReservationState,
)
from .exceptions import PersistenceCorruptedError, PersistenceError

_SCHEMA_VERSION = 1


class RiskStateSnapshot:
    """Serialisable risk-state payload.

    Plain attribute-bag rather than a Pydantic model because the persistence
    layer needs full control over serialisation (custom Decimal/datetime
    handling, hash embedding).

    Attributes:
        equity_high_water_mark: All-time peak equity.
        daily_pnl, weekly_pnl, monthly_pnl: Realised P&L since boundaries.
        daily_boundary_at, weekly_boundary_at, monthly_boundary_at: UTC
            boundary timestamps the current P&L accumulators reset against.
        consecutive_losses: Count of consecutive losing closed trades.
        open_positions: Snapshot of in-memory ``OpenPositionRecord`` list.
        pending_reservations: Snapshot of pending reservations.
        emergency_state: Snapshot of emergency state.
        saved_at: When the snapshot was written.
    """

    __slots__ = (
        "consecutive_losses",
        "daily_boundary_at",
        "daily_pnl",
        "emergency_state",
        "equity_high_water_mark",
        "monthly_boundary_at",
        "monthly_pnl",
        "open_positions",
        "pending_reservations",
        "saved_at",
        "weekly_boundary_at",
        "weekly_pnl",
    )

    def __init__(
        self,
        *,
        equity_high_water_mark: Decimal,
        daily_pnl: Decimal,
        weekly_pnl: Decimal,
        monthly_pnl: Decimal,
        daily_boundary_at: datetime,
        weekly_boundary_at: datetime,
        monthly_boundary_at: datetime,
        consecutive_losses: int,
        open_positions: tuple[OpenPositionRecord, ...],
        pending_reservations: tuple[ReservationRecord, ...],
        emergency_state: EmergencyState,
        saved_at: datetime,
    ) -> None:
        self.equity_high_water_mark = equity_high_water_mark
        self.daily_pnl = daily_pnl
        self.weekly_pnl = weekly_pnl
        self.monthly_pnl = monthly_pnl
        self.daily_boundary_at = daily_boundary_at
        self.weekly_boundary_at = weekly_boundary_at
        self.monthly_boundary_at = monthly_boundary_at
        self.consecutive_losses = consecutive_losses
        self.open_positions = open_positions
        self.pending_reservations = pending_reservations
        self.emergency_state = emergency_state
        self.saved_at = saved_at


class RiskStatePersistence(ABC):
    """Persistence backend contract."""

    @abstractmethod
    async def save(self, snapshot: RiskStateSnapshot) -> None:
        """Persist *snapshot* atomically.

        Raises:
            PersistenceError: On any I/O failure.
        """

    @abstractmethod
    async def load(self) -> RiskStateSnapshot | None:
        """Restore the last persisted snapshot.

        Returns:
            The snapshot, or ``None`` if no prior state exists.

        Raises:
            PersistenceCorruptedError: If the persisted payload fails the
                integrity check.
            PersistenceError: On any other I/O failure.
        """


# ── File-based implementation ──────────────────────────────────────────────────


def _decimal_to_str(d: Decimal) -> str:
    return format(d, "f")


def _str_to_decimal(s: str) -> Decimal:
    return Decimal(s)


def _datetime_to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        raise PersistenceError(f"naive datetime not allowed: {dt}")
    return dt.astimezone(UTC).isoformat()


def _iso_to_datetime(s: str) -> datetime:
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        raise PersistenceCorruptedError(f"persisted datetime lacks tz: {s}")
    return dt.astimezone(UTC)


def _open_position_to_json(p: OpenPositionRecord) -> dict[str, Any]:
    return {
        "position_id": p.position_id,
        "symbol": p.symbol,
        "side": p.side.value,
        "quantity": _decimal_to_str(p.quantity),
        "entry_price": _decimal_to_str(p.entry_price),
        "risk_amount": _decimal_to_str(p.risk_amount),
        "opened_at": _datetime_to_iso(p.opened_at),
    }


def _open_position_from_json(d: dict[str, Any]) -> OpenPositionRecord:
    return OpenPositionRecord(
        position_id=d["position_id"],
        symbol=d["symbol"],
        side=SignalDirection(d["side"]),
        quantity=_str_to_decimal(d["quantity"]),
        entry_price=_str_to_decimal(d["entry_price"]),
        risk_amount=_str_to_decimal(d["risk_amount"]),
        opened_at=_iso_to_datetime(d["opened_at"]),
    )


def _reservation_to_json(r: ReservationRecord) -> dict[str, Any]:
    return {
        "reservation_id": r.reservation_id,
        "signal_id": r.signal_id,
        "symbol": r.symbol,
        "direction": r.direction.value,
        "quantity": _decimal_to_str(r.quantity),
        "entry_price": _decimal_to_str(r.entry_price),
        "risk_amount": _decimal_to_str(r.risk_amount),
        "state": r.state.value,
        "created_at": _datetime_to_iso(r.created_at),
    }


def _reservation_from_json(d: dict[str, Any]) -> ReservationRecord:
    return ReservationRecord(
        reservation_id=d["reservation_id"],
        signal_id=d["signal_id"],
        symbol=d["symbol"],
        direction=SignalDirection(d["direction"]),
        quantity=_str_to_decimal(d["quantity"]),
        entry_price=_str_to_decimal(d["entry_price"]),
        risk_amount=_str_to_decimal(d["risk_amount"]),
        state=ReservationState(d["state"]),
        created_at=_iso_to_datetime(d["created_at"]),
    )


def _emergency_to_json(e: EmergencyState) -> dict[str, Any]:
    return {
        "name": e.name.value,
        "trigger": e.trigger.value if e.trigger else None,
        "engaged_at": _datetime_to_iso(e.engaged_at) if e.engaged_at else None,
        "details": dict(e.details),
    }


def _emergency_from_json(d: dict[str, Any]) -> EmergencyState:
    return EmergencyState(
        name=EmergencyStateName(d["name"]),
        trigger=EmergencyTrigger(d["trigger"]) if d.get("trigger") else None,
        engaged_at=_iso_to_datetime(d["engaged_at"]) if d.get("engaged_at") else None,
        details=dict(d.get("details", {})),
    )


def _serialise(snapshot: RiskStateSnapshot) -> dict[str, Any]:
    return {
        "schema_version": _SCHEMA_VERSION,
        "equity_high_water_mark": _decimal_to_str(snapshot.equity_high_water_mark),
        "daily_pnl": _decimal_to_str(snapshot.daily_pnl),
        "weekly_pnl": _decimal_to_str(snapshot.weekly_pnl),
        "monthly_pnl": _decimal_to_str(snapshot.monthly_pnl),
        "daily_boundary_at": _datetime_to_iso(snapshot.daily_boundary_at),
        "weekly_boundary_at": _datetime_to_iso(snapshot.weekly_boundary_at),
        "monthly_boundary_at": _datetime_to_iso(snapshot.monthly_boundary_at),
        "consecutive_losses": snapshot.consecutive_losses,
        "open_positions": [_open_position_to_json(p) for p in snapshot.open_positions],
        "pending_reservations": [_reservation_to_json(r) for r in snapshot.pending_reservations],
        "emergency_state": _emergency_to_json(snapshot.emergency_state),
        "saved_at": _datetime_to_iso(snapshot.saved_at),
    }


def _deserialise(payload: dict[str, Any]) -> RiskStateSnapshot:
    version = payload.get("schema_version")
    if version != _SCHEMA_VERSION:
        raise PersistenceCorruptedError(
            f"unsupported schema_version: got {version}, expected {_SCHEMA_VERSION}"
        )
    return RiskStateSnapshot(
        equity_high_water_mark=_str_to_decimal(payload["equity_high_water_mark"]),
        daily_pnl=_str_to_decimal(payload["daily_pnl"]),
        weekly_pnl=_str_to_decimal(payload["weekly_pnl"]),
        monthly_pnl=_str_to_decimal(payload["monthly_pnl"]),
        daily_boundary_at=_iso_to_datetime(payload["daily_boundary_at"]),
        weekly_boundary_at=_iso_to_datetime(payload["weekly_boundary_at"]),
        monthly_boundary_at=_iso_to_datetime(payload["monthly_boundary_at"]),
        consecutive_losses=int(payload["consecutive_losses"]),
        open_positions=tuple(
            _open_position_from_json(p) for p in payload.get("open_positions", [])
        ),
        pending_reservations=tuple(
            _reservation_from_json(r) for r in payload.get("pending_reservations", [])
        ),
        emergency_state=_emergency_from_json(payload["emergency_state"]),
        saved_at=_iso_to_datetime(payload["saved_at"]),
    )


def _payload_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class FileBasedRiskStatePersistence(RiskStatePersistence):
    """Atomic file-based persistence using temp-file + rename.

    Algorithm:

    1. Serialise snapshot → ``payload`` dict + integrity hash.
    2. Write ``{"payload": payload, "hash": sha256_hex}`` to a temporary
       file in the same directory.
    3. ``fsync`` the temp file, then atomically ``rename`` it over the
       destination — atomic on POSIX file systems.
    4. On load, recompute the hash from ``payload`` and compare with the
       stored hash.  Mismatch → :class:`PersistenceCorruptedError`.

    Args:
        path: Filesystem path to the snapshot file.  Parent directory must
            exist.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._path = Path(path)
        if not self._path.parent.exists():
            raise PersistenceError(
                f"parent directory does not exist: {self._path.parent}",
                path=str(self._path),
            )

    async def save(self, snapshot: RiskStateSnapshot) -> None:
        payload = _serialise(snapshot)
        wrapped = {"payload": payload, "hash": _payload_hash(payload)}
        try:
            self._atomic_write(wrapped)
        except OSError as exc:
            raise PersistenceError(
                f"failed to write snapshot: {exc}", path=str(self._path)
            ) from exc

    async def load(self) -> RiskStateSnapshot | None:
        if not self._path.exists():
            return None
        try:
            raw = self._path.read_text(encoding="utf-8")
        except OSError as exc:
            raise PersistenceError(f"failed to read snapshot: {exc}", path=str(self._path)) from exc

        try:
            wrapped = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise PersistenceCorruptedError(
                f"snapshot is not valid JSON: {exc}", path=str(self._path)
            ) from exc

        if not isinstance(wrapped, dict) or "payload" not in wrapped or "hash" not in wrapped:
            raise PersistenceCorruptedError(
                "snapshot missing payload/hash wrapper", path=str(self._path)
            )
        payload = wrapped["payload"]
        stored_hash = wrapped["hash"]
        if _payload_hash(payload) != stored_hash:
            raise PersistenceCorruptedError(
                "snapshot integrity hash mismatch", path=str(self._path)
            )
        return _deserialise(payload)

    def _atomic_write(self, wrapped: dict[str, Any]) -> None:
        directory = self._path.parent
        fd, tmp_path = tempfile.mkstemp(prefix=self._path.name + ".tmp.", dir=str(directory))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(wrapped, f, sort_keys=True, separators=(",", ":"))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self._path)
        except OSError:
            import contextlib

            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise


class InMemoryRiskStatePersistence(RiskStatePersistence):
    """Volatile persistence used only for tests.

    Loses state on restart; not suitable for production.
    """

    def __init__(self) -> None:
        self._snapshot: RiskStateSnapshot | None = None

    async def save(self, snapshot: RiskStateSnapshot) -> None:
        self._snapshot = snapshot

    async def load(self) -> RiskStateSnapshot | None:
        return self._snapshot
