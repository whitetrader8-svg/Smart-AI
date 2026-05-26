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
from enum import StrEnum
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

_SCHEMA_VERSION = 2


class BootstrapMode(StrEnum):
    """Bootstrap mode for :class:`RiskStateTracker` initialisation (R1).

    * ``FRESH``: clean start; peak_equity = initial_equity at boot.
    * ``RESTORE``: snapshot is at current schema version with peak_equity
      explicitly persisted; restore as-is.
    * ``MIGRATION``: snapshot is at an older schema version lacking
      peak_equity_at; peak_equity = max(current_equity, snapshot.peak)
      with audit-log WARNING.
    """

    FRESH = "FRESH"
    RESTORE = "RESTORE"
    MIGRATION = "MIGRATION"


class RiskStateSnapshot:
    """Serialisable risk-state payload (schema v2).

    Plain attribute-bag rather than a Pydantic model because the persistence
    layer needs full control over serialisation (custom Decimal/datetime
    handling, hash embedding).

    Attributes:
        equity_high_water_mark: Alias of ``peak_equity`` (kept for v1 compat).
        peak_equity: All-time peak equity.
        peak_equity_at: Timestamp of the peak (new in v2).
        daily_pnl, weekly_pnl, monthly_pnl: Realised P&L since boundaries.
        daily_boundary_at, weekly_boundary_at, monthly_boundary_at: UTC
            boundary timestamps the current P&L accumulators reset against.
        consecutive_losses: Count of consecutive losing closed trades.
        new_positions_today: Counter for daily new-positions limit (Q6).
        open_positions: Snapshot of in-memory ``OpenPositionRecord`` list.
        pending_reservations: Snapshot of pending reservations.
        emergency_state: Snapshot of emergency state.
        saved_at: When the snapshot was written.
        bootstrap_mode_on_load: Set by :meth:`load` to indicate whether the
            payload came from a v1 (MIGRATION) or v2 (RESTORE) file.  Not
            persisted; informational only.
    """

    __slots__ = (
        "bootstrap_mode_on_load",
        "consecutive_losses",
        "daily_boundary_at",
        "daily_pnl",
        "emergency_state",
        "equity_high_water_mark",
        "monthly_boundary_at",
        "monthly_pnl",
        "new_positions_today",
        "open_positions",
        "peak_equity",
        "peak_equity_at",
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
        peak_equity: Decimal | None = None,
        peak_equity_at: datetime | None = None,
        new_positions_today: int = 0,
        bootstrap_mode_on_load: BootstrapMode = BootstrapMode.RESTORE,
    ) -> None:
        # ``equity_high_water_mark`` and ``peak_equity`` are unified; accept
        # either, prefer explicit peak_equity if given.
        self.peak_equity = peak_equity if peak_equity is not None else equity_high_water_mark
        self.equity_high_water_mark = self.peak_equity
        self.peak_equity_at = peak_equity_at if peak_equity_at is not None else saved_at
        self.daily_pnl = daily_pnl
        self.weekly_pnl = weekly_pnl
        self.monthly_pnl = monthly_pnl
        self.daily_boundary_at = daily_boundary_at
        self.weekly_boundary_at = weekly_boundary_at
        self.monthly_boundary_at = monthly_boundary_at
        self.consecutive_losses = consecutive_losses
        self.new_positions_today = new_positions_today
        self.open_positions = open_positions
        self.pending_reservations = pending_reservations
        self.emergency_state = emergency_state
        self.saved_at = saved_at
        self.bootstrap_mode_on_load = bootstrap_mode_on_load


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
    # Persist using both old (v1 compat) and new (v2 canonical) names.
    return {
        # v2 canonical
        "halt_level": e.halt_level.value,
        "triggered_by": [t.value for t in e.triggered_by],
        "state_since": _datetime_to_iso(e.state_since) if e.state_since else None,
        "auto_reset_at": _datetime_to_iso(e.auto_reset_at) if e.auto_reset_at else None,
        # v1 compat (so v1-only readers don't crash)
        "name": e.halt_level.value,
        "trigger": e.triggered_by[0].value if e.triggered_by else None,
        "engaged_at": _datetime_to_iso(e.state_since) if e.state_since else None,
        "details": dict(e.details),
    }


def _emergency_from_json(d: dict[str, Any]) -> EmergencyState:
    # Prefer v2 canonical fields; fall back to v1 names for migration.
    halt_level = EmergencyStateName(d.get("halt_level") or d["name"])
    triggered_by_list = d.get("triggered_by")
    triggered_by: tuple[EmergencyTrigger, ...]
    if triggered_by_list is None:
        # v1: at most one trigger
        triggered_by = (EmergencyTrigger(d["trigger"]),) if d.get("trigger") else ()
    else:
        triggered_by = tuple(EmergencyTrigger(t) for t in triggered_by_list)
    state_since_raw = d.get("state_since") or d.get("engaged_at")
    state_since = _iso_to_datetime(state_since_raw) if state_since_raw else None
    auto_reset_raw = d.get("auto_reset_at")
    auto_reset_at = _iso_to_datetime(auto_reset_raw) if auto_reset_raw else None
    return EmergencyState(
        halt_level=halt_level,
        triggered_by=triggered_by,
        state_since=state_since,
        auto_reset_at=auto_reset_at,
        details=dict(d.get("details", {})),
    )


def _serialise(snapshot: RiskStateSnapshot) -> dict[str, Any]:
    return {
        "schema_version": _SCHEMA_VERSION,
        "peak_equity": _decimal_to_str(snapshot.peak_equity),
        "peak_equity_at": _datetime_to_iso(snapshot.peak_equity_at),
        # ``equity_high_water_mark`` kept under both keys for forward-compat
        # readers that haven't been bumped.
        "equity_high_water_mark": _decimal_to_str(snapshot.peak_equity),
        "daily_pnl": _decimal_to_str(snapshot.daily_pnl),
        "weekly_pnl": _decimal_to_str(snapshot.weekly_pnl),
        "monthly_pnl": _decimal_to_str(snapshot.monthly_pnl),
        "daily_boundary_at": _datetime_to_iso(snapshot.daily_boundary_at),
        "weekly_boundary_at": _datetime_to_iso(snapshot.weekly_boundary_at),
        "monthly_boundary_at": _datetime_to_iso(snapshot.monthly_boundary_at),
        "consecutive_losses": snapshot.consecutive_losses,
        "new_positions_today": snapshot.new_positions_today,
        "open_positions": [_open_position_to_json(p) for p in snapshot.open_positions],
        "pending_reservations": [_reservation_to_json(r) for r in snapshot.pending_reservations],
        "emergency_state": _emergency_to_json(snapshot.emergency_state),
        "saved_at": _datetime_to_iso(snapshot.saved_at),
    }


def _deserialise(payload: dict[str, Any]) -> RiskStateSnapshot:
    """Restore a snapshot.  Accepts v1 (migration) and v2 (restore)."""
    version = payload.get("schema_version")
    if version not in (1, 2):
        raise PersistenceCorruptedError(
            f"unsupported schema_version: got {version}, expected 1 or 2"
        )

    # Common fields (present in both versions).
    hwm = _str_to_decimal(payload["equity_high_water_mark"])
    saved_at = _iso_to_datetime(payload["saved_at"])

    if version == 2:
        peak_equity = _str_to_decimal(payload.get("peak_equity", payload["equity_high_water_mark"]))
        peak_at = _iso_to_datetime(payload["peak_equity_at"])
        new_today = int(payload.get("new_positions_today", 0))
        bootstrap = BootstrapMode.RESTORE
    else:
        # v1: no peak_equity_at, no new_positions_today.  Migration mode.
        peak_equity = hwm
        peak_at = saved_at
        new_today = 0
        bootstrap = BootstrapMode.MIGRATION

    return RiskStateSnapshot(
        equity_high_water_mark=hwm,
        peak_equity=peak_equity,
        peak_equity_at=peak_at,
        daily_pnl=_str_to_decimal(payload["daily_pnl"]),
        weekly_pnl=_str_to_decimal(payload["weekly_pnl"]),
        monthly_pnl=_str_to_decimal(payload["monthly_pnl"]),
        daily_boundary_at=_iso_to_datetime(payload["daily_boundary_at"]),
        weekly_boundary_at=_iso_to_datetime(payload["weekly_boundary_at"]),
        monthly_boundary_at=_iso_to_datetime(payload["monthly_boundary_at"]),
        consecutive_losses=int(payload["consecutive_losses"]),
        new_positions_today=new_today,
        open_positions=tuple(
            _open_position_from_json(p) for p in payload.get("open_positions", [])
        ),
        pending_reservations=tuple(
            _reservation_from_json(r) for r in payload.get("pending_reservations", [])
        ),
        emergency_state=_emergency_from_json(payload["emergency_state"]),
        saved_at=saved_at,
        bootstrap_mode_on_load=bootstrap,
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
