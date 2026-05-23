"""Structure Memory tables — events / snapshots / fired_signals.

Revision ID: 001_structure_memory
Revises:
Create Date: 2026-05-23

Schema rationale
----------------
- ``events``: append-only event log, ordered per-symbol via monotonic ``offset``.
  ``event_id`` UNIQUE provides at-most-once persistence semantics (idempotency).
- ``snapshots``: periodic cache snapshots; ``last_event_offset`` links each
  snapshot to the highest event offset reflected in it (for replay-on-restore).
- ``fired_signals``: idempotent signal-emission ledger; ``idempotency_key``
  UNIQUE enables atomic check-and-record without an explicit SELECT.

All timestamps use ``TIMESTAMP WITH TIME ZONE`` (TIMESTAMPTZ) per project rules.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# ── Alembic identifiers ──────────────────────────────────────────────────────

revision = "001_structure_memory"
down_revision: str | None = None
branch_labels: tuple[str, ...] | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.create_table(
        "events",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("timeframe", sa.String(length=8), nullable=False),
        sa.Column("event_type", sa.String(length=32), nullable=False),
        sa.Column("event_id", sa.String(length=128), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        sa.Column("offset", sa.BigInteger(), nullable=False),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("NOW()"),
        ),
        sa.UniqueConstraint("event_id", name="uq_events_event_id"),
    )
    op.create_index("ix_events_symbol_offset", "events", ["symbol", "offset"], unique=False)

    op.create_table(
        "snapshots",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("snapshot_id", sa.String(length=64), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        sa.Column("last_event_offset", sa.BigInteger(), nullable=False),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("NOW()"),
        ),
        sa.UniqueConstraint("snapshot_id", name="uq_snapshots_snapshot_id"),
    )
    op.create_index(
        "ix_snapshots_symbol_created_at_desc",
        "snapshots",
        ["symbol", sa.text("created_at DESC")],
        unique=False,
    )

    op.create_table(
        "fired_signals",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("structure_id", sa.String(length=128), nullable=False),
        sa.Column("direction", sa.String(length=8), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("fired_at", sa.TIMESTAMP(timezone=True), nullable=False),
        sa.UniqueConstraint("idempotency_key", name="uq_fired_signals_idempotency_key"),
    )
    op.create_index(
        "ix_fired_signals_symbol_fired_at_desc",
        "fired_signals",
        ["symbol", sa.text("fired_at DESC")],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_fired_signals_symbol_fired_at_desc", table_name="fired_signals")
    op.drop_table("fired_signals")
    op.drop_index("ix_snapshots_symbol_created_at_desc", table_name="snapshots")
    op.drop_table("snapshots")
    op.drop_index("ix_events_symbol_offset", table_name="events")
    op.drop_table("events")
