"""Shared annotated types for domain models."""
from datetime import UTC, datetime
from typing import Annotated

from pydantic import AfterValidator


def _require_utc(v: datetime) -> datetime:
    if v.tzinfo is None:
        raise ValueError("datetime must be timezone-aware (UTC)")
    return v.astimezone(UTC)


UTCDatetime = Annotated[datetime, AfterValidator(_require_utc)]
