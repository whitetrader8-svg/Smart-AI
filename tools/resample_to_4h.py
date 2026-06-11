# mypy: ignore-errors
"""Resample 15m research datasets to 4H OHLCV.

Aggregation matches ``pandas.DataFrame.resample("4h")`` on UTC-aligned
buckets — open=first, high=max, low=min, close=last, volume=sum — but is
implemented with ``decimal.Decimal`` over the raw string values so prices
never round-trip through float64 (project rule: no float for financial data).

Usage:
    python -m tools.resample_to_4h

Reads  data/research/<label>.json   (bull_2024q1 from data/btc_15m_2024-Q1.json)
Writes data/research/<label>_4h.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

_ROOT = Path(__file__).parent.parent
_DATA = _ROOT / "data"

_SOURCES: dict[str, Path] = {
    "bull_2024q1": _DATA / "btc_15m_2024-Q1.json",
    "bull_2023q4": _DATA / "research" / "bull_2023q4.json",
    "bear_2022q2": _DATA / "research" / "bear_2022q2.json",
    "sideways_2023q3": _DATA / "research" / "sideways_2023q3.json",
    "transition_2023q1": _DATA / "research" / "transition_2023q1.json",
}

_BUCKET_HOURS = 4


def _bucket_start(ts: datetime) -> datetime:
    """UTC-aligned 4h bucket start for a candle timestamp."""
    return ts.replace(
        hour=(ts.hour // _BUCKET_HOURS) * _BUCKET_HOURS, minute=0, second=0, microsecond=0
    )


def resample_file(src: Path, dst: Path) -> tuple[int, int]:
    """Resample one 15m JSON candle file to 4H.  Returns (bars_in, bars_out)."""
    rows = json.loads(src.read_text())

    buckets: dict[datetime, dict] = {}
    for row in rows:
        ts = datetime.fromisoformat(row["timestamp"])
        key = _bucket_start(ts)
        bucket = buckets.get(key)
        if bucket is None:
            buckets[key] = {
                "symbol": row["symbol"],
                "timeframe": "4h",
                "timestamp": key.isoformat(),
                "open": row["open"],
                "high": row["high"],
                "low": row["low"],
                "close": row["close"],
                "volume": Decimal(row["volume"]),
            }
        else:
            if Decimal(row["high"]) > Decimal(bucket["high"]):
                bucket["high"] = row["high"]
            if Decimal(row["low"]) < Decimal(bucket["low"]):
                bucket["low"] = row["low"]
            bucket["close"] = row["close"]  # rows are chronological — last wins
            bucket["volume"] += Decimal(row["volume"])

    out = []
    for key in sorted(buckets):
        bucket = buckets[key]
        bucket["volume"] = str(bucket["volume"])
        out.append(bucket)

    dst.write_text(json.dumps(out, indent=2))
    return len(rows), len(out)


def main() -> int:
    for label, src in _SOURCES.items():
        if not src.exists():
            print(f"ERROR: missing source {src}", file=sys.stderr)
            return 2
        dst = _DATA / "research" / f"{label}_4h.json"
        n_in, n_out = resample_file(src, dst)
        print(f"{label:<18} {n_in:>6} bars (15m) -> {n_out:>4} bars (4h)  -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
