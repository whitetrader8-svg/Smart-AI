# mypy: ignore-errors
"""CLI: download historical klines from Binance and save to JSON.

Usage:
    python -m tools.download_binance_data \
        --symbol BTCUSDT --tf 15m \
        --start 2023-01-01 --end 2024-01-01 \
        --out data/btc_15m_2023.json

If Binance is unreachable, the run aborts with a clear error.  Use the
synthetic-data fallback in ``tools/run_backtest.py`` to proceed offline.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, datetime
from pathlib import Path

from smc_platform.services.backtest_service import BinanceDataLoader
from smc_platform.services.backtest_service.exceptions import DataLoadError


def _parse_date(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=UTC)


async def _run(args: argparse.Namespace) -> int:
    loader = BinanceDataLoader()
    try:
        print(f"Fetching {args.symbol} {args.tf} {args.start.date()} → {args.end.date()} ...")
        candles = await loader.load(args.symbol, args.tf, args.start, args.end)
        print(f"  Got {len(candles):,} candles")
        out = Path(args.out)
        await loader.save_to_file(candles, out)
        print(f"  Saved → {out}  ({out.stat().st_size:,} bytes)")
        return 0
    except DataLoadError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    finally:
        await loader.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True, help="e.g. BTCUSDT")
    parser.add_argument("--tf", required=True, help="e.g. 15m")
    parser.add_argument("--start", required=True, type=_parse_date, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, type=_parse_date, help="YYYY-MM-DD")
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
