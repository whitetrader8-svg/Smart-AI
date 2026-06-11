#!/usr/bin/env python3
"""CLI: start the live TradingView → Bybit gateway.

Usage:
    export TV_WEBHOOK_PASSPHRASE=your-secret
    export BYBIT_API_KEY=...
    export BYBIT_API_SECRET=...
    python -m tools.run_live --config configs/live_trading.toml
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the SMC live trading gateway")
    parser.add_argument(
        "--config",
        default="configs/live_trading.toml",
        help="Path to live-trading TOML preset",
    )
    parser.add_argument("--host", default=None, help="Override bind host")
    parser.add_argument("--port", type=int, default=None, help="Override bind port")
    args = parser.parse_args()

    from smc_platform.services.gateway_service.main import main as run_gateway

    try:
        run_gateway(args.config, host=args.host, port=args.port)
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
