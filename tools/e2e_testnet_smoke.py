#!/usr/bin/env python3
"""E2E smoke test: TradingView webhook path → Bybit testnet fill.

Validates the Iter 8 live pipeline against a real Bybit testnet account:

1. Webhook / alert ingress → EXECUTING (202 in HTTP mode)
2. Signal Engine emits TradingSignal (signal_id present)
3. RiskManager approves → reservation_id + sized order
4. BybitBrokerProvider places protected market order on testnet
5. Private WebSocket drives fill confirmation in OrderManager
6. RiskManager.confirm_executed() closes the reservation loop
7. Open position on Bybit with takeProfit / stopLoss attached

Usage (direct — no HTTP server):

    export BYBIT_API_KEY=<testnet key>
    export BYBIT_API_SECRET=<testnet secret>
    export TV_WEBHOOK_PASSPHRASE=<any string>
    python -m tools.e2e_testnet_smoke --config configs/live_trading.toml

Usage (webhook — server must already be running):

    python -m tools.run_live --config configs/live_trading.toml
    python -m tools.e2e_testnet_smoke --config configs/live_trading.toml \\
        --mode webhook --base-url http://127.0.0.1:8080

Optional connectivity-only check (no order placement):

    python -m tools.e2e_testnet_smoke --config configs/live_trading.toml --ping-only
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from smc_platform.services.execution_service.config import ExecutionConfig
from smc_platform.services.execution_service.providers.bybit.rest import BybitRestClient
from smc_platform.services.gateway_service.config import load_live_config
from smc_platform.services.gateway_service.dto import PineAlertPayload
from smc_platform.services.gateway_service.orchestrator import (
    LiveTradingOrchestrator,
    build_orchestrator,
)
from smc_platform.shared.domain.enums import OrderStatus, PositionStatus

# Private-WS auth/subscribe completes asynchronously after orchestrator.start().
_WS_CONNECT_TIMEOUT_SECONDS = 10.0
_WS_POLL_INTERVAL_SECONDS = 0.25


def _utc_now() -> datetime:
    return datetime.now(UTC)


async def _wait_broker_connected(orchestrator: LiveTradingOrchestrator) -> None:
    """Poll until the broker WS reports connected or the timeout elapses."""
    deadline = time.monotonic() + _WS_CONNECT_TIMEOUT_SECONDS
    while not orchestrator.broker_connected and time.monotonic() < deadline:
        await asyncio.sleep(_WS_POLL_INTERVAL_SECONDS)


def _mark_checklist_row(step: int, label: str, ok: bool, detail: str) -> None:
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {step}. {label}: {detail}")


async def _fetch_mark_price(rest: BybitRestClient, symbol: str) -> Decimal:
    result = await rest.get(
        "/v5/market/tickers",
        {"category": "linear", "symbol": symbol},
        signed=False,
    )
    items = result.get("list", [])
    if not items:
        raise RuntimeError(f"no ticker data for {symbol}")
    mark = items[0].get("markPrice") or items[0].get("lastPrice")
    if mark is None:
        raise RuntimeError(f"ticker missing markPrice for {symbol}")
    return Decimal(str(mark))


def _build_alert(
    *,
    passphrase: str,
    symbol: str,
    mark: Decimal,
    alert_id: str,
) -> PineAlertPayload:
    """Craft a bullish OB alert around the live mark that should pass scoring."""
    atr = max(mark * Decimal("0.02"), Decimal("100"))
    zone_half = atr * Decimal("0.4")
    price_low = mark - zone_half
    price_high = mark + zone_half * Decimal("0.5")
    current_price = price_low + (price_high - price_low) * Decimal("0.6")
    now = _utc_now()
    tf = "15m"
    formed_ns = str(int(now.timestamp() * 1000) - 900_000)
    return PineAlertPayload(
        passphrase=passphrase,
        alert_id=alert_id,
        symbol=symbol,
        timeframe=tf,
        event_type="OB_BULL",
        formed_at=now,
        confirmed_at=now,
        current_price=current_price,
        current_atr=atr,
        structure_id=f"OB_BULL:{symbol}:{tf}:{formed_ns}",
        price_high=price_high,
        price_low=price_low,
        impulse_atr_ratio=Decimal("2.5"),
        originated_bos_id=f"BOS_BULL:{symbol}:{tf}:{formed_ns}",
    )


async def _position_tpsl(
    rest: BybitRestClient,
    symbol: str,
) -> tuple[Decimal | None, Decimal | None]:
    """Read raw takeProfit/stopLoss from Bybit position list."""
    result = await rest.get(
        "/v5/position/list",
        {"category": "linear", "symbol": symbol},
    )
    for item in result.get("list", []):
        size = Decimal(str(item.get("size") or "0"))
        if size <= 0:
            continue
        tp_raw = item.get("takeProfit")
        sl_raw = item.get("stopLoss")
        tp = Decimal(str(tp_raw)) if tp_raw and str(tp_raw) != "0" else None
        sl = Decimal(str(sl_raw)) if sl_raw and str(sl_raw) != "0" else None
        return tp, sl
    return None, None


async def _run_ping(config_path: Path) -> int:
    config = load_live_config(config_path)
    exec_cfg = ExecutionConfig.from_env(
        **config.execution.model_dump(exclude={"api_key", "api_secret"})
    )
    rest = BybitRestClient(exec_cfg)
    try:
        latency_ms = await rest.ping()
        balance = await rest.get(
            "/v5/account/wallet-balance",
            {"accountType": "UNIFIED"},
        )
        print(f"Bybit testnet ping OK ({latency_ms:.1f} ms)")
        coins = balance.get("list", [{}])[0].get("coin", [])
        usdt = next((c for c in coins if c.get("coin") == "USDT"), None)
        if usdt:
            print(f"USDT walletBalance: {usdt.get('walletBalance')}")
        mark = await _fetch_mark_price(rest, config.initial_symbol)
        print(f"{config.initial_symbol} mark: {mark}")
        return 0
    finally:
        await rest.aclose()


async def _run_direct(config_path: Path, *, wait_seconds: float) -> int:
    config = load_live_config(config_path)
    passphrase = config.gateway.webhook_passphrase.get_secret_value()
    symbol = config.initial_symbol
    alert_id = f"e2e-{uuid.uuid4().hex[:12]}"

    exec_cfg = ExecutionConfig.from_env(
        **config.execution.model_dump(exclude={"api_key", "api_secret"})
    )
    rest = BybitRestClient(exec_cfg)

    mark = await _fetch_mark_price(rest, symbol)
    alert = _build_alert(passphrase=passphrase, symbol=symbol, mark=mark, alert_id=alert_id)

    orchestrator = build_orchestrator(config)
    failures = 0

    try:
        await orchestrator.start()
        await _wait_broker_connected(orchestrator)
        _mark_checklist_row(
            0,
            "Broker WS connected",
            orchestrator.broker_connected,
            f"broker_connected={orchestrator.broker_connected}",
        )
        if not orchestrator.broker_connected:
            failures += 1

        result = await orchestrator.handle_alert(alert)
        step1_ok = result.outcome == "EXECUTING"
        _mark_checklist_row(
            1,
            "Alert accepted → EXECUTING",
            step1_ok,
            f"outcome={result.outcome}, reject={result.reject_reason}",
        )
        if not step1_ok:
            failures += 1
            return failures

        step2_ok = result.signal_id is not None
        _mark_checklist_row(
            2,
            "Signal Engine → TradingSignal",
            step2_ok,
            f"signal_id={result.signal_id}",
        )
        if not step2_ok:
            failures += 1

        step3_ok = result.reservation_id is not None
        _mark_checklist_row(
            3,
            "RiskManager approved → reservation",
            step3_ok,
            f"reservation_id={result.reservation_id}",
        )
        if not step3_ok:
            failures += 1

        deadline = time.monotonic() + wait_seconds
        client_order_id = result.reservation_id or ""
        tracked = orchestrator.execution.order_manager.get(client_order_id)
        while time.monotonic() < deadline:
            await orchestrator.wait_for_background_tasks()
            tracked = orchestrator.execution.order_manager.get(client_order_id)
            if tracked is not None and tracked.status == OrderStatus.FILLED:
                break
            if tracked is not None and tracked.status in {
                OrderStatus.REJECTED,
                OrderStatus.CANCELLED,
            }:
                break
            await asyncio.sleep(0.25)

        tracked = orchestrator.execution.order_manager.get(client_order_id)
        open_tracked = orchestrator.execution.order_manager.open_orders()

        step4_ok = tracked is not None and tracked.broker_order_id is not None
        _mark_checklist_row(
            4,
            "Order submitted to Bybit testnet",
            step4_ok,
            f"broker_order_id={tracked.broker_order_id if tracked else None}",
        )
        if not step4_ok:
            failures += 1

        step5_ok = tracked is not None and tracked.status == OrderStatus.FILLED
        _mark_checklist_row(
            5,
            "WebSocket fill → terminal FILLED",
            step5_ok,
            f"status={tracked.status if tracked else None}, open={len(open_tracked)}",
        )
        if not step5_ok:
            failures += 1

        broker = orchestrator._broker  # orchestrator has no public broker accessor
        broker_positions = await broker.get_positions(symbol)
        open_broker = [
            p for p in broker_positions if p.status == PositionStatus.OPEN and p.quantity > 0
        ]
        step6_ok = len(open_broker) > 0
        _mark_checklist_row(
            6,
            "confirm_executed → broker position open",
            step6_ok,
            f"open_positions={len(open_broker)}",
        )
        if not step6_ok:
            failures += 1

        tp, sl = await _position_tpsl(rest, symbol)
        step7_ok = tp is not None and sl is not None
        _mark_checklist_row(
            7,
            "Position SL/TP on Bybit",
            step7_ok,
            f"takeProfit={tp}, stopLoss={sl}",
        )
        if not step7_ok:
            failures += 1

        print()
        if failures == 0:
            print("E2E SMOKE: ALL CHECKS PASSED")
            return 0
        print(f"E2E SMOKE: {failures} check(s) FAILED")
        return 1
    finally:
        await orchestrator.shutdown()
        await rest.aclose()


async def _run_webhook(config_path: Path, base_url: str, *, wait_seconds: float) -> int:
    config = load_live_config(config_path)
    passphrase = config.gateway.webhook_passphrase.get_secret_value()
    symbol = config.initial_symbol
    alert_id = f"e2e-{uuid.uuid4().hex[:12]}"

    exec_cfg = ExecutionConfig.from_env(
        **config.execution.model_dump(exclude={"api_key", "api_secret"})
    )
    rest = BybitRestClient(exec_cfg)
    failures = 0

    try:
        mark = await _fetch_mark_price(rest, symbol)
        alert = _build_alert(passphrase=passphrase, symbol=symbol, mark=mark, alert_id=alert_id)
        body = alert.model_dump(mode="json")
        for key in ("formed_at", "confirmed_at"):
            body[key] = alert.formed_at.isoformat().replace("+00:00", "Z")

        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
            health = await client.get("/health")
            health_ok = health.status_code == 200 and health.json().get("broker_connected")
            _mark_checklist_row(
                0,
                "Health + broker WS",
                health_ok,
                health.text,
            )
            if not health_ok:
                failures += 1

            response = await client.post("/webhook/tradingview", json=body)
            step1_ok = response.status_code == 202
            payload: dict[str, Any] = response.json() if response.content else {}
            _mark_checklist_row(
                1,
                "Webhook → 202 accepted",
                step1_ok,
                f"status={response.status_code}, body={payload}",
            )
            if not step1_ok:
                failures += 1
                return failures

            step2_ok = payload.get("signal_id") is not None
            _mark_checklist_row(
                2,
                "Signal Engine → TradingSignal",
                step2_ok,
                f"signal_id={payload.get('signal_id')}",
            )
            step3_ok = payload.get("reservation_id") is not None
            _mark_checklist_row(
                3,
                "RiskManager approved",
                step3_ok,
                f"reservation_id={payload.get('reservation_id')}",
            )

        deadline = time.monotonic() + wait_seconds
        tp: Decimal | None = None
        sl: Decimal | None = None
        while time.monotonic() < deadline:
            tp, sl = await _position_tpsl(rest, symbol)
            if tp is not None and sl is not None:
                break
            await asyncio.sleep(1.0)

        broker_positions = await rest.get(
            "/v5/position/list",
            {"category": "linear", "symbol": symbol},
        )
        open_count = sum(
            1
            for item in broker_positions.get("list", [])
            if Decimal(str(item.get("size") or "0")) > 0
        )

        _mark_checklist_row(
            4,
            "Bybit order / fill (poll position)",
            open_count > 0,
            f"open_positions={open_count}",
        )
        _mark_checklist_row(
            5,
            "Fill confirmation (position visible)",
            open_count > 0,
            "inferred from open position",
        )
        _mark_checklist_row(
            6,
            "Risk loop closed (position open on broker)",
            open_count > 0,
            f"open_positions={open_count}",
        )
        step7_ok = tp is not None and sl is not None
        _mark_checklist_row(
            7,
            "Position SL/TP on Bybit",
            step7_ok,
            f"takeProfit={tp}, stopLoss={sl}",
        )

        if not step2_ok:
            failures += 1
        if not step3_ok:
            failures += 1
        if open_count == 0:
            failures += 1
        if not step7_ok:
            failures += 1

        print()
        if failures == 0:
            print("E2E SMOKE (webhook): ALL CHECKS PASSED")
            return 0
        print(f"E2E SMOKE (webhook): {failures} check(s) FAILED")
        return 1
    finally:
        await rest.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description="E2E smoke test — live pipeline on Bybit testnet")
    parser.add_argument(
        "--config",
        default="configs/live_trading.toml",
        help="Live trading TOML preset",
    )
    parser.add_argument(
        "--mode",
        choices=("direct", "webhook"),
        default="direct",
        help="direct = in-process orchestrator; webhook = POST to running server",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080",
        help="Gateway base URL for webhook mode",
    )
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=45.0,
        help="Max seconds to wait for fill + SL/TP on position",
    )
    parser.add_argument(
        "--ping-only",
        action="store_true",
        help="Only ping Bybit testnet and print balance (no order)",
    )
    args = parser.parse_args()
    config_path = Path(args.config)

    try:
        if args.ping_only:
            return asyncio.run(_run_ping(config_path))
        if args.mode == "webhook":
            return asyncio.run(
                _run_webhook(config_path, args.base_url, wait_seconds=args.wait_seconds)
            )
        return asyncio.run(_run_direct(config_path, wait_seconds=args.wait_seconds))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
