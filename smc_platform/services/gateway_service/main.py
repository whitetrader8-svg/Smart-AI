"""Uvicorn entrypoint for the live trading gateway."""

from __future__ import annotations

import uvicorn

from smc_platform.services.gateway_service.app import create_app
from smc_platform.services.gateway_service.config import load_live_config


def main(config_path: str, *, host: str | None = None, port: int | None = None) -> None:
    """Run the live gateway with uvicorn.

    Args:
        config_path: Path to the live-trading TOML preset.
        host: Optional bind-host override.
        port: Optional bind-port override.
    """
    from pathlib import Path

    config = load_live_config(Path(config_path))
    app = create_app(config)
    uvicorn.run(
        app,
        host=host or config.gateway.host,
        port=port or config.gateway.port,
        log_level="info",
    )
