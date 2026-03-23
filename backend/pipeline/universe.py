"""
Pipeline Layer 1: Universe Selection
=====================================
Inspired by QuantConnect/Lean's Universe Selection module.

Currently the system only trades BTC/USDT. This module provides a
future-proof interface for multi-asset expansion while wrapping the
existing single-asset logic transparently.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger("Pipeline.Universe")


@dataclass
class Asset:
    """Represents a tradeable instrument in the universe."""
    symbol: str
    exchange: str = "binance"
    market_type: str = "spot"
    is_active: bool = True
    min_notional_usd: float = 10.0
    min_order_amount: float = 0.0001
    tick_size: float = 0.1

    @property
    def base_currency(self) -> str:
        return self.symbol.split("/")[0] if "/" in self.symbol else self.symbol

    @property
    def quote_currency(self) -> str:
        return self.symbol.split("/")[1] if "/" in self.symbol else "USDT"


@dataclass
class UniverseSnapshot:
    """The current set of active assets after universe filtering."""
    assets: List[Asset] = field(default_factory=list)
    timestamp: float = 0.0

    @property
    def symbols(self) -> List[str]:
        return [a.symbol for a in self.assets]

    def get_asset(self, symbol: str) -> Optional[Asset]:
        for a in self.assets:
            if a.symbol == symbol:
                return a
        return None


class UniverseSelection:
    """
    Layer 1 — Universe Selection

    Determines which assets are eligible for trading.
    Default behavior: return BTC/USDT as the sole active asset
    (preserving existing system behavior exactly).

    Future expansion: add volume filters, correlation screens,
    or dynamic multi-coin selection.
    """

    def __init__(self, default_assets: Optional[List[Asset]] = None):
        if default_assets is not None:
            self._assets = default_assets
        else:
            # Preserve existing behavior: single BTC/USDT asset
            self._assets = [
                Asset(
                    symbol="BTC/USDT",
                    exchange="binance",
                    market_type="spot",
                    is_active=True,
                    min_notional_usd=10.0,
                    min_order_amount=0.0001,
                    tick_size=0.1,
                ),
            ]
        logger.info(
            "Universe initialized with %d asset(s): %s",
            len(self._assets),
            [a.symbol for a in self._assets],
        )

    def select(self, timestamp: float = 0.0) -> UniverseSnapshot:
        """
        Run the universe filter and return the current eligible assets.
        Override this method in subclasses for dynamic filtering.
        """
        active = [a for a in self._assets if a.is_active]
        return UniverseSnapshot(assets=active, timestamp=timestamp)

    def add_asset(self, asset: Asset) -> None:
        """Dynamically add an asset to the universe."""
        existing = [a for a in self._assets if a.symbol == asset.symbol]
        if existing:
            logger.warning("Asset %s already exists in universe, skipping.", asset.symbol)
            return
        self._assets.append(asset)
        logger.info("Added %s to universe.", asset.symbol)

    def remove_asset(self, symbol: str) -> None:
        """Soft-remove an asset by marking it inactive."""
        for a in self._assets:
            if a.symbol == symbol:
                a.is_active = False
                logger.info("Deactivated %s from universe.", symbol)
                return
