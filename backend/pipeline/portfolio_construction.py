"""
Pipeline Layer 3: Portfolio Construction
==========================================
Inspired by QuantConnect/Lean's Portfolio Construction Model.

This module takes Alpha Insights and determines the target portfolio
weights / position sizes. It wraps the existing Kelly Criterion logic
from RiskGuard and adds multi-strategy weight allocation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger("Pipeline.Portfolio")


@dataclass
class PortfolioTarget:
    """
    A desired portfolio position for a given symbol.
    The Execution Model will translate this into concrete orders.
    """
    symbol: str
    side: str                  # "buy" or "sell"
    target_margin_usd: float   # Dollar amount to allocate
    target_amount: float       # Amount in base currency (e.g. BTC)
    confidence: float          # From the alpha insight
    source: str                # Alpha source traceability
    timestamp: float = 0.0

    # Rich context passed through the pipeline
    explanation: str = ""
    rationale: str = ""
    regime: str = "baseline"
    deployment_profile: str = "conservative"


class PortfolioConstruction:
    """
    Layer 3 — Portfolio Construction

    Responsibilities:
      1. Translate Alpha Insights into target positions
      2. Apply Kelly Criterion sizing (wraps existing RiskGuard.calculate_kelly_position_size)
      3. Multi-strategy weight allocation (for future multi-alpha expansion)
      4. Enforce portfolio-level constraints (max concentration, max leverage)
    """

    def __init__(
        self,
        risk_guard=None,
        max_concentration: float = 1.0,     # Max fraction of capital in one asset
        max_simultaneous_positions: int = 3,
        kelly_fraction: float = 0.25,       # Quarter-Kelly by default (matches existing)
        default_win_rate: float = 0.55,
        default_win_loss_ratio: float = 1.5,
    ):
        self.risk_guard = risk_guard
        self.max_concentration = max_concentration
        self.max_simultaneous_positions = max_simultaneous_positions
        self.kelly_fraction = kelly_fraction
        self.default_win_rate = default_win_rate
        self.default_win_loss_ratio = default_win_loss_ratio
        self._active_targets: List[PortfolioTarget] = []

        logger.info(
            "PortfolioConstruction initialized: kelly=%.0f%% max_conc=%.0f%% max_pos=%d",
            kelly_fraction * 100,
            max_concentration * 100,
            max_simultaneous_positions,
        )

    def construct(
        self,
        insight,   # pipeline.alpha_model.Insight
        current_price: float,
        current_capital: Optional[float] = None,
        regime: str = "baseline",
        deployment_profile: str = "conservative",
    ) -> Optional[PortfolioTarget]:
        """
        Given a blended alpha Insight, compute the target portfolio position.

        This is the core translation layer: Alpha Signal → Dollar Sizing.
        """
        from pipeline.alpha_model import InsightDirection

        if insight.direction == InsightDirection.FLAT:
            logger.debug("Insight is FLAT — no target generated.")
            return None

        side = "buy" if insight.direction == InsightDirection.UP else "sell"

        # --- Position Sizing via Kelly Criterion ---
        capital = current_capital
        if capital is None and self.risk_guard is not None:
            capital = self.risk_guard.current_capital
        if capital is None:
            capital = 100_000.0

        if self.risk_guard is not None:
            target_margin = self.risk_guard.calculate_kelly_position_size(
                win_rate=self.default_win_rate,
                win_loss_ratio=self.default_win_loss_ratio,
                signal_confidence=insight.signal_score,
            )
        else:
            # Fallback: simple fraction-of-capital sizing
            fraction = self.kelly_fraction * abs(insight.signal_score)
            fraction = min(fraction, 0.05)  # Hard cap at 5% per trade
            target_margin = capital * fraction

        # Enforce minimum notional
        if target_margin < 10.0:
            logger.debug("Target margin $%.2f below minimum notional, skipping.", target_margin)
            return None

        # Enforce concentration limit
        max_allowed = capital * self.max_concentration
        target_margin = min(target_margin, max_allowed)

        # Compute amount in base currency
        if current_price > 0:
            target_amount = target_margin / current_price
        else:
            target_amount = 0.0

        target = PortfolioTarget(
            symbol=insight.symbol,
            side=side,
            target_margin_usd=target_margin,
            target_amount=target_amount,
            confidence=insight.confidence,
            source=insight.source,
            timestamp=time.time(),
            explanation=insight.explanation,
            rationale=insight.rationale,
            regime=regime,
            deployment_profile=deployment_profile,
        )
        self._active_targets.append(target)

        logger.info(
            "Portfolio target: %s %s $%.2f (%.6f) confidence=%.2f regime=%s",
            side.upper(),
            insight.symbol,
            target_margin,
            target_amount,
            insight.confidence,
            regime,
        )
        return target

    @property
    def active_targets(self) -> List[PortfolioTarget]:
        return list(self._active_targets)

    def clear_targets(self) -> None:
        self._active_targets.clear()
