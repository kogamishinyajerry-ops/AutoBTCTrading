"""
Pipeline Layer 4: Execution Model
===================================
Inspired by QuantConnect/Lean's Execution Model.

This module wraps the existing TradeExecutor and PaperBroker logic,
translating PortfolioTargets into concrete order submissions.
It adds standardized pre-trade checks and order routing.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("Pipeline.Execution")


@dataclass
class OrderTicket:
    """
    Standardized order representation flowing through the pipeline.
    Bridges PortfolioTarget → TradeExecutor.execute_trade().
    """
    symbol: str
    side: str
    price: float
    amount: float
    margin_usd: float
    order_type: str = "limit"    # "limit" or "market"
    post_only: bool = True
    timestamp: float = 0.0
    source: str = ""
    confidence: float = 0.0
    explanation: str = ""
    rationale: str = ""

    # Populated after submission
    reports: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "pending"  # pending → submitted → filled/rejected


class ExecutionModel:
    """
    Layer 4 — Execution Model

    Responsibilities:
      1. Translate PortfolioTargets into limit order submissions
      2. Compute optimal limit prices from the live orderbook
      3. Delegate to the existing TradeExecutor for actual order lifecycle
      4. Aggregate execution reports for upstream pipeline stages

    This is an adapter that wraps `core.executor.TradeExecutor`
    without modifying its interface.
    """

    def __init__(
        self,
        executor=None,
        min_order_notional_usd: float = 10.0,
        min_order_amount_btc: float = 0.0001,
    ):
        """
        Args:
            executor: An instance of core.executor.TradeExecutor.
                      If None, execution is simulated (dry run).
        """
        self.executor = executor
        self.min_order_notional_usd = min_order_notional_usd
        self.min_order_amount_btc = min_order_amount_btc
        self._order_history: List[OrderTicket] = []

        logger.info(
            "ExecutionModel initialized: min_notional=$%.2f min_amount=%.8f executor=%s",
            min_order_notional_usd,
            min_order_amount_btc,
            "attached" if executor else "dry_run",
        )

    async def execute(
        self,
        target,  # pipeline.portfolio_construction.PortfolioTarget
        current_price: float,
        orderbook: dict,
    ) -> OrderTicket:
        """
        Execute a PortfolioTarget by delegating to TradeExecutor.

        This preserves the existing execution flow:
        TradeExecutor.execute_trade(signal_score, current_price, orderbook, explanation, rationale)
        """
        ticket = OrderTicket(
            symbol=target.symbol,
            side=target.side,
            price=current_price,
            amount=target.target_amount,
            margin_usd=target.target_margin_usd,
            timestamp=time.time(),
            source=target.source,
            confidence=target.confidence,
            explanation=target.explanation,
            rationale=target.rationale,
        )

        # --- Pre-flight checks ---
        if target.target_margin_usd < self.min_order_notional_usd:
            ticket.status = "rejected_min_notional"
            logger.info(
                "Order rejected: margin $%.2f < min $%.2f",
                target.target_margin_usd,
                self.min_order_notional_usd,
            )
            self._order_history.append(ticket)
            return ticket

        if target.target_amount < self.min_order_amount_btc:
            ticket.status = "rejected_min_amount"
            logger.info(
                "Order rejected: amount %.8f < min %.8f",
                target.target_amount,
                self.min_order_amount_btc,
            )
            self._order_history.append(ticket)
            return ticket

        # --- Delegate to existing TradeExecutor ---
        if self.executor is not None:
            try:
                # Reconstruct signed signal_score for compatibility
                signal_score = target.confidence
                if target.side == "sell":
                    signal_score = -signal_score

                reports = await self.executor.execute_trade(
                    signal_score=signal_score,
                    current_price=current_price,
                    orderbook=orderbook,
                    explanation=target.explanation,
                    rationale=target.rationale,
                )
                ticket.reports = reports
                ticket.status = "submitted"

                if reports:
                    last_status = reports[-1].get("order", {}).get("status", "")
                    if last_status in ("FILLED", "PARTIALLY_FILLED"):
                        ticket.status = "filled"
                    elif last_status in ("REJECTED", "CANCELED"):
                        ticket.status = "rejected"

            except Exception as e:
                logger.error("Execution failed for %s: %s", target.symbol, e)
                ticket.status = "error"
        else:
            # Dry run mode — simulate acceptance
            ticket.status = "dry_run"
            logger.info(
                "[DRY RUN] Would execute %s %s %.6f @ $%.2f (margin=$%.2f)",
                target.side.upper(),
                target.symbol,
                target.target_amount,
                current_price,
                target.target_margin_usd,
            )

        self._order_history.append(ticket)
        return ticket

    @property
    def order_history(self) -> List[OrderTicket]:
        return list(self._order_history)

    def get_recent_orders(self, count: int = 20) -> List[OrderTicket]:
        return self._order_history[-count:]
