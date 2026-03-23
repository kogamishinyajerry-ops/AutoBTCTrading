"""
Pipeline Layer 5: Risk Model
==============================
Inspired by QuantConnect/Lean's Risk Management Model.

This module wraps the existing RiskGuard, AgenticInvestmentBoard,
and RegimeSwitchController into a unified risk gate that can
approve or reject portfolio targets before they reach execution.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional

logger = logging.getLogger("Pipeline.Risk")


class RiskVerdict(Enum):
    """Outcome of a risk check."""
    APPROVED = "approved"
    REJECTED_DRAWDOWN = "rejected_drawdown"
    REJECTED_KILL_SWITCH = "rejected_kill_switch"
    REJECTED_FAT_FINGER = "rejected_fat_finger"
    REJECTED_BOARD_VETO = "rejected_board_veto"
    REJECTED_PRE_TRADE = "rejected_pre_trade"
    REJECTED_REGIME = "rejected_regime"


@dataclass
class RiskAssessment:
    """Result of a combined risk evaluation."""
    verdict: RiskVerdict
    reason: str = ""
    drawdown_pct: float = 0.0
    current_capital: float = 0.0
    regime: str = "baseline"
    deployment_profile: str = "conservative"
    board_minutes: str = ""
    timestamp: float = 0.0

    @property
    def is_approved(self) -> bool:
        return self.verdict == RiskVerdict.APPROVED


class RiskModel:
    """
    Layer 5 — Risk Model

    This is the final gate before execution. It combines:
      1. RiskGuard (kill switch, fat finger, pre-trade limits, max drawdown)
      2. AgenticInvestmentBoard (multi-agent LLM veto)
      3. Regime-aware filtering (optional: block trades in certain regimes)

    All existing risk checks are preserved. This module adds
    structured assessment output and regime-aware filtering.
    """

    def __init__(
        self,
        risk_guard=None,
        investment_board=None,
        blocked_regimes: Optional[list] = None,
    ):
        """
        Args:
            risk_guard: An instance of core.risk_manager.RiskGuard.
            investment_board: An instance of core.investment_board.AgenticInvestmentBoard.
            blocked_regimes: Optional list of regimes where all trading is halted.
        """
        self.risk_guard = risk_guard
        self.investment_board = investment_board
        self.blocked_regimes = blocked_regimes or []
        self._assessment_history: list = []

        logger.info(
            "RiskModel initialized: guard=%s board=%s blocked_regimes=%s",
            "attached" if risk_guard else "none",
            "attached" if investment_board else "none",
            blocked_regimes or "[]",
        )

    async def evaluate(
        self,
        target,  # pipeline.portfolio_construction.PortfolioTarget
        current_price: float,
        orderbook: Optional[dict] = None,
        regime: str = "baseline",
        network_latency_ms: float = 0.0,
    ) -> RiskAssessment:
        """
        Run all risk checks against a proposed PortfolioTarget.

        Returns a structured RiskAssessment.
        """
        ts = time.time()
        capital = self.risk_guard.current_capital if self.risk_guard else 100_000.0

        # --- Gate 1: Kill Switch ---
        if self.risk_guard and self.risk_guard.check_kill_switch(network_latency_ms):
            assessment = RiskAssessment(
                verdict=RiskVerdict.REJECTED_KILL_SWITCH,
                reason="Kill switch triggered due to latency or heartbeat loss",
                current_capital=capital,
                regime=regime,
                timestamp=ts,
            )
            self._assessment_history.append(assessment)
            return assessment

        # --- Gate 2: Regime Filter ---
        if regime in self.blocked_regimes:
            assessment = RiskAssessment(
                verdict=RiskVerdict.REJECTED_REGIME,
                reason=f"Trading blocked in regime: {regime}",
                current_capital=capital,
                regime=regime,
                timestamp=ts,
            )
            self._assessment_history.append(assessment)
            return assessment

        # --- Gate 3: Fat Finger ---
        if self.risk_guard and not self.risk_guard.check_fat_finger(current_price, current_price):
            assessment = RiskAssessment(
                verdict=RiskVerdict.REJECTED_FAT_FINGER,
                reason="Price deviation exceeds fat-finger threshold",
                current_capital=capital,
                regime=regime,
                timestamp=ts,
            )
            self._assessment_history.append(assessment)
            return assessment

        # --- Gate 4: Pre-trade Limits (drawdown + position size) ---
        if self.risk_guard and not self.risk_guard.check_pre_trade_limits(target.target_margin_usd):
            drawdown = 0.0
            if self.risk_guard.initial_capital > 0:
                drawdown = (self.risk_guard.initial_capital - capital) / self.risk_guard.initial_capital
            assessment = RiskAssessment(
                verdict=RiskVerdict.REJECTED_PRE_TRADE,
                reason="Pre-trade limits exceeded (drawdown or position size)",
                drawdown_pct=drawdown,
                current_capital=capital,
                regime=regime,
                timestamp=ts,
            )
            self._assessment_history.append(assessment)
            return assessment

        # --- Gate 5: Investment Board Veto ---
        if self.investment_board is not None:
            board_context = {
                "signal_score": target.confidence if target.side == "buy" else -target.confidence,
                "proposed_action": target.side.upper(),
                "volatility": 0.05,
                "current_drawdown": max(
                    (self.risk_guard.initial_capital - capital) / self.risk_guard.initial_capital, 0.0
                ) if self.risk_guard else 0.0,
                "ai_sentiment_score": 0.0,
                "explanation": target.explanation,
                "rationale": target.rationale,
            }
            board_result = await self.investment_board.hold_meeting(board_context)
            if board_result.get("final_decision") == "VETO":
                assessment = RiskAssessment(
                    verdict=RiskVerdict.REJECTED_BOARD_VETO,
                    reason="Investment board vetoed the trade",
                    board_minutes=board_result.get("meeting_minutes", ""),
                    current_capital=capital,
                    regime=regime,
                    timestamp=ts,
                )
                self._assessment_history.append(assessment)
                return assessment

        # --- All gates passed ---
        assessment = RiskAssessment(
            verdict=RiskVerdict.APPROVED,
            reason="All risk checks passed",
            current_capital=capital,
            regime=regime,
            deployment_profile=target.deployment_profile,
            timestamp=ts,
        )
        self._assessment_history.append(assessment)
        logger.info(
            "Risk APPROVED: %s %s $%.2f regime=%s",
            target.side.upper(),
            target.symbol,
            target.target_margin_usd,
            regime,
        )
        return assessment

    @property
    def assessment_history(self) -> list:
        return list(self._assessment_history)

    def get_recent_assessments(self, count: int = 20) -> list:
        return self._assessment_history[-count:]
