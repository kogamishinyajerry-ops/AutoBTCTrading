"""
Pipeline Orchestrator
======================
Ties all 5 pipeline layers together into a single callable flow:

    Universe → Alpha → Risk → Portfolio → Execution

This orchestrator can be used standalone or injected into
the existing service_brain.py as an optional processing path.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from pipeline.universe import UniverseSelection
from pipeline.alpha_model import AlphaModel, Insight
from pipeline.portfolio_construction import PortfolioConstruction, PortfolioTarget
from pipeline.execution_model import ExecutionModel, OrderTicket
from pipeline.risk_model import RiskModel, RiskAssessment

logger = logging.getLogger("Pipeline.Orchestrator")


class PipelineOrchestrator:
    """
    The master coordinator for the 5-layer quantitative pipeline.

    Flow:
        1. Universe Selection → which assets are we trading?
        2. Alpha Model → what signals do we have?
        3. Risk Model → is it safe to act on these signals?
        4. Portfolio Construction → how much capital to allocate?
        5. Execution Model → submit the order

    Note: Risk check happens BEFORE portfolio sizing (Lean convention)
    to avoid unnecessary computation when risk gates will reject anyway.
    """

    def __init__(
        self,
        universe: Optional[UniverseSelection] = None,
        alpha: Optional[AlphaModel] = None,
        portfolio: Optional[PortfolioConstruction] = None,
        execution: Optional[ExecutionModel] = None,
        risk: Optional[RiskModel] = None,
    ):
        self.universe = universe or UniverseSelection()
        self.alpha = alpha or AlphaModel()
        self.portfolio = portfolio or PortfolioConstruction()
        self.execution = execution or ExecutionModel()
        self.risk = risk or RiskModel()

        self._tick_count = 0
        self._last_pipeline_result: Optional[Dict[str, Any]] = None
        logger.info("PipelineOrchestrator initialized with 5 layers.")

    async def process_tick(
        self,
        *,
        # Alpha inputs
        composite_signals: Any = None,  # From AnalysisBrain
        rl_action: Optional[float] = None,  # From PPO model
        explanation: str = "",
        rationale: str = "",
        # Market context
        current_price: float,
        orderbook: Optional[dict] = None,
        # System context
        regime: str = "baseline",
        deployment_profile: str = "conservative",
        network_latency_ms: float = 0.0,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Execute the full 5-layer pipeline for a single market tick.

        Returns a structured result dict with trace information from each layer.
        """
        self._tick_count += 1
        result: Dict[str, Any] = {
            "tick": self._tick_count,
            "timestamp": time.time(),
            "layers": {},
        }

        # --- Layer 1: Universe ---
        snapshot = self.universe.select(timestamp=time.time())
        if not snapshot.assets:
            result["status"] = "no_assets"
            self._last_pipeline_result = result
            return result
        symbol = snapshot.assets[0].symbol
        result["layers"]["universe"] = {"symbol": symbol, "count": len(snapshot.assets)}

        # --- Layer 2: Alpha ---
        insights: List[Insight] = []

        if composite_signals is not None:
            brain_insight = self.alpha.generate_insight_from_brain(
                symbol=symbol,
                composite_signals=composite_signals,
                explanation=explanation,
                rationale=rationale,
            )
            insights.append(brain_insight)

        if rl_action is not None:
            rl_insight = self.alpha.generate_insight_from_rl(
                symbol=symbol,
                action=rl_action,
                telemetry=telemetry,
            )
            insights.append(rl_insight)

        if not insights:
            result["status"] = "no_signals"
            self._last_pipeline_result = result
            return result

        blended = self.alpha.blend_insights(insights)
        result["layers"]["alpha"] = {
            "direction": blended.direction.name,
            "confidence": blended.confidence,
            "signal_score": blended.signal_score,
            "source": blended.source,
        }

        # Skip pipeline if signal is flat
        from pipeline.alpha_model import InsightDirection
        if blended.direction == InsightDirection.FLAT:
            result["status"] = "flat_signal"
            self._last_pipeline_result = result
            return result

        # --- Layer 3: Risk Pre-check ---
        # We first build a temporary target to evaluate risk,
        # then finalize sizing if approved.
        temp_target = PortfolioTarget(
            symbol=symbol,
            side="buy" if blended.direction == InsightDirection.UP else "sell",
            target_margin_usd=100.0,  # Placeholder for risk gate check
            target_amount=0.0,
            confidence=blended.confidence,
            source=blended.source,
            explanation=blended.explanation,
            rationale=blended.rationale,
            regime=regime,
            deployment_profile=deployment_profile,
        )

        assessment = await self.risk.evaluate(
            target=temp_target,
            current_price=current_price,
            orderbook=orderbook,
            regime=regime,
            network_latency_ms=network_latency_ms,
        )
        result["layers"]["risk"] = {
            "verdict": assessment.verdict.value,
            "reason": assessment.reason,
            "current_capital": assessment.current_capital,
        }

        if not assessment.is_approved:
            result["status"] = f"risk_{assessment.verdict.value}"
            self._last_pipeline_result = result
            return result

        # --- Layer 4: Portfolio Construction ---
        target = self.portfolio.construct(
            insight=blended,
            current_price=current_price,
            regime=regime,
            deployment_profile=deployment_profile,
        )
        if target is None:
            result["status"] = "no_target"
            self._last_pipeline_result = result
            return result

        result["layers"]["portfolio"] = {
            "side": target.side,
            "margin_usd": target.target_margin_usd,
            "amount": target.target_amount,
        }

        # --- Layer 5: Execution ---
        ticket = await self.execution.execute(
            target=target,
            current_price=current_price,
            orderbook=orderbook or {"bids": [], "asks": []},
        )
        result["layers"]["execution"] = {
            "status": ticket.status,
            "reports_count": len(ticket.reports),
        }
        result["status"] = ticket.status

        self._last_pipeline_result = result
        return result

    @property
    def last_result(self) -> Optional[Dict[str, Any]]:
        return self._last_pipeline_result

    @property
    def tick_count(self) -> int:
        return self._tick_count
