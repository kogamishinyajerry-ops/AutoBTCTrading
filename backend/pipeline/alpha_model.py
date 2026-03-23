"""
Pipeline Layer 2: Alpha Model
===============================
Inspired by QuantConnect/Lean's Alpha Model.

This module wraps the existing signal generation sources
(AnalysisBrain multi-factor engine AND the V12 RL PPO model)
into a unified Alpha interface that produces standardized Insight objects.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any

logger = logging.getLogger("Pipeline.Alpha")


class InsightDirection(Enum):
    """Standardized direction for an alpha insight."""
    UP = 1
    DOWN = -1
    FLAT = 0


@dataclass
class Insight:
    """
    A single alpha signal — the pipeline's standardized output format.
    Inspired by QuantConnect's Insight class.
    """
    symbol: str
    direction: InsightDirection
    confidence: float          # [-1.0, 1.0] where magnitude = strength
    source: str                # Which alpha generator produced this
    timestamp: float = 0.0
    period_seconds: float = 60.0  # Expected duration of the insight
    magnitude: float = 0.0     # Expected price change (optional)

    # Rich context for downstream pipeline stages
    raw_signals: Dict[str, float] = field(default_factory=dict)
    explanation: str = ""
    rationale: str = ""
    telemetry: Dict[str, Any] = field(default_factory=dict)

    @property
    def signal_score(self) -> float:
        """Compatibility bridge: returns the signed confidence."""
        return self.confidence * self.direction.value


class AlphaModel:
    """
    Layer 2 — Alpha Model

    Wraps existing signal generators into a unified interface.
    Supports multiple alpha sources with configurable blending weights.

    Currently wraps:
      - `AnalysisBrain.generate_composite_score()` → "quant_brain"
      - RL V12 PPO `model.predict()` → "rl_v12"
    """

    def __init__(
        self,
        sources: Optional[Dict[str, float]] = None,
    ):
        """
        Args:
            sources: Dict mapping source_name → blending weight.
                     Defaults to equal weight between available sources.
        """
        self._sources = sources or {
            "quant_brain": 0.4,
            "rl_v12": 0.6,
        }
        self._latest_insights: List[Insight] = []
        logger.info(
            "AlphaModel initialized with sources: %s",
            {k: f"{v:.0%}" for k, v in self._sources.items()},
        )

    def generate_insight_from_brain(
        self,
        symbol: str,
        composite_signals: list,
        explanation: str,
        rationale: str,
    ) -> Insight:
        """
        Convert AnalysisBrain's composite output into a standardized Insight.

        This wraps `AnalysisBrain.generate_composite_score()` which returns
        (signals_list, explanation_str, rationale_str).
        """
        import numpy as np

        # The brain returns a list of 15 signal floats; the composite score
        # must be recomputed from the first 11 with regime-dynamic weights.
        # For now we take the mean of the first 11 as a simplification that
        # preserves the existing behavior (the actual weighting happens inside
        # AnalysisBrain and the score IS the first return value).
        if isinstance(composite_signals, (int, float)):
            score = float(composite_signals)
        elif isinstance(composite_signals, list) and len(composite_signals) > 0:
            score = float(np.clip(np.mean(composite_signals[:11]), -1.0, 1.0))
        else:
            score = 0.0

        direction = (
            InsightDirection.UP if score > 0.05
            else InsightDirection.DOWN if score < -0.05
            else InsightDirection.FLAT
        )
        raw = {}
        factor_names = [
            "trend_velocity", "rsi_overheat", "order_imbalance", "cvd_delta",
            "bollinger", "vwap_div", "ai_sentiment", "microprice",
            "liq_pressure", "funding_delta", "whale_conc",
            "genetic_1", "genetic_2", "genetic_3", "genetic_4",
        ]
        if isinstance(composite_signals, list):
            for i, name in enumerate(factor_names):
                if i < len(composite_signals):
                    raw[name] = float(composite_signals[i])

        insight = Insight(
            symbol=symbol,
            direction=direction,
            confidence=abs(score),
            source="quant_brain",
            timestamp=time.time(),
            raw_signals=raw,
            explanation=explanation,
            rationale=rationale,
        )
        return insight

    def generate_insight_from_rl(
        self,
        symbol: str,
        action: float,
        telemetry: Optional[Dict[str, Any]] = None,
        model_version: str = "ppo_v12_sniper_production",
    ) -> Insight:
        """
        Convert the RL model's raw action output into a standardized Insight.

        This wraps `PPO.predict()` → action float.
        """
        confidence = abs(float(action))
        direction = (
            InsightDirection.UP if action > 0.05
            else InsightDirection.DOWN if action < -0.05
            else InsightDirection.FLAT
        )
        return Insight(
            symbol=symbol,
            direction=direction,
            confidence=min(confidence, 1.0),
            source="rl_v12",
            timestamp=time.time(),
            telemetry=telemetry or {},
            explanation=f"RL {model_version} action: {action:+.4f}",
            rationale=f"PPO V12 Sniper neural output: {action:+.4f}",
        )

    def blend_insights(self, insights: List[Insight]) -> Insight:
        """
        Combine multiple alpha sources into a single blended Insight
        using the configured source weights.
        """
        if not insights:
            return Insight(
                symbol="BTC/USDT",
                direction=InsightDirection.FLAT,
                confidence=0.0,
                source="blend",
            )

        weighted_score = 0.0
        total_weight = 0.0
        merged_raw: Dict[str, float] = {}
        merged_telemetry: Dict[str, Any] = {}
        explanations = []
        rationales = []

        for ins in insights:
            w = self._sources.get(ins.source, 0.0)
            weighted_score += ins.signal_score * w
            total_weight += w
            merged_raw.update(ins.raw_signals)
            merged_telemetry.update(ins.telemetry)
            if ins.explanation:
                explanations.append(f"[{ins.source}] {ins.explanation}")
            if ins.rationale:
                rationales.append(ins.rationale)

        if total_weight > 0:
            weighted_score /= total_weight

        import numpy as np
        blended_score = float(np.clip(weighted_score, -1.0, 1.0))

        direction = (
            InsightDirection.UP if blended_score > 0.05
            else InsightDirection.DOWN if blended_score < -0.05
            else InsightDirection.FLAT
        )

        blended = Insight(
            symbol=insights[0].symbol,
            direction=direction,
            confidence=abs(blended_score),
            source="blend",
            timestamp=time.time(),
            raw_signals=merged_raw,
            telemetry=merged_telemetry,
            explanation=" | ".join(explanations),
            rationale=" | ".join(rationales),
        )
        self._latest_insights = [blended]
        return blended

    @property
    def latest_insights(self) -> List[Insight]:
        return self._latest_insights
