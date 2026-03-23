from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


def infer_execution_regime(closes: Iterable[float]) -> str:
    prices = np.array(list(closes), dtype=float)
    if len(prices) < 8:
        return "baseline"

    returns = np.diff(prices) / np.maximum(prices[:-1], 1e-8)
    realized_vol = float(np.std(returns))
    trend_strength = float(abs((prices[-1] - prices[0]) / max(prices[0], 1e-8)))
    sign_flips = float(np.mean(np.sign(returns[1:]) != np.sign(returns[:-1]))) if len(returns) > 1 else 0.0

    if trend_strength >= 0.003:
        return "trending_breakout"
    if realized_vol <= 0.0008 and trend_strength <= 0.001:
        return "range_reversion"
    if sign_flips >= 0.45 and realized_vol >= 0.0007:
        return "choppy_reversal"
    return "baseline"


@dataclass
class RegimeTransition:
    active_regime: str
    changed: bool
    pending_regime: str | None
    pending_hits: int


class RegimeSwitchController:
    def __init__(
        self,
        initial_regime: str = "baseline",
        cooldown_sec: float = 60.0,
        confirm_ticks: int = 3,
    ) -> None:
        self.active_regime = initial_regime
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.confirm_ticks = max(1, int(confirm_ticks))
        self.last_switch_ts = 0.0
        self.pending_regime: str | None = None
        self.pending_hits = 0

    def update(self, candidate_regime: str, now_ts: float) -> RegimeTransition:
        if candidate_regime == self.active_regime:
            self.pending_regime = None
            self.pending_hits = 0
            return RegimeTransition(
                active_regime=self.active_regime,
                changed=False,
                pending_regime=None,
                pending_hits=0,
            )

        if candidate_regime != self.pending_regime:
            self.pending_regime = candidate_regime
            self.pending_hits = 1
        else:
            self.pending_hits += 1

        if self.pending_hits < self.confirm_ticks:
            return RegimeTransition(
                active_regime=self.active_regime,
                changed=False,
                pending_regime=self.pending_regime,
                pending_hits=self.pending_hits,
            )

        if self.last_switch_ts > 0.0 and (now_ts - self.last_switch_ts) < self.cooldown_sec:
            return RegimeTransition(
                active_regime=self.active_regime,
                changed=False,
                pending_regime=self.pending_regime,
                pending_hits=self.pending_hits,
            )

        self.active_regime = candidate_regime
        self.last_switch_ts = now_ts
        self.pending_regime = None
        self.pending_hits = 0
        return RegimeTransition(
            active_regime=self.active_regime,
            changed=True,
            pending_regime=None,
            pending_hits=0,
        )
