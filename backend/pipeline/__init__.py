"""
AutoBTCTrading Pipeline — Phase 2: QuantConnect/Lean-Inspired 5-Layer Pipeline
================================================================================

This package implements the five-layer portfolio management pipeline:
    1. Universe Selection
    2. Alpha Model
    3. Portfolio Construction
    4. Execution Model
    5. Risk Model

All modules are additive — they wrap existing backend components without
modifying any existing service interfaces.
"""

from .universe import UniverseSelection
from .alpha_model import AlphaModel
from .portfolio_construction import PortfolioConstruction
from .execution_model import ExecutionModel
from .risk_model import RiskModel

__all__ = [
    "UniverseSelection",
    "AlphaModel",
    "PortfolioConstruction",
    "ExecutionModel",
    "RiskModel",
]
