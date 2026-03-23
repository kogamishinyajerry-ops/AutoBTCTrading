"""
AutoBTCTrading V2 - Agent 模块
多智能体协作系统核心
"""

from .base import Agent
from .coordinator import CoordinatorAgent
from .strategy import StrategyAgent
from .backtest import BacktestAgent
from .execution import ExecutionAgent
from .risk import RiskAgent
from .research import ResearchAgent
from .monitoring import MonitoringAgent

__all__ = [
    "Agent",
    "CoordinatorAgent",
    "StrategyAgent",
    "BacktestAgent",
    "ExecutionAgent",
    "RiskAgent",
    "ResearchAgent",
    "MonitoringAgent",
]
