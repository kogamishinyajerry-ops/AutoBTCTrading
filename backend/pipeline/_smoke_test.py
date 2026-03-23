"""
Pipeline Smoke Test — verifies all 5 layers and the orchestrator.
Run from: D:\ydj\AutoBTCTrading\backend\
"""
import asyncio
import sys
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

from .universe import UniverseSelection, Asset
from .alpha_model import AlphaModel, Insight, InsightDirection
from .portfolio_construction import PortfolioConstruction, PortfolioTarget
from .execution_model import ExecutionModel, OrderTicket
from .risk_model import RiskModel, RiskAssessment, RiskVerdict
from .orchestrator import PipelineOrchestrator


async def smoke_test():
    print("=" * 60)
    print("  Pipeline Smoke Test — 5-Layer Verification")
    print("=" * 60)

    # Layer 1: Universe
    universe = UniverseSelection()
    snap = universe.select()
    assert len(snap.assets) == 1, f"Expected 1 asset, got {len(snap.assets)}"
    assert snap.assets[0].symbol == "BTC/USDT"
    print(f"✅ [Layer 1: Universe] Assets: {snap.symbols}")

    # Layer 2: Alpha
    alpha = AlphaModel()
    brain_insight = alpha.generate_insight_from_brain(
        symbol="BTC/USDT",
        composite_signals=[0.3, -0.1, 0.5, 0.2, -0.05, 0.1, 0.0, 0.3, -0.2, 0.1, 0.3, 0.1, 0.0, -0.1, 0.2],
        explanation="Test brain",
        rationale="Test rationale",
    )
    print(f"✅ [Layer 2a: Alpha/Brain] direction={brain_insight.direction.name} conf={brain_insight.confidence:.3f}")

    rl_insight = alpha.generate_insight_from_rl(
        symbol="BTC/USDT",
        action=0.45,
        telemetry={"trailing_stop_active": False},
    )
    print(f"✅ [Layer 2b: Alpha/RL] direction={rl_insight.direction.name} conf={rl_insight.confidence:.3f}")

    blended = alpha.blend_insights([brain_insight, rl_insight])
    print(f"✅ [Layer 2c: Alpha/Blend] direction={blended.direction.name} score={blended.signal_score:.4f}")

    # Layer 3: Portfolio Construction
    portfolio = PortfolioConstruction()
    target = portfolio.construct(
        insight=blended,
        current_price=85000.0,
        regime="baseline",
    )
    assert target is not None, "Expected a PortfolioTarget"
    print(f"✅ [Layer 3: Portfolio] {target.side.upper()} {target.symbol} margin=${target.target_margin_usd:.2f} amount={target.target_amount:.6f}")

    # Layer 4: Risk
    risk = RiskModel()
    assessment = await risk.evaluate(target=target, current_price=85000.0)
    print(f"✅ [Layer 4: Risk] verdict={assessment.verdict.value}")

    # Layer 5: Execution (dry run)
    execution = ExecutionModel()
    ticket = await execution.execute(
        target=target,
        current_price=85000.0,
        orderbook={"bids": [[84990, 5]], "asks": [[85010, 3]]},
    )
    print(f"✅ [Layer 5: Execution] status={ticket.status}")

    # Full Orchestrator
    print("\n" + "-" * 60)
    print("  Full Orchestrator End-to-End Test")
    print("-" * 60)
    orch = PipelineOrchestrator()
    result = await orch.process_tick(
        composite_signals=[0.3, -0.1, 0.5, 0.2, -0.05, 0.1, 0.0, 0.3, -0.2, 0.1, 0.3],
        rl_action=0.45,
        explanation="smoke test",
        rationale="testing pipeline",
        current_price=85000.0,
        orderbook={"bids": [[84990, 5]], "asks": [[85010, 3]]},
    )
    print(f"✅ [Orchestrator] status={result['status']} tick={result['tick']}")
    for layer, info in result.get("layers", {}).items():
        print(f"   └─ {layer}: {info}")

    print("\n" + "=" * 60)
    print("  ✅ ALL SMOKE TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(smoke_test())
