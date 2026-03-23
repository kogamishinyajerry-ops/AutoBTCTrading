"""
Dashboard REST API Server (Phase 5)

Lightweight FastAPI server serving dashboard data from existing
backend files and services. Runs on port 8000.

Endpoints:
    GET  /api/strategies          — List strategies with checksums
    POST /api/strategies/{name}/reload — Trigger hot-reload
    GET  /api/model-registry      — Champion/Challenger data
    GET  /api/risk/snapshot       — Risk metrics from ledger tail
    POST /api/backtest/run        — Run vectorized backtest
    GET  /api/pipeline/status     — 5-layer pipeline health
    GET  /api/market/overview     — Multi-source data snapshot
"""

import asyncio
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d | %(levelname)s | DASHBOARD_API | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("DashboardAPI")

BASE_DIR = Path(__file__).resolve().parent  # backend/
PROJECT_DIR = BASE_DIR.parent               # AutoBTCTrading/
STRATEGIES_DIR = BASE_DIR / "strategies"
MODEL_REGISTRY_DIR = BASE_DIR / "model_registry"
LEDGER_PATH = BASE_DIR / "execution_ledger.jsonl"
REPORTS_DIR = BASE_DIR / "reports"

app = FastAPI(title="Nexus-BTC Dashboard API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _file_checksum(path: Path) -> str:
    """SHA-256 of a file (first 12 hex chars)."""
    sha = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha.update(chunk)
        return sha.hexdigest()[:12]
    except Exception:
        return "error"


def _read_jsonl_tail(path: Path, n: int = 50) -> List[Dict[str, Any]]:
    """Read last *n* lines of a JSONL file."""
    if not path.exists():
        return []
    lines: List[str] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return []
    tail = lines[-n:] if len(lines) > n else lines
    results = []
    for line in tail:
        line = line.strip()
        if line:
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return results


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    """Read a single JSON file."""
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class BacktestRequest(BaseModel):
    fast_window: int = 20
    slow_window: int = 60
    data_size: int = 500_000


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/strategies")
async def list_strategies():
    """List all strategy files with metadata."""
    strategies = []
    if STRATEGIES_DIR.exists():
        for py_file in sorted(STRATEGIES_DIR.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            stat = py_file.stat()
            strategies.append({
                "name": py_file.stem,
                "filename": py_file.name,
                "checksum": _file_checksum(py_file),
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "status": "loaded",
            })
    return {"strategies": strategies, "count": len(strategies), "directory": str(STRATEGIES_DIR)}


@app.post("/api/strategies/{name}/reload")
async def reload_strategy(name: str):
    """Trigger hot-reload for a specific strategy."""
    strategy_file = STRATEGIES_DIR / f"{name}.py"
    if not strategy_file.exists():
        raise HTTPException(status_code=404, detail=f"Strategy '{name}' not found")

    try:
        # Try to use the existing HotReloadManager
        sys.path.insert(0, str(BASE_DIR))
        from strategies.hot_reload import create_hot_reload_manager, ReloadEvent

        manager = create_hot_reload_manager(
            strategies_dir=str(STRATEGIES_DIR),
            enable_redis=False,
        )
        await manager._initialize_checksums()
        event = await manager.force_reload(name)

        return {
            "strategy": name,
            "status": event.status if event else "UNKNOWN",
            "new_checksum": _file_checksum(strategy_file),
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        logger.error(f"Reload failed for {name}: {e}")
        return {
            "strategy": name,
            "status": "FAILED",
            "error": str(e),
            "timestamp": datetime.now().isoformat(),
        }


@app.get("/api/model-registry")
async def get_model_registry():
    """Return champion/challenger model data."""
    champion = _read_json(MODEL_REGISTRY_DIR / "current_champion_candidate.json")
    challengers = _read_jsonl_tail(MODEL_REGISTRY_DIR / "challenger_candidates.jsonl", 20)
    validations = _read_jsonl_tail(MODEL_REGISTRY_DIR / "challenger_validations.jsonl", 20)
    promotions = _read_jsonl_tail(MODEL_REGISTRY_DIR / "promotion_registry.jsonl", 20)
    readiness = _read_jsonl_tail(MODEL_REGISTRY_DIR / "champion_readiness_registry.jsonl", 10)

    return {
        "champion": champion,
        "challengers": challengers,
        "validations": validations,
        "promotions": promotions,
        "readiness": readiness,
    }


@app.get("/api/risk/snapshot")
async def get_risk_snapshot():
    """Risk metrics calculated from execution ledger tail."""
    entries = _read_jsonl_tail(LEDGER_PATH, 200)
    if not entries:
        return {
            "equity_curve": [],
            "current_equity": 100000.0,
            "max_drawdown_pct": 0.0,
            "daily_pnl": 0.0,
            "total_trades": 0,
            "fill_rate": 0.0,
            "cancel_rate": 0.0,
            "reprice_events": 0,
        }

    # Extract equity curve from position data
    equity_curve = []
    fills = 0
    cancels = 0
    reprices = 0
    for entry in entries:
        pos = entry.get("position", {})
        equity = pos.get("equity", None)
        ts = entry.get("timestamp", 0)
        if equity is not None:
            equity_curve.append({"time": ts, "value": equity})

        evt = entry.get("event_type", "")
        status = entry.get("status", "")
        if evt == "fill" or status == "FILLED":
            fills += 1
        if status == "CANCELLED":
            cancels += 1
        payload = entry.get("payload", {})
        lifecycle = payload.get("lifecycle", {})
        reprices += lifecycle.get("reprice_count", 0)

    total = fills + cancels
    current_equity = equity_curve[-1]["value"] if equity_curve else 100000.0
    peak = max((e["value"] for e in equity_curve), default=current_equity)
    drawdown = ((peak - current_equity) / peak * 100) if peak > 0 else 0.0

    return {
        "equity_curve": equity_curve[-100:],
        "current_equity": round(current_equity, 2),
        "peak_equity": round(peak, 2),
        "max_drawdown_pct": round(drawdown, 4),
        "daily_pnl": round(current_equity - 100000.0, 2),
        "total_trades": fills,
        "fill_rate": round(fills / total, 4) if total > 0 else 0.0,
        "cancel_rate": round(cancels / total, 4) if total > 0 else 0.0,
        "reprice_events": reprices,
    }


@app.post("/api/backtest/run")
async def run_backtest(req: BacktestRequest):
    """Run a vectorized backtest and return tearsheet."""
    try:
        def _run():
            sys.path.insert(0, str(BASE_DIR.parent))
            from research.backtester import VectorizedBacktester
            bt = VectorizedBacktester()
            bt.load_mock_data(size=req.data_size)
            bt.run_strategy(fast_window=req.fast_window, slow_window=req.slow_window)
            return bt.portfolio.stats()

        stats = await asyncio.to_thread(_run)

        return {
            "status": "completed",
            "timestamp": datetime.now().isoformat(),
            "results": {
                "net_profit": f"{stats.get('Total Return [%]', 0):.2f}",
                "win_rate": f"{stats.get('Win Rate [%]', 0):.2f}",
                "mdd": f"{stats.get('Max Drawdown [%]', 0):.2f}",
                "sharpe": f"{stats.get('Sharpe Ratio', 0):.2f}",
                "total_trades": int(stats.get('Total Trades', 0)),
                "profit_factor": f"{stats.get('Profit Factor', 0):.2f}",
            },
            "parameters": {
                "fast_window": req.fast_window,
                "slow_window": req.slow_window,
                "data_size": req.data_size,
            },
        }
    except Exception as e:
        logger.error(f"Backtest failed: {e}")
        return {"status": "failed", "error": str(e)}


@app.get("/api/pipeline/status")
async def get_pipeline_status():
    """5-layer pipeline health status."""
    layers = [
        {"name": "Universe", "module": "pipeline.universe", "file": "universe.py"},
        {"name": "Alpha Model", "module": "pipeline.alpha_model", "file": "alpha_model.py"},
        {"name": "Risk Model", "module": "pipeline.risk_model", "file": "risk_model.py"},
        {"name": "Portfolio Construction", "module": "pipeline.portfolio_construction", "file": "portfolio_construction.py"},
        {"name": "Execution Model", "module": "pipeline.execution_model", "file": "execution_model.py"},
    ]

    pipeline_dir = BASE_DIR / "pipeline"
    result = []
    for layer in layers:
        file_path = pipeline_dir / layer["file"]
        exists = file_path.exists()
        result.append({
            "name": layer["name"],
            "module": layer["module"],
            "status": "active" if exists else "missing",
            "checksum": _file_checksum(file_path) if exists else None,
            "size_bytes": file_path.stat().st_size if exists else 0,
        })

    all_active = all(l["status"] == "active" for l in result)
    return {
        "health": "healthy" if all_active else "degraded",
        "layers": result,
        "layer_count": len(result),
    }


@app.get("/api/market/overview")
async def get_market_overview():
    """Multi-source market data snapshot (mock until live feeds available)."""
    # In production, this would aggregate from multiple exchange feeds.
    # For now, return structure with mock data so the frontend can render.
    exchanges = ["binance", "okx", "bybit", "kraken", "bitget"]
    base_price = 87500.0
    import random
    random.seed(int(time.time()) // 10)

    data = []
    for ex in exchanges:
        spread = random.uniform(-50, 50)
        data.append({
            "exchange": ex,
            "price": round(base_price + spread, 2),
            "spread_bps": round(spread / base_price * 10000, 2),
            "volume_24h": round(random.uniform(500, 5000), 1),
            "funding_rate": round(random.uniform(-0.01, 0.03), 4),
            "status": "online",
        })

    return {
        "timestamp": datetime.now().isoformat(),
        "base_symbol": "BTC/USDT",
        "exchanges": data,
        "avg_price": round(sum(d["price"] for d in data) / len(data), 2),
    }


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    logger.info("🚀 Starting Dashboard API on http://0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
