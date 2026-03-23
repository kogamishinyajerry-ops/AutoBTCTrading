#!/usr/bin/env python3
"""
Baseline Backtest for V12 Sniper Model

This script runs a comprehensive backtest on the production V12 model
and generates a baseline performance report.
"""

import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger("BaselineBacktest")

# ============================================================================
# Configuration
# ============================================================================

CONFIG = {
    "model_path": PROJECT_ROOT / "data" / "models" / "ppo_v12_sniper_production.zip",
    "data_path": PROJECT_ROOT / "data" / "historical_1m_dataset.parquet",
    "alt_data_paths": [
        PROJECT_ROOT / "data" / "historical" / "BTC_USDT_1m_20260304_20260304.parquet",
        PROJECT_ROOT / "data" / "historical" / "BTC_USDT_1m_20260304_20260305.parquet",
    ],
    "initial_balance": 100000.0,
    "commission": 0.0004,
    "max_leverage": 10.0,
    "seq_len": 30,
}


# ============================================================================
# Backtest Engine
# ============================================================================

def load_data():
    """Load historical data for backtesting."""
    # Try primary path
    if CONFIG["data_path"].exists():
        logger.info(f"Loading data from {CONFIG['data_path']}")
        return pd.read_parquet(CONFIG["data_path"])

    # Try alternative paths
    dfs = []
    for path in CONFIG["alt_data_paths"]:
        if path.exists():
            logger.info(f"Loading data from {path}")
            dfs.append(pd.read_parquet(path))

    if dfs:
        df = pd.concat(dfs, ignore_index=True)
        logger.info(f"Combined {len(dfs)} data files, total {len(df)} rows")
        return df

    # Generate synthetic data if no real data available
    logger.warning("No historical data found, generating synthetic data for testing")
    return generate_synthetic_data()


def generate_synthetic_data(n_rows=10000):
    """Generate synthetic price data for testing."""
    np.random.seed(42)
    timestamps = pd.date_range("2026-01-01", periods=n_rows, freq="1min")

    # Random walk with drift
    returns = np.random.normal(0.00001, 0.001, n_rows)
    prices = 85000 * np.exp(np.cumsum(returns))

    # OHLCV
    df = pd.DataFrame({
        'timestamp': timestamps,
        'open': prices * (1 + np.random.normal(0, 0.0001, n_rows)),
        'high': prices * (1 + np.abs(np.random.normal(0, 0.0002, n_rows))),
        'low': prices * (1 - np.abs(np.random.normal(0, 0.0002, n_rows))),
        'close': prices,
        'volume': np.random.lognormal(5, 1, n_rows),
    })

    logger.info(f"Generated {n_rows} rows of synthetic data")
    return df


def run_backtest(df, model_path):
    """Run backtest using V12 model."""
    from stable_baselines3 import PPO
    from backend.rl.env_v12 import AutoBTCTradingEnvV12

    # Load model
    logger.info(f"Loading model from {model_path}")
    model = PPO.load(str(model_path))

    # Create environment
    env = AutoBTCTradingEnvV12(
        df=df,
        initial_balance=CONFIG["initial_balance"],
        seq_len=CONFIG["seq_len"],
        commission=CONFIG["commission"],
        max_leverage=CONFIG["max_leverage"],
    )

    # Run backtest
    logger.info("Starting backtest...")
    obs, _ = env.reset()

    trades = []
    equity_curve = [CONFIG["initial_balance"]]
    positions = [0.0]
    prices = [df['close'].iloc[env.current_step]]

    done = False
    step = 0
    total_reward = 0.0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        total_reward += reward
        equity_curve.append(env.net_worth)
        positions.append(env.position)
        prices.append(df['close'].iloc[min(env.current_step, len(df)-1)])

        # Track trades
        if abs(float(action[0]) - positions[-2]) > 0.1:
            trades.append({
                'step': step,
                'action': float(action[0]),
                'price': prices[-1],
                'equity': env.net_worth,
            })

        step += 1
        if step % 1000 == 0:
            logger.info(f"Step {step}, Equity: ${env.net_worth:,.2f}, Position: {env.position:.2f}")

    logger.info(f"Backtest completed: {step} steps")

    return {
        'equity_curve': equity_curve,
        'positions': positions,
        'prices': prices,
        'trades': trades,
        'total_reward': total_reward,
        'final_equity': env.net_worth,
        'steps': step,
    }


def calculate_metrics(results):
    """Calculate performance metrics."""
    equity = np.array(results['equity_curve'])
    prices = np.array(results['prices'])
    trades = results['trades']

    # Basic metrics
    initial_equity = equity[0]
    final_equity = equity[-1]
    total_return = (final_equity - initial_equity) / initial_equity

    # Drawdown
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak
    max_drawdown = np.max(drawdown)

    # Returns
    returns = np.diff(equity) / equity[:-1]
    returns = returns[~np.isnan(returns) & ~np.isinf(returns)]

    # Sharpe Ratio (annualized, assuming 1min data)
    if len(returns) > 0 and np.std(returns) > 0:
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(525600)  # 1min bars per year
    else:
        sharpe = 0.0

    # Sortino Ratio
    downside_returns = returns[returns < 0]
    if len(downside_returns) > 0 and np.std(downside_returns) > 0:
        sortino = np.mean(returns) / np.std(downside_returns) * np.sqrt(525600)
    else:
        sortino = float('inf') if np.mean(returns) > 0 else 0.0

    # Win Rate
    winning_trades = [t for t in trades if t['action'] * (prices[min(t['step']+1, len(prices)-1)] - t['price']) > 0]
    win_rate = len(winning_trades) / len(trades) if trades else 0.0

    # Profit Factor
    profits = []
    losses = []
    for i, t in enumerate(trades[:-1]):
        next_price = prices[min(t['step']+10, len(prices)-1)]
        pnl = t['action'] * (next_price - t['price']) * initial_equity / t['price']
        if pnl > 0:
            profits.append(pnl)
        else:
            losses.append(abs(pnl))

    profit_factor = sum(profits) / sum(losses) if losses else float('inf')

    # Calmar Ratio
    calmar = total_return / max_drawdown if max_drawdown > 0 else float('inf')

    return {
        'Initial Equity': f"${initial_equity:,.2f}",
        'Final Equity': f"${final_equity:,.2f}",
        'Total Return': f"{total_return*100:.2f}%",
        'Max Drawdown': f"{max_drawdown*100:.2f}%",
        'Sharpe Ratio': f"{sharpe:.2f}",
        'Sortino Ratio': f"{sortino:.2f}",
        'Calmar Ratio': f"{calmar:.2f}",
        'Win Rate': f"{win_rate*100:.1f}%",
        'Profit Factor': f"{profit_factor:.2f}",
        'Total Trades': len(trades),
        'Total Steps': results['steps'],
        'Avg Reward/Step': f"{results['total_reward']/results['steps']:.6f}",
    }


def generate_report(metrics, output_path):
    """Generate baseline report."""
    report = f"""# V12 Sniper Model - Baseline Backtest Report

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Model Information
- **Model**: ppo_v12_sniper_production.zip
- **Environment**: AutoBTCTradingEnvV12
- **Algorithm**: PPO (Proximal Policy Optimization)

## Performance Metrics

| Metric | Value |
|--------|-------|
| Initial Equity | {metrics['Initial Equity']} |
| Final Equity | {metrics['Final Equity']} |
| **Total Return** | **{metrics['Total Return']}** |
| **Max Drawdown** | **{metrics['Max Drawdown']}** |
| **Sharpe Ratio** | **{metrics['Sharpe Ratio']}** |
| Sortino Ratio | {metrics['Sortino Ratio']} |
| Calmar Ratio | {metrics['Calmar Ratio']} |
| **Win Rate** | **{metrics['Win Rate']}** |
| **Profit Factor** | **{metrics['Profit Factor']}** |
| Total Trades | {metrics['Total Trades']} |
| Total Steps | {metrics['Total Steps']} |
| Avg Reward/Step | {metrics['Avg Reward/Step']} |

## Target Metrics Comparison

| Metric | Current | Target | Status |
|--------|---------|--------|--------|
| Win Rate | {metrics['Win Rate']} | >55% | {'✅' if float(metrics['Win Rate'].replace('%','')) > 55 else '⚠️'} |
| Sharpe Ratio | {metrics['Sharpe Ratio']} | >1.5 | {'✅' if float(metrics['Sharpe Ratio']) > 1.5 else '⚠️'} |
| Max Drawdown | {metrics['Max Drawdown']} | <15% | {'✅' if float(metrics['Max Drawdown'].replace('%','')) < 15 else '⚠️'} |
| Profit Factor | {metrics['Profit Factor']} | >1.8 | {'✅' if float(metrics['Profit Factor']) > 1.8 else '⚠️'} |

## Next Steps

1. **Hyperparameter Optimization**: Run Optuna with 100+ trials
2. **Feature Engineering**: Add multi-timeframe features
3. **Ensemble Methods**: Combine top 3 models
4. **Data Expansion**: Fetch 30+ days of historical data

---
*Report generated by OpenClaw AutoBTCTrading System*
"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)

    logger.info(f"Report saved to {output_path}")
    return report


# ============================================================================
# Main
# ============================================================================

def main():
    logger.info("="*60)
    logger.info("V12 Sniper Model - Baseline Backtest")
    logger.info("="*60)

    # Check model exists
    if not CONFIG["model_path"].exists():
        logger.error(f"Model not found: {CONFIG['model_path']}")
        return

    # Load data
    df = load_data()
    logger.info(f"Data shape: {df.shape}")
    logger.info(f"Date range: {df['timestamp'].min() if 'timestamp' in df else 'N/A'} to {df['timestamp'].max() if 'timestamp' in df else 'N/A'}")

    # Run backtest
    results = run_backtest(df, CONFIG["model_path"])

    # Calculate metrics
    metrics = calculate_metrics(results)

    # Print metrics
    print("\n" + "="*60)
    print("BACKTEST RESULTS")
    print("="*60)
    for key, value in metrics.items():
        print(f"{key:20s}: {value}")
    print("="*60 + "\n")

    # Generate report
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    report_path = reports_dir / "baseline_v12.md"
    generate_report(metrics, report_path)

    logger.info("Baseline backtest completed!")

    return metrics


if __name__ == "__main__":
    main()
