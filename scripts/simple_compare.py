#!/usr/bin/env python3
"""
Quick V12 vs V13 Comparison
Simple baseline backtest to validate V13 improvements.
"""
import sys
import os
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from stable_baselines3 import PPO

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
DATA_DIR = PROJECT_ROOT / "data" / "historical"
MODEL_DIR = PROJECT_ROOT / "data" / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Baseline V12 model
V12_MODEL_PATH = MODEL_DIR / "ppo_v12_sniper_production.zip"

# Results
RESULTS_DIR = PROJECT_ROOT / "research" / "results"
RESULTS_DIR.mkdir(exist_ok=True, parents=True)


def load_data():
    """Load historical data."""
    files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.parquet')])
    if not files:
        return generate_synthetic_data(10000)

    dfs = []
    for path in files:
        dfs.append(pd.read_parquet(DATA_DIR / path))

    df = pd.concat(dfs, ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', errors='coerce')
    df = df.dropna(subset=['timestamp'])

    # Filter valid data
    df = df[df['volume'] > 0].reset_index(drop=True)
    return df


def generate_synthetic_data(n_rows=10000):
    """Generate synthetic price data for testing."""
    np.random.seed(42)
    timestamps = pd.date_range("2026-01-01", periods=n_rows, freq="1min")
    returns = np.random.normal(0.00001, 0.001, n_rows)
    prices = 85000 * np.exp(np.cumsum(returns))

    df = pd.DataFrame({
        'timestamp': timestamps,
        'open': prices * (1 + np.random.normal(0, 0.0001, n_rows)),
        'high': prices * (1 + np.abs(np.random.normal(0, 0.0002, n_rows))),
        'low': prices * (1 - np.abs(np.random.normal(0, 0.0002, n_rows))),
        'close': prices,
        'volume': np.random.lognormal(5, 1, n_rows),
    })
    print(f"Generated {n_rows} rows of synthetic data")
    return df


def run_backtest(env, model, n_episodes=5):
    """Run backtest and return metrics."""
    total_returns = []
    equities = []
    trades_list = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        equity_curve = [100000.0]
        trades = 0

        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            equity_curve.append(info.get('net_worth', equity_curve[-1]))
            if abs(float(action[0])) > 0.5:
                trades += 1

        total_returns.append((equity_curve[-1] - 100000) / 100000)
        equities.append(equity_curve)
        trades_list.append(trades)

    # Calculate metrics
    all_equity = np.concatenate([np.array(e) for e in equities])

    # Sharpe (annualized for 1-min data)
    returns = np.diff(all_equity) / all_equity[:-1]
    returns = returns[~np.isnan(returns) & ~np.isinf(returns)]
    if len(returns) > 0 and np.std(returns) > 0:
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(525600)
    else:
        sharpe = 0.0

    # Max Drawdown
    peak = np.maximum.accumulate(all_equity)
    drawdown = (peak - all_equity) / peak
    max_dd = np.max(drawdown)

    # Win rate
    profitable = sum(1 for r in total_returns if r > 0)
    win_rate = profitable / len(total_returns) if total_returns else 0.0

    # Profit factor
    profits = [r for r in returns if r > 0]
    losses = [abs(r) for r in returns if r < 0]
    profit_factor = sum(profits) / sum(losses) if losses else 1.0

    return {
        'sharpe': sharpe,
        'max_dd': max_dd,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'total_return': np.mean(total_returns),
        'total_trades': np.mean(trades_list),
        'final_equity': np.mean([e[-1] for e in equities]),
    }


def main():
    print("=" * 70)
    print("  V12 vs V13 Model Comparison")
    print("=" * 70)

    # Load data
    print("\n[1/4] Loading data...")
    df = load_data()
    print(f"  Loaded {len(df)} bars")

    # Split data
    split_idx = int(len(df) * 0.7)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    eval_df = df.iloc[split_idx:].reset_index(drop=True)
    print(f"  Train: {len(train_df)}, Eval: {len(eval_df)}")

    # Load V12 baseline model
    print("\n[2/4] Loading V12 baseline model...")
    if not V12_MODEL_PATH.exists():
        print(f"  Model not found: {V12_MODEL_PATH}")
        print("  Skipping V12 evaluation")
        v12_metrics = None
    else:
        from backend.rl.env_v12 import AutoBTCTradingEnvV12
        v12_model = PPO.load(str(V12_MODEL_PATH))
        v12_env = AutoBTCTradingEnvV12(df=eval_df, max_leverage=7.0, seq_len=30)
        print("\n[3/4] Running V12 backtest...")
        v12_metrics = run_backtest(v12_env, v12_model, n_episodes=5)
        print(f"  V12 Sharpe: {v12_metrics['sharpe']:.3f}")
        print(f"  V12 Win Rate: {v12_metrics['win_rate']*100:.1f}%")
        print(f"  V12 Profit Factor: {v12_metrics['profit_factor']:.2f}")
        print(f"  V12 Max DD: {v12_metrics['max_dd']*100:.2f}%")

    # Run V13 with advanced features
    print("\n[4/4] Running V13 backtest...")
    from backend.rl.env_v13 import AutoBTCTradingEnvV13

    v13_env = AutoBTCTradingEnvV13(
        df=eval_df,
        max_leverage=7.0,
        seq_len=30,
        use_advanced_features=True,
    )

    # Use same V12 model but observation space differs so we'll train a new V13 model
    print("  Creating V13 model...")
    v13_model = PPO("MlpPolicy", v13_env, verbose=0)
    v13_model.learn(total_timesteps=50000)

    v13_metrics = run_backtest(v13_env, v13_model, n_episodes=5)
    print(f"  V13 Sharpe: {v13_metrics['sharpe']:.3f}")
    print(f"  V13 Win Rate: {v13_metrics['win_rate']*100:.1f}%")
    print(f"  V13 Profit Factor: {v13_metrics['profit_factor']:.2f}")
    print(f"  V13 Max DD: {v13_metrics['max_dd']*100:.2f}%")

    # Summary
    print("\n" + "=" * 70)
    print("  COMPARISON SUMMARY")
    print("=" * 70)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    if v12_metrics:
        print(f"  {'Metric': <20} {'V12 Baseline': <20} {'V13 (+MTF)': <20}")
        print(f"  {'Sharpe': <20} {v12_metrics['sharpe']:>20.2f} | {v13_metrics['sharpe']:>20.2f}")
        print(f"  {'Win Rate': <20} {v12_metrics['win_rate']*100:.1f}% | {v13_metrics['win_rate']*100:.1f}%")
        print(f"  {'Profit Factor': <20} {v12_metrics['profit_factor']:>20.2f} | {v13_metrics['profit_factor']:>20.2f}")
        print(f"  {'Max DD': <20} {v12_metrics['max_dd']*100:.2f}% | {v13_metrics['max_dd']*100:.2f}%")
        print(f"  {'Total Return': <20} {v12_metrics['total_return']*100:.2f}% | {v13_metrics['total_return']*100:.2f}%")

        # Save results
        results = {
            'timestamp': timestamp,
            'v12': v12_metrics,
            'v13': v13_metrics,
        }
        results_path = RESULTS_DIR / f"v12_v13_comparison_{timestamp}.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n  Results saved to: {results_path}")


if __name__ == "__main__":
    main()
