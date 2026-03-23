#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V12 vs V13 Model Comparison Script (20 Episodes)
"""

import sys
import os
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import warnings

warnings.filterwarnings('ignore')

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s'
)
logger = logging.getLogger("V12V13Comparison")

# Paths
DATA_PATH = PROJECT_ROOT / "data" / "historical_1m_dataset.parquet"
HISTORICAL_DIR = PROJECT_ROOT / "data" / "historical"
V12_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "ppo_v12_sniper_production.zip"
V13_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "ppo_v13_mtf_production.zip"
RESULTS_DIR = PROJECT_ROOT / "research" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Backtest configuration
CONFIG = {
    "initial_balance": 100000.0,
    "commission": 0.0004,
    "max_leverage": 7.0,
    "seq_len": 30,
    "n_episodes": 20,
    "eval_split": 0.30,
}


def load_historical_data():
    """Load historical data from parquet files."""
    logger.info("Loading historical data...")

    if DATA_PATH.exists():
        logger.info(f"Loading from {DATA_PATH}")
        df = pd.read_parquet(DATA_PATH)
    else:
        parquet_files = sorted(HISTORICAL_DIR.glob("*.parquet"))
        if parquet_files:
            dfs = []
            for f in parquet_files:
                logger.info(f"Loading {f}")
                dfs.append(pd.read_parquet(f))
            df = pd.concat(dfs, ignore_index=True)
        else:
            raise FileNotFoundError("No historical data found!")

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce")
        df = df.dropna(subset=["timestamp"])

    df = df[df["volume"] > 0].reset_index(drop=True)

    logger.info(f"Loaded {len(df)} bars total")
    if "timestamp" in df.columns:
        logger.info(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    return df


def split_data(df, eval_split=0.30):
    """Split data into train and evaluation sets."""
    split_idx = int(len(df) * (1 - eval_split))
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    eval_df = df.iloc[split_idx:].reset_index(drop=True)
    logger.info(f"Train set: {len(train_df)} bars")
    logger.info(f"Eval set: {len(eval_df)} bars ({eval_split*100:.0f}%)")
    return train_df, eval_df


def run_single_episode(env, model, initial_balance):
    """Run a single backtest episode."""
    obs, _ = env.reset()

    equity_curve = [initial_balance]
    trades = 0
    total_reward = 0.0
    steps = 0
    prev_position = 0.0

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        equity_curve.append(info.get("net_worth", equity_curve[-1]))
        current_position = float(action[0])
        if abs(current_position - prev_position) > 0.5:
            trades += 1
        prev_position = current_position
        steps += 1

    return {
        "equity_curve": equity_curve,
        "trades": trades,
        "total_reward": total_reward,
        "final_equity": equity_curve[-1],
        "steps": steps,
    }


def calculate_metrics(results):
    """Calculate aggregate metrics across all episodes."""
    all_equity = []
    all_trades = []
    episode_returns = []

    for r in results:
        equity = np.array(r["equity_curve"])
        all_equity.append(equity)
        all_trades.append(r["trades"])
        episode_returns.append((equity[-1] - equity[0]) / equity[0])

    combined_equity = np.concatenate(all_equity)

    returns = np.diff(combined_equity) / combined_equity[:-1]
    returns = returns[~np.isnan(returns) & ~np.isinf(returns)]

    if len(returns) > 0 and np.std(returns) > 0:
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(525600)
    else:
        sharpe = 0.0

    peak = np.maximum.accumulate(combined_equity)
    dd = (peak - combined_equity) / peak
    max_dd = np.max(dd)

    total_return = np.mean(episode_returns)
    win_rate = len([r for r in episode_returns if r > 0]) / len(episode_returns)
    profit_factor = sum([r for r in returns if r > 0]) / sum([abs(r) for r in returns if r < 0]) if sum([abs(r) for r in returns if r < 0]) > 0 else 1.0

    return {
        "sharpe": float(sharpe),
        "win_rate": float(win_rate),
        "profit_factor": float(profit_factor),
        "max_dd": float(max_dd),
        "total_return": float(total_return),
        "total_trades": sum(all_trades),
    }


def print_comparison_report(v12_metrics, v13_metrics):
    """Print formatted comparison report."""
    print("\n" + "=" * 70)
    print("  V12 vs V13 BACKTEST COMPARISON RESULTS")
    print("=" * 70)

    print(f"\n  {'Metric':<18} {'V12 Baseline':<20} {'V13 (+MTF)':<20} {'Delta':<12}")
    print("  " + "-" * 70)

    metrics_config = [
        ("Sharpe Ratio", "sharpe", ".2f"),
        ("Win Rate", "win_rate", ".1%"),
        ("Profit Factor", "profit_factor", ".2f"),
        ("Max Drawdown", "max_dd", ".2%"),
        ("Total Return", "total_return", ".2%"),
        ("Total Trades", "total_trades", "d"),
    ]

    for name, key, fmt in metrics_config:
        v12_val = v12_metrics[key]
        v13_val = v13_metrics[key]
        delta = v13_val - v12_val

        if fmt == ".1%":
            v12_str = f"{v12_val*100:.1f}%"
            v13_str = f"{v13_val*100:.1f}%"
            delta_str = f"+{delta*100:.1f}%"
        elif fmt == ".2%":
            v12_str = f"{v12_val*100:.2f}%"
            v13_str = f"{v13_val*100:.2f}%"
            delta_str = f"+{delta*100:.2f}%"
        else:
            v12_str = f"{v12_val:{fmt}}"
            v13_str = f"{v13_val:{fmt}}"
            delta_str = f"+{delta:.2f}" if delta >= 0 else f"{delta:.2f}"

        print(f"  {name:<18} {v12_str:<20} {v13_str:<20} {delta_str:<12}")

    print("\n" + "=" * 70)
    print("  ANALYSIS")
    print("=" * 70)

    sharpe_imp = "IMPROVED" if v13_metrics["sharpe"] > v12_metrics["sharpe"] else "DEGRADED"
    win_rate_imp = "IMPROVED" if v13_metrics["win_rate"] > v12_metrics["win_rate"] else "DEGRADED"
    dd_imp = "IMPROVED" if v13_metrics["max_dd"] < v12_metrics["max_dd"] else "DEGRADED"
    return_imp = "IMPROVED" if v13_metrics["total_return"] > v12_metrics["total_return"] else "DEGRADED"

    print(f"  Sharpe Ratio:  {sharpe_imp}")
    print(f"  Win Rate:      {win_rate_imp}")
    print(f"  Max Drawdown:  {dd_imp}")
    print(f"  Total Return:  {return_imp}")
    print("=" * 70)


def save_results(v12_metrics, v13_metrics):
    """Save comparison results to JSON file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    results_path = RESULTS_DIR / f"v12_v13_comparison_{timestamp}.json"

    results = {
        "timestamp": timestamp,
        "config": CONFIG,
        "v12": v12_metrics,
        "v13": v13_metrics,
        "comparison": {
            "sharpe_delta": v13_metrics["sharpe"] - v12_metrics["sharpe"],
            "win_rate_delta": v13_metrics["win_rate"] - v12_metrics["win_rate"],
            "profit_factor_delta": v13_metrics["profit_factor"] - v12_metrics["profit_factor"],
            "max_dd_delta": v13_metrics["max_dd"] - v12_metrics["max_dd"],
            "total_return_delta": v13_metrics["total_return"] - v12_metrics["total_return"],
        }
    }

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Results saved to {results_path}")
    return results_path


def main():
    print("\n" + "=" * 70)
    print("  V12 vs V13 MODEL COMPARISON")
    print("  OpenClaw Backtest Agent")
    print("=" * 70)

    # Check models exist
    if not V12_MODEL_PATH.exists():
        logger.error(f"V12 model not found: {V12_MODEL_PATH}")
        return
    if not V13_MODEL_PATH.exists():
        logger.error(f"V13 model not found: {V13_MODEL_PATH}")
        return

    logger.info(f"V12 Model: {V12_MODEL_PATH}")
    logger.info(f"V13 Model: {V13_MODEL_PATH}")

    # Load data
    print("\n[1/5] Loading historical data...")
    df = load_historical_data()

    # Split data
    print("\n[2/5] Splitting data (70% train, 30% eval)...")
    _, eval_df = split_data(df, CONFIG["eval_split"])

    # Import environments
    print("\n[3/5] Loading environments...")
    from backend.rl.env_v12 import AutoBTCTradingEnvV12
    from backend.rl.env_v13 import AutoBTCTradingEnvV13

    # Run V12 backtest
    print("\n[4/5] Running V12 baseline backtest...")
    v12_results = []
    for ep in range(CONFIG["n_episodes"]):
        env = AutoBTCTradingEnvV12(df=eval_df, max_leverage=CONFIG["max_leverage"], seq_len=CONFIG["seq_len"])
        result = run_single_episode(env, PPO.load(str(V12_MODEL_PATH)), CONFIG["initial_balance"])
        v12_results.append(result)
        if (ep + 1) % 5 == 0:
            logger.info(f"  Completed episode {ep+1}/{CONFIG['n_episodes']}")

    v12_metrics = calculate_metrics(v12_results)
    print(f"\n  V12 Results ({CONFIG['n_episodes']} episodes):")
    print(f"    Sharpe Ratio:    {v12_metrics['sharpe']:.2f}")
    print(f"    Win Rate:        {v12_metrics['win_rate']*100:.1f}%")
    print(f"    Profit Factor:   {v12_metrics['profit_factor']:.2f}")
    print(f"    Max Drawdown:    {v12_metrics['max_dd']*100:.2f}%")
    print(f"    Total Return:    {v12_metrics['total_return']*100:.2f}%")
    print(f"    Total Trades:    {v12_metrics['total_trades']}")

    # Run V13 backtest
    print("\n[5/5] Running V13 MTF-enhanced backtest...")
    v13_results = []
    for ep in range(CONFIG["n_episodes"]):
        env = AutoBTCTradingEnvV13(df=eval_df, max_leverage=CONFIG["max_leverage"], seq_len=CONFIG["seq_len"], use_advanced_features=True)
        result = run_single_episode(env, PPO.load(str(V13_MODEL_PATH)), CONFIG["initial_balance"])
        v13_results.append(result)
        if (ep + 1) % 5 == 0:
            logger.info(f"  Completed episode {ep+1}/{CONFIG['n_episodes']}")

    v13_metrics = calculate_metrics(v13_results)
    print(f"\n  V13 Results ({CONFIG['n_episodes']} episodes):")
    print(f"    Sharpe Ratio:    {v13_metrics['sharpe']:.2f}")
    print(f"    Win Rate:        {v13_metrics['win_rate']*100:.1f}%")
    print(f"    Profit Factor:   {v13_metrics['profit_factor']:.2f}")
    print(f"    Max Drawdown:    {v13_metrics['max_dd']*100:.2f}%")
    print(f"    Total Return:    {v13_metrics['total_return']*100:.2f}%")
    print(f"    Total Trades:    {v13_metrics['total_trades']}")

    # Print comparison report
    print_comparison_report(v12_metrics, v13_metrics)

    # Save results
    results_path = save_results(v12_metrics, v13_metrics)

    # Final summary
    print("\n" + "=" * 70)
    print("  BACKTEST COMPLETE")
    print("=" * 70)
    print(f"\n  Results saved to: {results_path}")

    return v12_metrics, v13_metrics


if __name__ == "__main__":
    main()
