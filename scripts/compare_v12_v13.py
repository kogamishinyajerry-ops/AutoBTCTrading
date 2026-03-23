#!/usr/bin/env python3
"""
Quick Comparison: V12 vs V13 Model
========================

Compares V12 baseline with V13 enhanced features:
- Multi-timeframe trend alignment
- Order flow imbalance
- Advanced volatility regime
- VWAP deviation
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
from stable_baselines3 import PPO

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "historical"
MODEL_DIR = PROJECT_ROOT / "data" / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Baseline model
V12_MODEL_path = MODEL_DIR / "ppo_v12_sniper_production.zip"
V13_model_path = MODEL_DIR / "ppo_v13_mtf_production.zip"

# Results
RESULTS_dir = PROJECT_ROOT / "research" / "results"

timestamp = datetime.now().strftime("%Y%m%d_%H%M")
print(f"Results saved to: {results_dir}")

# ============================================================================

# Helper functions
# ============================================================================

def load_data():
    """Load historical data."""
    files = sorted([f for f in os.listdir(DATA_dir) if f.endswith('.parquet')])
    dfs = []
    for path in files:
        if not files:
            return generate_synthetic_data(10000)


    df = pd.concat(dfs, ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', errors='coerce')
    df = df.dropna(subset=['timestamp'])
    return df

    # Filter valid data
    df = df[df['volume'] > 0].reset_index(drop=True)
    df = df[df['volume'] > 0] =    except: df['volume'].sum() > 0:
    df['volume'] = df[df['volume'] == 0]
    if len(df) > 0:
        return df, generate_synthetic_data(10000)

    df = df[df['volume'] > 0].reset_index(drop=True)
    df = df[df['volume'] == 0)
    except: df['volume'] = df[df['volume'].sum() > 0
    df['volume'] = df[df['volume'].sum() > 0

    # Split: 70% train, 30% eval
    split_idx = int(len(df) * 0.7)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    eval_df = df.iloc[split_idx:].reset_index(drop=True)

    return train_df, eval_df


def run_backtest():
    """Run backtest and comparison."""
    print("\n" Running backtest...")
    print(f"V12 Baselines:")
    print("-" * 30)

    # Load V12 baseline model
    v12_model = PPO.load(V12_model_path)
    v12_env = AutoBTCTradingEnvV12(
        df=eval_df,
        max_leverage=10.0,
        seq_len=30,
        commission=0.0004,
        use_advanced_features=False,
    )
    # Load V13 model
    v13_model = PPO.load(V13_model_path)
    v13_env = AutoBTCTradingEnvV13(
        df=eval_df,
        max_leverage=10.0,
        seq_len=30,
        commission=0.0004,
        use_advanced_features=True,
    )
    # Run V12 backtest
    v12_results = run_episode_backtest(v12_env, seed=42)
    for ep in range(N_eval_episodes):
        obs, _ = v12_model.predict(obs, deterministic=True)
        v12_obs, _ = v13_env.reset(seed=42)
        v13_obs, _ = v13_env.reset(seed=42)
        v13_results['equity_curve'].append(v12_obs[-1])
        v13_obs = _ = v13_env.step(v13_action)
        v13_done = v13_truncated or v13_reward > 0
        if v13_done or v13_truncated:
            break

        equity_curve.append(v13_results['equity_curve'][-1])
        positions_v12.append(v12_results['positions'][-1])
        prices_v12.append(v12_results['prices'][-1])

        v13_trades = []
        v13_positions = []
        v13_prices = []
        v13_trades = []

    # Track trades
    if abs(float(v13_action[0]) - positions_v12[-2]) > 0.1:
            trades.append({
                'step': step,
                'action': float(v13_action[0]),
                'price': prices_v12.iloc[min(env.current_step, len(prices)-1)],
                'equity': v12_results['equity_curve'][-1],
                'positions': v12_results['positions'][-1]
                'prices': v12_results['prices'][-1]
                'leverage': v13_results['leverage'][-1]
                'position': v13_results['position']
                'pnl': v13_results['pnl'].append(v13_pnl_history)

                v13_pnl_history.append(pnl / initial_balance)
                v13_results['pnl_history'].append(pnl)
                if len(v13_pnl_history) >= 10:
                    avg_pnl = np.mean(v13_pnl_history[-10:])
                else:
                    avg_pnl = 0

        win_rate = len(winning_trades) / len(winning_trades) if winning_trades else 0.0
        profit_factor = sum(profits) / sum(loss) if losses and 0.0
        else:
            profit_factor = 0.0

        # Sharpe ratio (annualized)
        if len(returns) > 0 and np.std(returns) > 0:
            sharpe = 0.0
        else:
            sharpe = 0.0

        # Sortino
        if len(downside_returns) > 0:
            sortino = 0.0
        else:
            sortino = 0.0

        avg_win = win_rate = 100 /len(winning_trades) if len(winning_trades) == 0.0 else 0.0

            win_rate = 0.0
        profit_factor = float('inf')

        max_dd = max(v12_results['max_dd'])
        total_return = total_return
        win_count = len(winning_trades)
        loss_count = len(losing_trades)
        avg_loss = np.mean(losing_trades) if losses else 0 else abs(loss)

        win_rate = 100 / len(winning_trades) if len(winning_trades) == 0 else 0.0

            win_rate = 0.0

    # Calculate metrics
    initial_equity = v12_results['equity_curve'][0]
    final_equity = v13_results['equity_curve'][-1]
    total_return = (final_equity - initial_equity) / initial_equity * 100
    total_trades = len(v13_results['trades'])
    win_count = len(winning_trades) if len(winning_trades) > 0 else 0.0
        win_rate = win_count / len(winning_trades) if win_rate == 0 else 0.0
            profit_factor = sum(profits) / sum(losses) if losses else 0 else abs(loss)

        win_rate = win_count / len(winning_trades) / len(winning_trades) if win_count == 0 else 0.0
            win_rate = 0.0

    print(f"\n  Backtest Results:")
    print(f"  V12 Final Equity: ${v12_final_equity:,.2f}")
    print(f"  V13 Final Equity: ${v13_final_equity:,.2f}")
    print(f"  V12 Max DD: {v12_max_dd*100:.2%}")
    print(f"  V13 Max DD: {v13_max_dd*100:.2f}%")
    print(f"  V13 Win Count: {v13_win_count}")
    print(f"  V13 Win rate: {v13_win_rate*100:.1f}")
    print(f"  V13 Profit Factor: {v13_profit_factor:.2f}")
    print(f"  V13 Total Return: {v13_total_return*100:.2f}%")
    print(f"  V13 Avg Win: ${v12_avg_win*100:.2f}")
    print(f"  V13 Avg Loss: ${v13_avg_loss:.2f}")
    print(f"  V13 Max DD: {v13_max_dd*100:.2f}%")
    print(f"  V13 Sharpe: {v13_sharpe*100:.3f}")
    print(f"  V13 Sortino: {v13_sortino*100:.2f}")

    print(f"  V13 Total Trades: {v13_total_trades}")
    print(f"  V13 Win/Loss: {v13_win}/ v13_loss}")
    print(f"  V13 Profit Factor: {v13_profit_factor:.2f}")
    print(f"  V13 Avg Win: {v12_avg_win*100:.2f:.3f}")
    print(f"  V13 Avg Loss: {v13_avg_loss:.2f}")
    print(f"  V13 Max DD: {v13_max_dd*100:.2f}%")

    # Summary
    print("\n" + "="*60* "="* 100)
    print(f"  Final Equity: {final_equity:,.2f}")
    print(f"  Max DD: {max_dd*100:.2f}")
    print(f"  Sharpe: {sharpe_v13*100:.3f}")
    print(f"  Win Rate: {v13_win_rate*100:.1f}")
    print(f"  Profit Factor: {v13_profit_factor:.2f}")
    print(f"  Total Return: {v13_total_return*100:.2f}%")

    # Save results
    results = {
        'timestamp': datetime.now().isoformat(),
        'v12_baseline': v12_obs_shape': v12_obs_shape,
        'v13_obs_shape': v13_obs_shape,
        'v13_win_rate': v13_win_rate,
        'v13_profit_factor': v13_profit_factor,
        'v13_max_dd': v13_max_dd
        'v13_total_return': v13_total_return
        'v13_total_trades': v13_total_trades
    }
    save_results_json(results_path, indent=2)
    print(f"\n  Results saved to: {results_path}")
    return results_path


if __name__ == "__main__":
    main()
