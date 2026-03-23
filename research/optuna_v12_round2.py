"""
V12 Sniper Round 2 - 精选交易优化
================================

基于 Round 1 最佳参数进行深度优化:
- Round 1 最佳: Sharpe=12.51, WinRate=100%, Return=+2.90%
- 目标: 进一步提升精选交易质量

优化重点:
1. 更高的胜率 (Win Rate > 95%)
2. 更低的交易频率 (Trades < 100)
3. 更高的盈亏比 (Profit Factor > 1.5)
4. 更低的回撤 (Max DD < 5%)

搜索空间 (基于 Round 1 最佳参数微调):
  Environment:
    - max_leverage: [1, 2, 3] (精选低杠杆)
    - seq_len: [40, 45, 50, 55] (围绕45)
    - trailing_stop: [0.015, 0.02, 0.025] (围绕0.02)
    - min_hold_steps: [8, 10, 12, 15] (更长的持仓时间)

  PPO:
    - learning_rate: [1e-4, 3e-4, 5e-4]
    - n_steps: [1024, 2048]
    - gamma: [0.99, 0.995]
    - ent_coef: [0.0, 0.005]
"""

import sys
import os
import time
import json
import warnings
import logging
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Suppress verbose logging
logging.getLogger("RegimeDetector").setLevel(logging.ERROR)
logging.getLogger("EVENT_ENGINE").setLevel(logging.ERROR)

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import pandas as pd
import numpy as np
import torch

warnings.filterwarnings('ignore')

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

# ============================================================================
# Configuration
# ============================================================================

N_TRIALS = 30
N_EVAL_EPISODES = 5
TRAIN_TIMESTEPS = 50000  # More steps for better convergence
SEED = 42

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "historical_1m_dataset.parquet"
OUTPUT_DIR = PROJECT_ROOT / "research" / "optimization_results"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# Global data containers
train_df = None
eval_df = None


# ============================================================================
# Data Loading
# ============================================================================

def load_data():
    """Load historical data for training and evaluation."""
    global train_df, eval_df

    if train_df is not None:
        return train_df, eval_df

    print(f"Loading data from {DATA_PATH}")
    df = pd.read_parquet(DATA_PATH)

    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', errors='coerce')
        df = df.dropna(subset=['timestamp'])

    # Filter valid data
    df = df[df['volume'] > 0].reset_index(drop=True)
    print(f"  Loaded {len(df):,} rows")

    # Split: 70% train, 30% eval
    split_idx = int(len(df) * 0.7)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    eval_df = df.iloc[split_idx:].reset_index(drop=True)

    print(f"  Train: {len(train_df):,} bars")
    print(f"  Eval:  {len(eval_df):,} bars")

    return train_df, eval_df


# ============================================================================
# Evaluation Metrics
# ============================================================================

def evaluate_model(model, env, n_episodes=5):
    """
    Evaluate model performance with focus on selective trading.
    """
    equity_curves = []
    all_trades = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=SEED + ep)
        equity = [100000.0]
        positions = [0.0]
        trades = []
        prev_position = 0.0

        done = False
        steps = 0
        max_steps = min(3000, len(env.df) - 100)

        while not done and steps < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            equity.append(info.get('net_worth', equity[-1]))
            current_pos = info.get('leverage', 0.0)
            positions.append(current_pos)

            # Track trades
            if abs(current_pos - prev_position) > 0.1:
                trades.append({
                    'step': steps,
                    'position': current_pos,
                })
            prev_position = current_pos
            steps += 1

        equity_curves.append(equity)
        all_trades.extend(trades)

    # Aggregate metrics
    all_equity = np.concatenate([np.array(e) for e in equity_curves])

    initial = 100000.0
    final = np.mean([e[-1] for e in equity_curves])
    total_return = (final - initial) / initial

    # Drawdown
    peak = np.maximum.accumulate(all_equity)
    drawdown = (peak - all_equity) / peak
    max_dd = np.max(drawdown)

    # Returns for Sharpe
    returns = np.diff(all_equity) / all_equity[:-1]
    returns = returns[~np.isnan(returns) & ~np.isinf(returns)]

    if len(returns) > 0 and np.std(returns) > 0:
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(525600)
    else:
        sharpe = 0.0

    # Win rate (episodes with positive return)
    wins = sum(1 for e in equity_curves if e[-1] > e[0])
    win_rate = wins / len(equity_curves) if equity_curves else 0.0

    # Profit factor
    profits = [r for r in returns if r > 0]
    losses = [abs(r) for r in returns if r < 0]
    profit_factor = sum(profits) / sum(losses) if losses and sum(losses) > 0 else 1.0

    # Trade count
    total_trades = len(all_trades)
    avg_trades_per_episode = total_trades / n_episodes if n_episodes > 0 else 0

    return {
        'sharpe': sharpe,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'max_dd': max_dd,
        'total_return': total_return,
        'final_equity': final,
        'total_trades': total_trades,
        'avg_trades_per_episode': avg_trades_per_episode,
    }


# ============================================================================
# Optuna Objective
# ============================================================================

def objective(trial: optuna.Trial) -> float:
    """Optuna objective: maximize selective trading quality."""

    # ── Environment Parameters (精选交易优化) ─────────────────────────
    max_leverage = trial.suggest_categorical('max_leverage', [1, 2, 3])
    seq_len = trial.suggest_categorical('seq_len', [40, 45, 50, 55])
    min_hold = trial.suggest_categorical('min_hold_steps', [8, 10, 12, 15])

    # ── PPO Hyperparameters ────────────────────────────────────────
    learning_rate = trial.suggest_categorical('learning_rate', [1e-4, 3e-4, 5e-4])
    n_steps = trial.suggest_categorical('n_steps', [1024, 2048])
    gamma = trial.suggest_categorical('gamma', [0.99, 0.995])
    ent_coef = trial.suggest_categorical('ent_coef', [0.0, 0.005])

    # ── Create Environment ─────────────────────────────────────────
    try:
        from backend.rl.env_v12 import AutoBTCTradingEnvV12

        train_env = AutoBTCTradingEnvV12(
            df=train_df,
            max_leverage=float(max_leverage),
            seq_len=seq_len,
        )
        train_env.min_hold_steps = min_hold

        eval_env = AutoBTCTradingEnvV12(
            df=eval_df,
            max_leverage=float(max_leverage),
            seq_len=seq_len,
        )
        eval_env.min_hold_steps = min_hold

        # Wrap for SB3
        train_env = DummyVecEnv([lambda e=train_env: e])

    except Exception as e:
        print(f"  Trial {trial.number}: Env creation failed: {e}")
        raise optuna.exceptions.TrialPruned(f"Env error: {e}")

    # ── Train PPO Model ────────────────────────────────────────────
    try:
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            gamma=gamma,
            ent_coef=ent_coef,
            verbose=0,
            seed=SEED,
            device='auto',
        )

        model.learn(total_timesteps=TRAIN_TIMESTEPS, progress_bar=False)

    except Exception as e:
        print(f"  Trial {trial.number}: Training failed: {e}")
        raise optuna.exceptions.TrialPruned(f"Training error: {e}")

    # ── Evaluate Model ─────────────────────────────────────────────
    try:
        # Unwrap eval env
        if hasattr(eval_env, 'envs'):
            test_env = eval_env.envs[0]
        else:
            test_env = eval_env

        metrics = evaluate_model(model, test_env, n_episodes=N_EVAL_EPISODES)
    except Exception as e:
        print(f"  Trial {trial.number}: Evaluation failed: {e}")
        raise optuna.exceptions.TrialPruned(f"Eval error: {e}")

    sharpe = metrics['sharpe']
    win_rate = metrics['win_rate']
    pf = metrics['profit_factor']
    max_dd = metrics['max_dd']
    total_ret = metrics['total_return']
    trades = metrics['total_trades']

    # ── Selective Trading Bonuses/Penalties ─────────────────────────
    # Bonus for high win rate
    wr_bonus = 1.0 if win_rate >= 0.8 else (0.8 if win_rate >= 0.5 else 0.5)

    # Bonus for fewer trades (selective trading)
    if trades < 50:
        trade_bonus = 1.2
    elif trades < 100:
        trade_bonus = 1.1
    elif trades < 200:
        trade_bonus = 1.0
    else:
        trade_bonus = 0.8

    # Penalty for high drawdown
    dd_penalty = 1.0 if max_dd < 0.05 else (0.8 if max_dd < 0.10 else 0.5)

    # Combined objective
    adjusted_sharpe = sharpe * wr_bonus * trade_bonus * dd_penalty

    # Prune obviously bad trials
    if total_ret < -0.10:
        raise optuna.exceptions.TrialPruned("Return < -10%")
    if max_dd > 0.20:
        raise optuna.exceptions.TrialPruned("MaxDD > 20%")
    if trades > 500:
        raise optuna.exceptions.TrialPruned("Too many trades (>500)")

    # Log result
    status = "OK" if (win_rate >= 0.6 and pf >= 1.0) else "--"
    print(f"  Trial {trial.number:3d}: Lev={max_leverage} Seq={seq_len:2d} "
          f"Hold={min_hold:2d} | "
          f"Sharpe={sharpe:6.2f} WR={win_rate:5.1%} PF={pf:4.2f} "
          f"DD={max_dd:5.1%} Ret={total_ret:6.1%} Trades={trades:3d} [{status}]")

    # Store metrics for later analysis
    trial.set_user_attr('metrics', metrics)
    trial.set_user_attr('params', {
        'max_leverage': max_leverage,
        'seq_len': seq_len,
        'min_hold_steps': min_hold,
        'learning_rate': learning_rate,
        'n_steps': n_steps,
        'gamma': gamma,
        'ent_coef': ent_coef,
    })

    return adjusted_sharpe


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("  V12 SNIPER - 精选交易优化 (ROUND 2)")
    print("=" * 80)
    print(f"  Trials: {N_TRIALS} | Train Steps: {TRAIN_TIMESTEPS:,} | Eval Episodes: {N_EVAL_EPISODES}")
    print("=" * 80)
    print("  目标: WinRate > 95%, Trades < 100, ProfitFactor > 1.5, MaxDD < 5%")
    print("=" * 80)

    # Load data
    print("\nLoading data...")
    load_data()

    # Create study
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )

    # Run optimization
    print(f"\nStarting {N_TRIALS} optimization trials...\n")
    start_time = time.time()

    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

    elapsed = time.time() - start_time

    # ── Results Report ─────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  V12 ROUND 2 OPTIMIZATION COMPLETE")
    print("=" * 80)
    print(f"  Elapsed: {elapsed/60:.1f} minutes")
    print(f"  Best Trial: #{study.best_trial.number}")
    print(f"  Best Objective: {study.best_value:.4f}")

    print("\n  Best Parameters:")
    best_params = study.best_trial.user_attrs.get('params', {})
    for k, v in best_params.items():
        print(f"    {k}: {v}")

    best_metrics = study.best_trial.user_attrs.get('metrics', {})
    print("\n  Best Metrics:")
    print(f"    Sharpe Ratio:  {best_metrics['sharpe']:.3f}")
    print(f"    Win Rate:      {best_metrics['win_rate']*100:.1f}%")
    print(f"    Profit Factor: {best_metrics['profit_factor']:.2f}")
    print(f"    Max Drawdown:  {best_metrics['max_dd']*100:.2f}%")
    print(f"    Total Return:  {best_metrics['total_return']*100:.2f}%")
    print(f"    Total Trades:  {best_metrics['total_trades']}")

    # Save results
    results = {
        'timestamp': datetime.now().isoformat(),
        'round': 2,
        'n_trials': N_TRIALS,
        'best_trial': study.best_trial.number,
        'best_value': float(study.best_value),
        'best_params': best_params,
        'best_metrics': best_metrics,
        'elapsed_seconds': elapsed,
    }

    results_path = OUTPUT_DIR / f"optuna_v12_round2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to: {results_path}")

    # Save study database
    study_path = OUTPUT_DIR / f"optuna_study_v12_round2.pkl"
    import joblib
    joblib.dump(study, study_path)
    print(f"  Study saved to: {study_path}")

    # ── Retrain Best Model with Full Timesteps ─────────────────────
    print("\n" + "=" * 80)
    print("  RETRAINING BEST MODEL WITH 200K TIMESTEPS")
    print("=" * 80)

    from backend.rl.env_v12 import AutoBTCTradingEnvV12

    best_env = AutoBTCTradingEnvV12(
        df=train_df,
        max_leverage=float(best_params['max_leverage']),
        seq_len=best_params['seq_len'],
    )
    best_env.min_hold_steps = best_params['min_hold_steps']

    best_env_vec = DummyVecEnv([lambda e=best_env: e])

    final_model = PPO(
        "MlpPolicy",
        best_env_vec,
        learning_rate=best_params['learning_rate'],
        n_steps=best_params['n_steps'],
        gamma=best_params['gamma'],
        ent_coef=best_params['ent_coef'],
        verbose=1,
        seed=SEED,
        device='auto',
    )

    print(f"  Training for 200,000 timesteps...")
    final_model.learn(total_timesteps=200000, progress_bar=False)

    # Save final model
    MODEL_DIR = PROJECT_ROOT / "data" / "models"
    MODEL_DIR.mkdir(exist_ok=True, parents=True)
    model_path = MODEL_DIR / f"ppo_v12_sniper_round2_{datetime.now().strftime('%Y%m%d_%H%M')}.zip"
    final_model.save(str(model_path))
    print(f"  Model saved to: {model_path}")

    # Final evaluation
    final_metrics = evaluate_model(final_model, best_env, n_episodes=10)
    print("\n  Final Evaluation (10 episodes):")
    print(f"    Sharpe Ratio:  {final_metrics['sharpe']:.3f}")
    print(f"    Win Rate:      {final_metrics['win_rate']*100:.1f}%")
    print(f"    Profit Factor: {final_metrics['profit_factor']:.2f}")
    print(f"    Max Drawdown:  {final_metrics['max_dd']*100:.2f}%")
    print(f"    Total Return:  {final_metrics['total_return']*100:.2f}%")
    print(f"    Total Trades:  {final_metrics['total_trades']}")
