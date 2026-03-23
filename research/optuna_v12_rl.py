"""
Optuna Hyperparameter Optimization for V12 RL Sniper Model
============================================================

Round 1 Optimization: Environment + PPO Hyperparameters

Search Space:
  Environment:
    - max_leverage: [1, 3, 5, 7, 10]
    - seq_len: [15, 30, 45, 60]
    - trailing_stop_threshold: [0.01, 0.015, 0.02, 0.03]
    - min_hold_steps: [1, 3, 5, 10]

  PPO:
    - learning_rate: [1e-4, 3e-4, 1e-3]
    - n_steps: [512, 1024, 2048]
    - gamma: [0.95, 0.99, 0.999]
    - ent_coef: [0.0, 0.01, 0.02]

Objective: Sharpe Ratio (primary), with win_rate > 0.55 and PF > 2.0 as targets
"""

import sys
import os
import time
import json
import warnings
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import pandas as pd
import numpy as np
import torch

warnings.filterwarnings('ignore')

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

# ============================================================================
# Configuration
# ============================================================================

N_TRIALS = 50
N_EVAL_EPISODES = 5
TRAIN_TIMESTEPS = 30000
SEED = 42

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "historical"
OUTPUT_DIR = PROJECT_ROOT / "research" / "optimization_results"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# ============================================================================
# Data Loading
# ============================================================================

def load_data():
    """Load historical data for training and evaluation."""
    files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.parquet')])
    if not files:
        raise FileNotFoundError(f"No parquet files in {DATA_DIR}")

    dfs = []
    for f in files:
        df = pd.read_parquet(DATA_DIR / f)
        dfs.append(df)

    data = pd.concat(dfs, ignore_index=True)

    # Standardize columns
    if 'timestamp' in data.columns:
        data['timestamp'] = pd.to_datetime(data['timestamp'], unit='ms', errors='coerce')
        data = data.dropna(subset=['timestamp'])

    # Ensure required columns
    required = ['open', 'high', 'low', 'close', 'volume']
    for col in required:
        if col not in data.columns:
            raise ValueError(f"Missing required column: {col}")

    # Filter valid data
    data = data[data['volume'] > 0].reset_index(drop=True)

    # Split: 70% train, 30% eval
    split_idx = int(len(data) * 0.7)
    train_df = data.iloc[:split_idx].reset_index(drop=True)
    eval_df = data.iloc[split_idx:].reset_index(drop=True)

    return train_df, eval_df


# Note: V12 Environment is imported directly from backend.rl.env_v12
# The AutoBTCTradingEnvV12 class has configurable parameters already


# ============================================================================
# Evaluation Metrics
# ============================================================================

def evaluate_model(model, env, n_episodes=5):
    """
    Evaluate model performance across multiple episodes.

    Returns dict with: sharpe, win_rate, profit_factor, max_dd, total_return
    """
    equity_curves = []
    all_trades = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        equity = [100000.0]
        positions = [0.0]
        prices = []
        trades = []

        done = False
        steps = 0
        max_steps = min(2000, len(env.df) - 100)

        while not done and steps < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            equity.append(info.get('net_worth', equity[-1]))
            positions.append(info.get('leverage', 0.0))
            prices.append(env.df['close'].iloc[env.current_step])

            # Track trades
            if len(positions) > 1 and abs(positions[-1] - positions[-2]) > 0.5:
                trades.append({
                    'step': steps,
                    'position': positions[-1],
                    'price': prices[-1] if prices else env.df['close'].iloc[0],
                })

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

    # Win rate (simplified)
    wins = sum(1 for e in equity_curves if e[-1] > e[0])
    win_rate = wins / len(equity_curves) if equity_curves else 0.0

    # Profit factor
    profits = [r for r in returns if r > 0]
    losses = [abs(r) for r in returns if r < 0]
    profit_factor = sum(profits) / sum(losses) if losses and sum(losses) > 0 else 1.0

    return {
        'sharpe': sharpe,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'max_dd': max_dd,
        'total_return': total_return,
        'final_equity': final,
        'total_trades': len(all_trades),
    }


# ============================================================================
# Optuna Objective
# ============================================================================

def objective(trial: optuna.Trial) -> float:
    """Optuna objective: maximize risk-adjusted return."""

    # ── Environment Parameters ─────────────────────────────────────
    max_leverage = trial.suggest_categorical('max_leverage', [1, 3, 5, 7, 10])
    seq_len = trial.suggest_categorical('seq_len', [15, 30, 45, 60])
    trailing_stop = trial.suggest_categorical('trailing_stop', [0.01, 0.015, 0.02, 0.03])
    min_hold = trial.suggest_categorical('min_hold_steps', [1, 3, 5, 10])

    # ── PPO Hyperparameters ────────────────────────────────────────
    learning_rate = trial.suggest_categorical('learning_rate', [1e-4, 3e-4, 1e-3])
    n_steps = trial.suggest_categorical('n_steps', [512, 1024, 2048])
    gamma = trial.suggest_categorical('gamma', [0.95, 0.99, 0.999])
    ent_coef = trial.suggest_categorical('ent_coef', [0.0, 0.01, 0.02])

    # ── Create Environment ─────────────────────────────────────────
    try:
        from backend.rl.env_v12 import AutoBTCTradingEnvV12

        train_env = AutoBTCTradingEnvV12(
            df=train_df,
            max_leverage=float(max_leverage),
            seq_len=seq_len,
            commission=0.0004,
        )
        train_env.min_hold_steps = min_hold

        eval_env = AutoBTCTradingEnvV12(
            df=eval_df,
            max_leverage=float(max_leverage),
            seq_len=seq_len,
            commission=0.0004,
        )
        eval_env.min_hold_steps = min_hold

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
        metrics = evaluate_model(model, eval_env, n_episodes=N_EVAL_EPISODES)
    except Exception as e:
        print(f"  Trial {trial.number}: Evaluation failed: {e}")
        raise optuna.exceptions.TrialPruned(f"Eval error: {e}")

    sharpe = metrics['sharpe']
    win_rate = metrics['win_rate']
    pf = metrics['profit_factor']
    max_dd = metrics['max_dd']
    total_ret = metrics['total_return']

    # ── Constraint Penalties ───────────────────────────────────────
    # Penalize poor profit factor
    pf_penalty = min(1.0, pf / 1.5) if pf > 0 else 0.5

    # Penalize high drawdown
    dd_penalty = 1.0 if max_dd < 0.10 else max(0.5, 1.0 - max_dd)

    # Combined objective
    adjusted_sharpe = sharpe * pf_penalty * dd_penalty

    # Prune obviously bad trials
    if total_ret < -0.10:
        raise optuna.exceptions.TrialPruned("Return < -10%")
    if max_dd > 0.25:
        raise optuna.exceptions.TrialPruned("MaxDD > 25%")

    # Log result
    status = "OK" if (win_rate >= 0.4 and pf >= 1.5) else "--"
    print(f"  Trial {trial.number:3d}: Lev={max_leverage:2d} Seq={seq_len:2d} "
          f"TS={trailing_stop:.3f} Hold={min_hold:2d} | "
          f"LR={learning_rate:.0e} Steps={n_steps:4d} | "
          f"Sharpe={sharpe:6.3f} WR={win_rate:5.1%} PF={pf:4.2f} "
          f"DD={max_dd:5.1%} Ret={total_ret:6.1%} [{status}]")

    # Store metrics for later analysis
    trial.set_user_attr('metrics', metrics)
    trial.set_user_attr('params', {
        'max_leverage': max_leverage,
        'seq_len': seq_len,
        'trailing_stop': trailing_stop,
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
    print("  V12 RL SNIPER - OPTUNA HYPERPARAMETER OPTIMIZATION (ROUND 1)")
    print("=" * 80)
    print(f"  Trials: {N_TRIALS} | Train Steps: {TRAIN_TIMESTEPS} | Eval Episodes: {N_EVAL_EPISODES}")
    print("=" * 80)

    # Load data
    print("\nLoading data...")
    train_df, eval_df = load_data()
    print(f"  Train: {len(train_df)} bars ({train_df['timestamp'].min()} to {train_df['timestamp'].max()})")
    print(f"  Eval:  {len(eval_df)} bars ({eval_df['timestamp'].min()} to {eval_df['timestamp'].max()})")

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
    print("  OPTIMIZATION COMPLETE")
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

    # Save results
    results = {
        'timestamp': datetime.now().isoformat(),
        'n_trials': N_TRIALS,
        'best_trial': study.best_trial.number,
        'best_value': study.best_value,
        'best_params': best_params,
        'best_metrics': best_metrics,
        'elapsed_seconds': elapsed,
    }

    results_path = OUTPUT_DIR / f"optuna_v12_round1_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to: {results_path}")

    # Save study database
    study_path = OUTPUT_DIR / f"optuna_study_v12_round1.pkl"
    import joblib
    joblib.dump(study, study_path)
    print(f"  Study saved to: {study_path}")
