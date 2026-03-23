"""
V13 Hyperparameter Optimization with Optuna
============================================

OpenClaw V13 Optimization Agent

Optimizes V13 Multi-Alpha model for:
- Sharpe Ratio > 1.0
- Win Rate > 50%
- Max DD < 5%
- Total Return > 5%

Search Space:
- PPO: learning_rate, n_steps, batch_size, gamma, ent_coef
- Env: max_leverage, trailing_stop, min_hold_steps
"""

import sys
import os
import time
import json
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).parent.parent))

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import pandas as pd
import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

# ============================================================================
# Configuration
# ============================================================================

N_TRIALS = 25  # 25 trials for optimization
QUICK_TRAIN_STEPS = 10000  # Quick training for each trial
FULL_TRAIN_STEPS = 100000  # Full training with best params
N_EVAL_EPISODES = 5
SEED = 42

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "historical_1m_dataset.parquet"
OUTPUT_DIR = PROJECT_ROOT / "research" / "results"
MODEL_DIR = PROJECT_ROOT / "data" / "models"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
MODEL_DIR.mkdir(exist_ok=True, parents=True)

# Search space as specified
SEARCH_SPACE = {
    'learning_rate': [1e-5, 3e-5, 1e-4, 3e-4],
    'n_steps': [1024, 2048, 4096],
    'batch_size': [32, 64, 128],
    'gamma': [0.99, 0.995, 0.999],
    'ent_coef': [0.001, 0.005, 0.01, 0.02],
    'max_leverage': [3.0, 5.0, 7.0],
    'trailing_stop': [0.01, 0.015, 0.02],
    'min_hold_steps': [2, 4, 6],
}

# Global data
train_df = None
eval_df = None


# ============================================================================
# Data Loading
# ============================================================================

def load_data():
    """Load and split historical data."""
    global train_df, eval_df

    if train_df is not None:
        return train_df, eval_df

    print(f"Loading data from {DATA_PATH}")
    df = pd.read_parquet(DATA_PATH)
    print(f"  Loaded {len(df):,} rows")

    # Process timestamps
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', errors='coerce')
        df = df.dropna(subset=['timestamp'])

    # Filter valid data
    df = df[df['volume'] > 0].reset_index(drop=True)
    print(f"  Valid rows: {len(df):,}")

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
    Comprehensive evaluation across multiple episodes.

    Returns: dict with sharpe, win_rate, profit_factor, max_dd, total_return
    """
    equity_curves = []
    all_trades = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=SEED + ep)
        equity = [100000.0]
        positions = [0.0]
        trades = []
        done = False
        steps = 0
        max_steps = min(2000, len(env.df) - 100)
        prev_position = 0.0

        while not done and steps < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            equity.append(info.get('net_worth', equity[-1]))
            positions.append(info.get('leverage', 0.0))

            # Track trades
            if abs(positions[-1] - prev_position) > 0.5:
                trades.append({
                    'step': steps,
                    'position': positions[-1],
                    'pnl': equity[-1] - equity[-2] if len(equity) > 1 else 0,
                })
            prev_position = positions[-1]
            steps += 1

        equity_curves.append(equity)
        all_trades.extend(trades)

    # Aggregate metrics
    all_equity = np.concatenate([np.array(e) for e in equity_curves])

    initial = 100000.0
    final = np.mean([e[-1] for e in equity_curves])
    total_return = (final - initial) / initial

    # Max Drawdown
    peak = np.maximum.accumulate(all_equity)
    drawdown = (peak - all_equity) / peak
    max_dd = np.max(drawdown)

    # Returns for Sharpe
    returns = np.diff(all_equity) / all_equity[:-1]
    returns = returns[~np.isnan(returns) & ~np.isinf(returns)]

    if len(returns) > 0 and np.std(returns) > 0:
        # Annualize for 1-min data: sqrt(525600)
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(525600)
    else:
        sharpe = 0.0

    # Win Rate (episodes with positive return)
    wins = sum(1 for e in equity_curves if e[-1] > e[0])
    win_rate = wins / len(equity_curves) if equity_curves else 0.0

    # Profit Factor
    profits = [r for r in returns if r > 0]
    losses = [abs(r) for r in returns if r < 0]
    profit_factor = sum(profits) / sum(losses) if losses and sum(losses) > 0 else 1.0

    # Trade-level win rate
    winning_trades = sum(1 for t in all_trades if t.get('pnl', 0) > 0)
    trade_win_rate = winning_trades / len(all_trades) if all_trades else 0.0

    return {
        'sharpe': float(sharpe),
        'win_rate': float(win_rate),
        'trade_win_rate': float(trade_win_rate),
        'profit_factor': float(profit_factor),
        'max_dd': float(max_dd),
        'total_return': float(total_return),
        'final_equity': float(final),
        'total_trades': len(all_trades),
    }


# ============================================================================
# Optuna Objective
# ============================================================================

def objective(trial: optuna.Trial) -> float:
    """Optimization objective: maximize risk-adjusted return."""

    # ── Sample Hyperparameters ─────────────────────────────────────
    learning_rate = trial.suggest_categorical('learning_rate', SEARCH_SPACE['learning_rate'])
    n_steps = trial.suggest_categorical('n_steps', SEARCH_SPACE['n_steps'])
    batch_size = trial.suggest_categorical('batch_size', SEARCH_SPACE['batch_size'])
    gamma = trial.suggest_categorical('gamma', SEARCH_SPACE['gamma'])
    ent_coef = trial.suggest_categorical('ent_coef', SEARCH_SPACE['ent_coef'])
    max_leverage = trial.suggest_categorical('max_leverage', SEARCH_SPACE['max_leverage'])
    trailing_stop = trial.suggest_categorical('trailing_stop', SEARCH_SPACE['trailing_stop'])
    min_hold_steps = trial.suggest_categorical('min_hold_steps', SEARCH_SPACE['min_hold_steps'])

    # ── Create Environment ─────────────────────────────────────────
    try:
        from backend.rl.env_v13 import AutoBTCTradingEnvV13

        train_env = AutoBTCTradingEnvV13(
            df=train_df,
            max_leverage=max_leverage,
            seq_len=30,
            use_advanced_features=True,
        )
        train_env.min_hold_steps = min_hold_steps
        train_env.trailing_stop_threshold = trailing_stop

        eval_env = AutoBTCTradingEnvV13(
            df=eval_df,
            max_leverage=max_leverage,
            seq_len=30,
            use_advanced_features=True,
        )
        eval_env.min_hold_steps = min_hold_steps
        eval_env.trailing_stop_threshold = trailing_stop

    except Exception as e:
        print(f"  Trial {trial.number}: Env creation failed: {e}")
        raise optuna.exceptions.TrialPruned(f"Env error: {e}")

    # Wrap for SB3
    train_env_vec = DummyVecEnv([lambda: train_env])

    # ── Train PPO Model ────────────────────────────────────────────
    try:
        model = PPO(
            "MlpPolicy",
            train_env_vec,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            gamma=gamma,
            ent_coef=ent_coef,
            verbose=0,
            seed=SEED,
            device='auto',
        )

        model.learn(total_timesteps=QUICK_TRAIN_STEPS, progress_bar=False)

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
    trade_wr = metrics['trade_win_rate']
    pf = metrics['profit_factor']
    max_dd = metrics['max_dd']
    total_ret = metrics['total_return']

    # ── Objective Function ─────────────────────────────────────────
    # Multi-objective: Sharpe + Win Rate - Drawdown Penalty

    # Base objective: Sharpe ratio
    objective_value = sharpe

    # Win rate bonus: +0.5 for every 10% above 50%
    if win_rate > 0.5:
        objective_value += (win_rate - 0.5) * 0.5

    # Drawdown penalty: -1 for every 5% above 5%
    if max_dd > 0.05:
        objective_value -= (max_dd - 0.05) * 20

    # Profit factor bonus
    if pf > 1.5:
        objective_value += (pf - 1.5) * 0.2

    # Prune obviously bad trials
    if total_ret < -0.15:
        raise optuna.exceptions.TrialPruned("Return < -15%")
    if max_dd > 0.30:
        raise optuna.exceptions.TrialPruned("MaxDD > 30%")

    # Log result
    status = "OK" if (sharpe > 0 and win_rate >= 0.4) else "--"
    print(f"  Trial {trial.number:3d}: LR={learning_rate:.0e} Steps={n_steps:4d} "
          f"BS={batch_size:3d} Gam={gamma:.3f} Ent={ent_coef:.3f} | "
          f"Lev={max_leverage:.1f} TS={trailing_stop:.3f} Hold={min_hold_steps} | "
          f"Sharpe={sharpe:7.2f} WR={win_rate:5.1%} PF={pf:4.2f} "
          f"DD={max_dd:5.1%} Ret={total_ret:6.1%} [{status}]")

    # Store metrics
    trial.set_user_attr('metrics', metrics)
    trial.set_user_attr('params', {
        'learning_rate': learning_rate,
        'n_steps': n_steps,
        'batch_size': batch_size,
        'gamma': gamma,
        'ent_coef': ent_coef,
        'max_leverage': max_leverage,
        'trailing_stop': trailing_stop,
        'min_hold_steps': min_hold_steps,
    })

    return objective_value


# ============================================================================
# Full Training with Best Parameters
# ============================================================================

def train_full_model(best_params: dict) -> tuple:
    """Train full model with best hyperparameters."""
    from backend.rl.env_v13 import AutoBTCTradingEnvV13

    print("\n" + "=" * 70)
    print("  TRAINING FULL MODEL WITH BEST PARAMETERS")
    print("=" * 70)

    # Create environments
    train_env = AutoBTCTradingEnvV13(
        df=train_df,
        max_leverage=best_params['max_leverage'],
        seq_len=30,
        use_advanced_features=True,
    )
    train_env.min_hold_steps = best_params['min_hold_steps']
    train_env.trailing_stop_threshold = best_params['trailing_stop']

    eval_env = AutoBTCTradingEnvV13(
        df=eval_df,
        max_leverage=best_params['max_leverage'],
        seq_len=30,
        use_advanced_features=True,
    )
    eval_env.min_hold_steps = best_params['min_hold_steps']
    eval_env.trailing_stop_threshold = best_params['trailing_stop']

    # Wrap for SB3
    train_env_vec = DummyVecEnv([lambda: train_env])

    # Create model
    model = PPO(
        "MlpPolicy",
        train_env_vec,
        learning_rate=best_params['learning_rate'],
        n_steps=best_params['n_steps'],
        batch_size=best_params['batch_size'],
        gamma=best_params['gamma'],
        ent_coef=best_params['ent_coef'],
        verbose=1,
        seed=SEED,
        device='auto',
    )

    print(f"\n  Training for {FULL_TRAIN_STEPS:,} timesteps...")
    start_time = time.time()
    model.learn(total_timesteps=FULL_TRAIN_STEPS, progress_bar=False)
    training_time = time.time() - start_time
    print(f"  Training completed in {training_time/60:.1f} minutes")

    # Save model
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_path = MODEL_DIR / f"ppo_v13_mtf_optimized_{timestamp}.zip"
    model.save(str(model_path))
    print(f"  Model saved: {model_path}")

    # Also save as production
    prod_path = MODEL_DIR / "ppo_v13_mtf_optimized.zip"
    model.save(str(prod_path))
    print(f"  Production copy: {prod_path}")

    # Evaluate
    print(f"\n  Evaluating on {N_EVAL_EPISODES * 2} episodes...")
    metrics = evaluate_model(model, eval_env, n_episodes=N_EVAL_EPISODES * 2)

    return model, model_path, metrics, training_time


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("  OPENCLAW V13 HYPERPARAMETER OPTIMIZATION")
    print("=" * 80)
    print(f"  Trials: {N_TRIALS} | Quick Steps: {QUICK_TRAIN_STEPS:,} | Full Steps: {FULL_TRAIN_STEPS:,}")
    print(f"  Target: Sharpe > 1.0 | Win Rate > 50% | Max DD < 5% | Return > 5%")
    print("=" * 80)

    # Load data
    print("\n[1/3] Loading historical data...")
    train_df, eval_df = load_data()

    # Create study
    print(f"\n[2/3] Running {N_TRIALS} optimization trials...\n")
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )

    start_time = time.time()
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    opt_elapsed = time.time() - start_time

    # Results
    print("\n" + "=" * 80)
    print("  OPTIMIZATION RESULTS")
    print("=" * 80)
    print(f"  Elapsed: {opt_elapsed/60:.1f} minutes")
    print(f"  Best Trial: #{study.best_trial.number}")
    print(f"  Best Objective: {study.best_value:.4f}")

    best_params = study.best_trial.user_attrs.get('params', {})
    best_metrics = study.best_trial.user_attrs.get('metrics', {})

    print("\n  Best Parameters:")
    for k, v in best_params.items():
        if isinstance(v, float):
            print(f"    {k}: {v:.6f}" if v < 0.01 else f"    {k}: {v:.3f}")
        else:
            print(f"    {k}: {v}")

    print("\n  Quick Eval Metrics (10k steps):")
    print(f"    Sharpe Ratio:  {best_metrics['sharpe']:.2f}")
    print(f"    Win Rate:      {best_metrics['win_rate']*100:.1f}%")
    print(f"    Profit Factor: {best_metrics['profit_factor']:.2f}")
    print(f"    Max Drawdown:  {best_metrics['max_dd']*100:.2f}%")
    print(f"    Total Return:  {best_metrics['total_return']*100:.2f}%")

    # Train full model with best params
    print(f"\n[3/3] Training full model with best parameters...")
    model, model_path, full_metrics, train_time = train_full_model(best_params)

    # Final report
    print("\n" + "=" * 80)
    print("  FINAL EVALUATION (100k steps)")
    print("=" * 80)
    print(f"    Sharpe Ratio:  {full_metrics['sharpe']:.2f}")
    print(f"    Win Rate:      {full_metrics['win_rate']*100:.1f}%")
    print(f"    Profit Factor: {full_metrics['profit_factor']:.2f}")
    print(f"    Max Drawdown:  {full_metrics['max_dd']*100:.2f}%")
    print(f"    Total Return:  {full_metrics['total_return']*100:.2f}%")
    print(f"    Final Equity:  ${full_metrics['final_equity']:,.2f}")

    # Performance assessment
    print("\n  TARGET ASSESSMENT:")
    targets = [
        ("Sharpe > 1.0", full_metrics['sharpe'] > 1.0, full_metrics['sharpe']),
        ("Win Rate > 50%", full_metrics['win_rate'] > 0.5, f"{full_metrics['win_rate']*100:.1f}%"),
        ("Max DD < 5%", full_metrics['max_dd'] < 0.05, f"{full_metrics['max_dd']*100:.2f}%"),
        ("Return > 5%", full_metrics['total_return'] > 0.05, f"{full_metrics['total_return']*100:.2f}%"),
    ]

    for target, met, value in targets:
        status = "[+] PASS" if met else "[-] FAIL"
        print(f"    {status} {target}: {value}")

    # Save results
    results = {
        'timestamp': datetime.now().isoformat(),
        'optimization': {
            'n_trials': N_TRIALS,
            'quick_train_steps': QUICK_TRAIN_STEPS,
            'full_train_steps': FULL_TRAIN_STEPS,
            'elapsed_minutes': opt_elapsed / 60,
            'best_trial': study.best_trial.number,
            'best_objective': study.best_value,
        },
        'best_params': best_params,
        'quick_eval_metrics': best_metrics,
        'full_eval_metrics': full_metrics,
        'model_path': str(model_path),
        'targets_met': {t[0]: t[1] for t in targets},
    }

    results_path = OUTPUT_DIR / f"v13_optimization_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to: {results_path}")

    # Save study
    import joblib
    study_path = OUTPUT_DIR / f"v13_optuna_study_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
    joblib.dump(study, study_path)
    print(f"  Study saved to: {study_path}")

    print("\n" + "=" * 80)
    print("  V13 OPTIMIZATION COMPLETE")
    print("=" * 80)
