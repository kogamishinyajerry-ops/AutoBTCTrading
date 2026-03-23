"""
V13 Full Training Script - Real Historical Data
================================================

Full training with 281,945 rows of real historical data.
200,000 timesteps with comprehensive evaluation.

Usage:
    python research/train_v13_full.py
"""

import sys
import os
import time
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

# ============================================================================
# Configuration
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "historical_1m_dataset.parquet"
MODEL_DIR = PROJECT_ROOT / "data" / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Optimal parameters from Round 1
OPTIMAL_PARAMS = {
    'max_leverage': 7.0,
    'seq_len': 30,
    'min_hold_steps': 4,
    'trailing_stop_threshold': 0.015,
}

# PPO hyperparameters
PPO_PARAMS = {
    'learning_rate': 3e-4,
    'n_steps': 2048,
    'batch_size': 64,
    'gamma': 0.99,
    'ent_coef': 0.01,
    'verbose': 1,
}

# Full training configuration
TRAIN_TIMESTEPS = 200000
EVAL_EPISODES = 10
TRAIN_SPLIT = 0.70  # 70% train, 30% eval


# ============================================================================
# Data Loading
# ============================================================================

def load_real_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load real historical data from parquet file."""
    print(f"\n[1/5] Loading historical data from {DATA_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Historical data not found: {DATA_PATH}")

    df = pd.read_parquet(DATA_PATH)
    print(f"  Loaded {len(df):,} rows")

    # Process timestamps
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', errors='coerce')
        df = df.dropna(subset=['timestamp'])

    # Filter valid data
    df = df[df['volume'] > 0].reset_index(drop=True)

    print(f"  Valid rows: {len(df):,}")
    if 'timestamp' in df.columns:
        print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    # Split: 70% train, 30% eval
    split_idx = int(len(df) * TRAIN_SPLIT)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    eval_df = df.iloc[split_idx:].reset_index(drop=True)

    print(f"  Train set: {len(train_df):,} bars ({TRAIN_SPLIT*100:.0f}%)")
    print(f"  Eval set:  {len(eval_df):,} bars ({(1-TRAIN_SPLIT)*100:.0f}%)")

    return train_df, eval_df


# ============================================================================
# Training Callback
# ============================================================================

class TrainingProgressCallback(BaseCallback):
    """Callback for detailed training progress logging."""

    def __init__(self, check_freq=5000, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.start_time = None
        self.episode_count = 0
        self.episode_rewards = []

    def _on_training_start(self):
        self.start_time = time.time()
        print("\n" + "=" * 60)
        print("  TRAINING PROGRESS")
        print("=" * 60)

    def _on_step(self):
        # Track episode completions
        infos = self.locals.get('infos', [])
        for info in infos:
            if 'episode' in info:
                self.episode_count += 1
                self.episode_rewards.append(info['episode']['r'])

        if self.n_calls % self.check_freq == 0:
            elapsed = time.time() - self.start_time
            progress = self.n_calls / TRAIN_TIMESTEPS * 100

            # Calculate mean reward
            if self.episode_rewards:
                recent_rewards = self.episode_rewards[-50:]
                mean_reward = np.mean(recent_rewards)
            else:
                mean_reward = 0.0

            # Estimate time remaining
            if progress > 0:
                eta_seconds = (elapsed / progress) * (100 - progress)
                eta_min = eta_seconds / 60
            else:
                eta_min = 0

            print(f"  [{self.n_calls:>8,}/{TRAIN_TIMESTEPS:,}] "
                  f"{progress:5.1f}% | "
                  f"Episodes: {self.episode_count:>4} | "
                  f"Mean Reward: {mean_reward:>8.2f} | "
                  f"ETA: {eta_min:>5.1f} min")

        return True


# ============================================================================
# Evaluation
# ============================================================================

def evaluate_model(model, eval_df, n_episodes: int = 10) -> Dict:
    """Run comprehensive evaluation with metrics."""
    from backend.rl.env_v13 import AutoBTCTradingEnvV13

    print(f"\n[5/5] Running {n_episodes}-episode evaluation...")

    env = AutoBTCTradingEnvV13(
        df=eval_df,
        max_leverage=OPTIMAL_PARAMS['max_leverage'],
        seq_len=OPTIMAL_PARAMS['seq_len'],
        use_advanced_features=True,
    )
    env.min_hold_steps = OPTIMAL_PARAMS['min_hold_steps']
    env.trailing_stop_threshold = OPTIMAL_PARAMS['trailing_stop_threshold']

    all_equity_curves = []
    all_returns = []
    all_trades = []
    episode_results = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=42 + ep)
        equity_curve = [100000.0]
        trades = 0
        prev_position = 0.0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            equity_curve.append(info.get('net_worth', equity_curve[-1]))

            # Count trades
            if abs(env.position - prev_position) > 0.1:
                trades += 1
            prev_position = env.position

        final_equity = equity_curve[-1]
        total_return = (final_equity - 100000) / 100000

        all_equity_curves.append(equity_curve)
        all_returns.append(total_return)
        all_trades.append(trades)

        episode_results.append({
            'episode': ep + 1,
            'final_equity': final_equity,
            'total_return': total_return,
            'trades': trades,
            'steps': len(equity_curve) - 1,
        })

        print(f"  Episode {ep+1:>2}: Return={total_return*100:>7.2f}%, "
              f"Equity=${final_equity:>12,.2f}, Trades={trades:>4}")

    # Calculate comprehensive metrics
    metrics = calculate_metrics(all_equity_curves, all_returns, all_trades)

    return metrics, episode_results


def calculate_metrics(equity_curves: List[List[float]],
                      returns: List[float],
                      trades: List[int]) -> Dict:
    """Calculate Sharpe, Win Rate, Profit Factor, Max DD, Total Return."""

    # Combine all equity for overall analysis
    combined_equity = np.concatenate([np.array(eq) for eq in equity_curves])

    # 1. Sharpe Ratio (annualized for 1-min data)
    equity_returns = np.diff(combined_equity) / combined_equity[:-1]
    equity_returns = equity_returns[~np.isnan(equity_returns) & ~np.isinf(equity_returns)]

    if len(equity_returns) > 0 and np.std(equity_returns) > 0:
        # Annualize: 525600 minutes per year
        sharpe = np.mean(equity_returns) / np.std(equity_returns) * np.sqrt(525600)
    else:
        sharpe = 0.0

    # 2. Win Rate (episodes with positive return)
    winning = sum(1 for r in returns if r > 0)
    win_rate = winning / len(returns) if returns else 0.0

    # 3. Profit Factor
    profits = [r for r in equity_returns if r > 0]
    losses = [abs(r) for r in equity_returns if r < 0]
    profit_factor = sum(profits) / sum(losses) if losses and sum(losses) > 0 else 1.0

    # 4. Max Drawdown
    peak = np.maximum.accumulate(combined_equity)
    drawdown = (peak - combined_equity) / peak
    max_dd = np.max(drawdown)

    # 5. Total Return (average across episodes)
    total_return = np.mean(returns)

    # Additional metrics
    avg_equity = np.mean([eq[-1] for eq in equity_curves])
    avg_trades = np.mean(trades)
    std_return = np.std(returns)

    return {
        'sharpe': float(sharpe),
        'win_rate': float(win_rate),
        'profit_factor': float(profit_factor),
        'max_dd': float(max_dd),
        'total_return': float(total_return),
        'avg_final_equity': float(avg_equity),
        'avg_trades': float(avg_trades),
        'std_return': float(std_return),
        'n_episodes': len(returns),
    }


def print_final_report(metrics: Dict, episode_results: List[Dict],
                       training_time: float, model_path: Path):
    """Print comprehensive final report."""
    print("\n" + "=" * 70)
    print("  V13 TRAINING COMPLETE - FINAL REPORT")
    print("=" * 70)

    print("\n  TRAINING SUMMARY")
    print("  " + "-" * 40)
    print(f"  Total Timesteps:     {TRAIN_TIMESTEPS:,}")
    print(f"  Training Time:       {training_time/60:.1f} minutes")
    print(f"  Model Saved:         {model_path.name}")

    print("\n  EVALUATION METRICS (10 Episodes)")
    print("  " + "-" * 40)
    print(f"  Sharpe Ratio:        {metrics['sharpe']:.2f}")
    print(f"  Win Rate:            {metrics['win_rate']:.1%}")
    print(f"  Profit Factor:       {metrics['profit_factor']:.2f}")
    print(f"  Max Drawdown:        {metrics['max_dd']:.2%}")
    print(f"  Total Return:        {metrics['total_return']:.2%}")
    print(f"  Avg Final Equity:    ${metrics['avg_final_equity']:,.2f}")
    print(f"  Avg Trades/Episode:  {metrics['avg_trades']:.0f}")
    print(f"  Return Std Dev:      {metrics['std_return']:.2%}")

    print("\n  EPISODE BREAKDOWN")
    print("  " + "-" * 40)
    for r in episode_results:
        print(f"  Ep {r['episode']:>2}: {r['total_return']*100:>7.2f}% | "
              f"${r['final_equity']:>12,.2f} | {r['trades']:>4} trades")

    print("\n" + "=" * 70)

    # Performance assessment
    print("\n  PERFORMANCE ASSESSMENT")
    print("  " + "-" * 40)

    if metrics['sharpe'] > 1.0:
        print("  [+] Sharpe Ratio > 1.0: Good risk-adjusted returns")
    elif metrics['sharpe'] > 0:
        print("  [~] Sharpe Ratio > 0: Positive but modest")
    else:
        print("  [-] Sharpe Ratio < 0: Needs improvement")

    if metrics['win_rate'] > 0.5:
        print(f"  [+] Win Rate {metrics['win_rate']:.0%}: Profitable majority")
    else:
        print(f"  [-] Win Rate {metrics['win_rate']:.0%}: Below 50%")

    if metrics['max_dd'] < 0.10:
        print(f"  [+] Max DD {metrics['max_dd']:.1%}: Controlled risk")
    elif metrics['max_dd'] < 0.20:
        print(f"  [~] Max DD {metrics['max_dd']:.1%}: Moderate risk")
    else:
        print(f"  [-] Max DD {metrics['max_dd']:.1%}: High risk")

    print("\n" + "=" * 70)


# ============================================================================
# Main Training Function
# ============================================================================

def train_v13_full():
    """Train V13 model with full real data."""

    print("\n" + "=" * 70)
    print("  V13 MULTI-ALPHA FULL TRAINING")
    print("  OpenClaw V13 Training Agent")
    print("=" * 70)
    print(f"\n  Configuration:")
    print(f"    Timesteps:      {TRAIN_TIMESTEPS:,}")
    print(f"    Train Split:    {TRAIN_SPLIT*100:.0f}%")
    print(f"    Eval Episodes:  {EVAL_EPISODES}")
    print(f"    Max Leverage:   {OPTIMAL_PARAMS['max_leverage']}")
    print(f"    Sequence Len:   {OPTIMAL_PARAMS['seq_len']}")
    print(f"    Learning Rate:  {PPO_PARAMS['learning_rate']}")
    print(f"    Batch Size:     {PPO_PARAMS['batch_size']}")

    # Load data
    train_df, eval_df = load_real_data()

    # Create environments
    print("\n[2/5] Creating V13 environments...")
    from backend.rl.env_v13 import AutoBTCTradingEnvV13

    train_env = AutoBTCTradingEnvV13(
        df=train_df,
        max_leverage=OPTIMAL_PARAMS['max_leverage'],
        seq_len=OPTIMAL_PARAMS['seq_len'],
        use_advanced_features=True,
    )
    train_env.min_hold_steps = OPTIMAL_PARAMS['min_hold_steps']
    train_env.trailing_stop_threshold = OPTIMAL_PARAMS['trailing_stop_threshold']

    eval_env = AutoBTCTradingEnvV13(
        df=eval_df,
        max_leverage=OPTIMAL_PARAMS['max_leverage'],
        seq_len=OPTIMAL_PARAMS['seq_len'],
        use_advanced_features=True,
    )
    eval_env.min_hold_steps = OPTIMAL_PARAMS['min_hold_steps']
    eval_env.trailing_stop_threshold = OPTIMAL_PARAMS['trailing_stop_threshold']

    print(f"  Observation space: {train_env.observation_space.shape}")
    print(f"  Signal dimensions: {train_env.n_signals}")

    # Wrap for stable-baselines3
    train_env = DummyVecEnv([lambda: train_env])

    # Create model
    print("\n[3/5] Creating PPO model...")
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=PPO_PARAMS['learning_rate'],
        n_steps=PPO_PARAMS['n_steps'],
        batch_size=PPO_PARAMS['batch_size'],
        gamma=PPO_PARAMS['gamma'],
        ent_coef=PPO_PARAMS['ent_coef'],
        verbose=PPO_PARAMS['verbose'],
        tensorboard_log=None,  # Disable tensorboard
    )

    print(f"  Policy: {type(model.policy).__name__}")

    # Train
    print("\n[4/5] Training for {TRAIN_TIMESTEPS:,} timesteps...")
    start_time = time.time()

    callback = TrainingProgressCallback(check_freq=5000)

    model.learn(
        total_timesteps=TRAIN_TIMESTEPS,
        callback=callback,
        progress_bar=False,
    )

    training_time = time.time() - start_time
    print(f"\n  Training completed in {training_time/60:.1f} minutes")

    # Save model with timestamp
    MODEL_DIR.mkdir(exist_ok=True, parents=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    model_path = MODEL_DIR / f"ppo_v13_mtf_full_{timestamp}.zip"
    model.save(str(model_path))
    print(f"  Model saved: {model_path}")

    # Also save as production
    production_path = MODEL_DIR / "ppo_v13_mtf_production.zip"
    model.save(str(production_path))
    print(f"  Production copy: {production_path}")

    # Evaluate
    metrics, episode_results = evaluate_model(model, eval_df, EVAL_EPISODES)

    # Print final report
    print_final_report(metrics, episode_results, training_time, model_path)

    return model, model_path, metrics


if __name__ == "__main__":
    try:
        model, path, metrics = train_v13_full()
        print(f"\nV13 Full Training Complete!")
        print(f"Model: {path}")
    except Exception as e:
        print(f"\nTraining failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
