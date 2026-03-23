"""
V13 Model Training Script
========================

Train a new PPO model using the V13 Multi-Alpha environment with:
- Multi-timeframe trend alignment
- Order flow features
- Advanced volatility regime detection
- VWAP deviation signals

Based on Round 1 optimal parameters.
"""

import sys
import os
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv

# ============================================================================
# Configuration
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "historical"
MODEL_DIR = PROJECT_ROOT / "data" / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Round 1 optimal parameters
OPTIMAL_PARAMS = {
    'max_leverage': 7.0,
    'seq_len': 30,
    'min_hold_steps': 4,
    'trailing_stop_threshold': 0.015,
}

# PPO hyperparameters (from Optuna search)
PPO_PARAMS = {
    'learning_rate': 3e-4,
    'n_steps': 2048,
    'batch_size': 64,
    'gamma': 0.99,
    'ent_coef': 0.01,
    'verbose': 1,
}

TRAIN_TIMESTEPS = 50000  # Quick training for validation
EVAL_FREQ = 10000
EVAL_EPISODES = 5
MIN_DATA_ROWS = 2000  # Minimum rows needed for training


# ============================================================================
# Data Loading
# ============================================================================

def load_data():
    """Load historical data, generate synthetic if insufficient."""
    files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.parquet')])

    if files:
        dfs = []
        for f in files:
            df = pd.read_parquet(DATA_DIR / f)
            dfs.append(df)
        data = pd.concat(dfs, ignore_index=True)
    else:
        data = pd.DataFrame()

    if len(data) > 0 and 'timestamp' in data.columns:
        data['timestamp'] = pd.to_datetime(data['timestamp'], unit='ms', errors='coerce')
        data = data.dropna(subset=['timestamp'])
        data = data[data['volume'] > 0].reset_index(drop=True)

    # Check if we have enough data
    if len(data) < MIN_DATA_ROWS:
        print(f"  Insufficient data ({len(data)} rows). Generating synthetic data...")
        data = generate_synthetic_data(MIN_DATA_ROWS * 2)
        print(f"  Generated {len(data)} synthetic bars")

    # Split: 70% train, 30% eval
    split_idx = int(len(data) * 0.7)
    train_df = data.iloc[:split_idx].reset_index(drop=True)
    eval_df = data.iloc[split_idx:].reset_index(drop=True)

    return train_df, eval_df


def generate_synthetic_data(n_rows: int) -> pd.DataFrame:
    """Generate realistic synthetic BTC price data for training."""
    np.random.seed(42)

    # Generate timestamps
    timestamps = pd.date_range("2026-01-01", periods=n_rows, freq="1min")

    # Generate price series with realistic characteristics
    # Start price around $85,000
    returns = np.random.normal(0.00001, 0.0015, n_rows)

    # Add some volatility clustering
    for i in range(1, len(returns)):
        if abs(returns[i-1]) > 0.002:
            returns[i] *= 1.5  # Increase volatility after large moves

    # Add trend components
    trend = np.sin(np.linspace(0, 10, n_rows)) * 0.0001
    returns += trend

    # Generate OHLCV
    prices = 85000 * np.exp(np.cumsum(returns))

    # Add realistic OHLC relationships
    high_spread = np.abs(np.random.normal(0.0003, 0.0002, n_rows))
    low_spread = np.abs(np.random.normal(0.0003, 0.0002, n_rows))

    df = pd.DataFrame({
        'timestamp': timestamps,
        'open': prices * (1 + np.random.normal(0, 0.0001, n_rows)),
        'high': prices * (1 + high_spread),
        'low': prices * (1 - low_spread),
        'close': prices,
        'volume': np.random.lognormal(5, 1, n_rows),
    })

    # Ensure high >= max(open, close) and low <= min(open, close)
    df['high'] = df[['high', 'open', 'close']].max(axis=1)
    df['low'] = df[['low', 'open', 'close']].min(axis=1)

    return df


# ============================================================================
# Training Callback
# ============================================================================

class TrainingProgressCallback(BaseCallback):
    """Callback for logging training progress."""

    def __init__(self, check_freq=1000, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.best_reward = float('-inf')
        self.episode_rewards = []

    def _on_step(self):
        # Get info from environment
        infos = self.locals.get('infos', [])
        for info in infos:
            if 'episode' in info:
                self.episode_rewards.append(info['episode']['r'])

        if self.n_calls % self.check_freq == 0:
            if self.episode_rewards:
                mean_reward = np.mean(self.episode_rewards[-100:]) if len(self.episode_rewards) >= 100 else np.mean(self.episode_rewards)
                print(f"  Step {self.n_calls:,} | Mean Reward (last 100): {mean_reward:.2f}")

        return True


# ============================================================================
# Main Training Function
# ============================================================================

def train_v13():
    """Train V13 model."""
    print("=" * 70)
    print("  V13 MULTI-ALPHA MODEL TRAINING")
    print("=" * 70)
    print(f"  Timesteps: {TRAIN_TIMESTEPS:,}")
    print(f"  Eval Freq: {EVAL_FREQ:,}")
    print(f"  Advanced Features: Multi-TF, Order Flow, Volatility, VWAP")
    print("=" * 70)

    # Load data
    print("\n[1/4] Loading data...")
    train_df, eval_df = load_data()
    print(f"  Train: {len(train_df)} bars")
    print(f"  Eval:  {len(eval_df)} bars")

    # Create environments
    print("\n[2/4] Creating environments...")
    from backend.rl.env_v13 import AutoBTCTradingEnvV13

    train_env = AutoBTCTradingEnvV13(
        df=train_df,
        max_leverage=OPTIMAL_PARAMS['max_leverage'],
        seq_len=OPTIMAL_PARAMS['seq_len'],
        use_advanced_features=True,
    )
    train_env.min_hold_steps = OPTIMAL_PARAMS['min_hold_steps']

    eval_env = AutoBTCTradingEnvV13(
        df=eval_df,
        max_leverage=OPTIMAL_PARAMS['max_leverage'],
        seq_len=OPTIMAL_PARAMS['seq_len'],
        use_advanced_features=True,
    )
    eval_env.min_hold_steps = OPTIMAL_PARAMS['min_hold_steps']

    # Wrap in DummyVecEnv for stable-baselines3
    train_env = DummyVecEnv([lambda: train_env])

    print(f"  Observation space: {eval_env.observation_space.shape}")
    print(f"  Signal dimensions: {eval_env.n_signals}")

    # Create model
    print("\n[3/4] Creating PPO model...")
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=PPO_PARAMS['learning_rate'],
        n_steps=PPO_PARAMS['n_steps'],
        batch_size=PPO_PARAMS['batch_size'],
        gamma=PPO_PARAMS['gamma'],
        ent_coef=PPO_PARAMS['ent_coef'],
        verbose=PPO_PARAMS['verbose'],
        tensorboard_log=str(LOGS_DIR / "v13_tensorboard"),
    )

    print(f"  Policy network: {model.policy}")

    # Train
    print("\n[4/4] Training...")
    start_time = time.time()

    callback = TrainingProgressCallback(check_freq=5000)

    model.learn(
        total_timesteps=TRAIN_TIMESTEPS,
        callback=callback,
        progress_bar=True,
    )

    elapsed = time.time() - start_time
    print(f"\n  Training completed in {elapsed/60:.1f} minutes")

    # Save model
    MODEL_DIR.mkdir(exist_ok=True, parents=True)
    model_path = MODEL_DIR / f"ppo_v13_mtf_{datetime.now().strftime('%Y%m%d_%H%M')}.zip"
    model.save(str(model_path))
    print(f"  Model saved to: {model_path}")

    # Evaluate
    print("\n[5/5] Evaluating...")
    eval_env_local = AutoBTCTradingEnvV13(
        df=eval_df,
        max_leverage=OPTIMAL_PARAMS['max_leverage'],
        seq_len=OPTIMAL_PARAMS['seq_len'],
        use_advanced_features=True,
    )

    total_equity = []
    for ep in range(EVAL_EPISODES):
        obs, _ = eval_env_local.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env_local.step(action)
            done = terminated or truncated
        total_equity.append(eval_env_local.net_worth)

    avg_equity = np.mean(total_equity)
    total_return = (avg_equity - 100000) / 100000

    print(f"  Avg Final Equity: ${avg_equity:,.2f}")
    print(f"  Avg Return: {total_return*100:.2f}%")

    # Also save as production
    production_path = MODEL_DIR / "ppo_v13_mtf_production.zip"
    model.save(str(production_path))
    print(f"  Production model saved to: {production_path}")

    return model, model_path


if __name__ == "__main__":
    model, path = train_v13()
    print(f"\n✅ V13 Training complete: {path}")
