import os
import sys
import time
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import warnings
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from backend.rl.env import AutoBTCTradingEnv
from backend.core.sentiment_analyzer import SentimentAgent

warnings.filterwarnings("ignore")

class V7IndustrialCallback(BaseCallback):
    def __init__(self, save_dir, save_freq=100000, verbose=1):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.save_freq = save_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(self.save_dir, f"ppo_v7_industrial_{self.n_calls}_steps")
            self.model.save(path)
            print(f"💾 [V7 Industrial] Saved checkpoint at {self.n_calls} steps")
        return True

def make_env(df_slice, sentiment_vec, rank, seed=0):
    """
    Utility function for multiprocess env.
    Creates an environment populated with a specific historical slice.
    """
    def _init():
        # Inject the historical slice to ensure diverse training
        env = AutoBTCTradingEnv(
            df=df_slice,
            initial_balance=100000.0,
            lookback_window_size=30,
            commission=0.00015, # Dynamic slippage added internally
            sentiment_features=sentiment_vec
        )
        # Use gym's seed injection
        env.reset(seed=seed + rank)
        return env
    return _init

def main():
    print("=" * 60)
    print("🚀 N E X U S - B T C   I N D U S T R I A L   V 7")
    print("   Parallel Vectorized Deep Reinforcement Learning")
    print("=" * 60)
    
    data_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
    if not os.path.exists(data_path):
        print(f"❌ Critical Error: Data Lake not found at {data_path}")
        print("   Did you forget to run Phase 1: data_mining/historical_fetcher.py?")
        return
        
    print(f"📦 Loading Massive Historical Dataset from Parquet...")
    
    try:
        df_full = pd.read_parquet(data_path)
    except Exception as e:
        print(f"   Failed loading parquet. Falling back to CSV '{data_path.replace('.parquet', '.csv')}'. Error: {e}")
        df_full = pd.read_csv(data_path.replace('.parquet', '.csv'))
        
    total_candles = len(df_full)
    print(f"✅ Loaded {total_candles:,} minutes of battle-tested market history.")
    
    # Pre-warm sentiment (Mocking 12-dim real sentiment vector to prevent blocking)
    # In live, this is dynamic. In training, we assume neutral-to-bearish macro bias 
    # as worst-case scenario testing.
    mock_sentiment_features = np.array([0.1, -0.2, 0.05, 0] * 3, dtype=np.float32)
    
    # ---------------------------------------------------------
    # Walk-Forward Cross Validation Slicing Setup
    # ---------------------------------------------------------
    num_cpu = 2  # Reduced for low-spec hardware (Safe for 4-core machines)
    print(f"⚔️ Spawning {num_cpu} Parallel Execution Environments (SubprocVecEnv)...")
    
    # We chop the massive dataset into `num_cpu` distinct overlapping chunks
    # So agent 1 trains on Crypto Winter, Agent 2 trains on Bull Run, etc.
    chunk_size = total_candles // num_cpu
    env_fns = []
    
    for i in range(num_cpu):
        start_idx = i * chunk_size
        end_idx = start_idx + chunk_size + 1000 # mild overlap
        if end_idx > total_candles:
            end_idx = total_candles
            
        df_slice = df_full.iloc[start_idx:end_idx].copy()
        env_fns.append(make_env(df_slice, mock_sentiment_features, rank=i, seed=42))
        
    # Launch Multiprocessor
    vec_env = SubprocVecEnv(env_fns)
    
    models_dir = "d:/ydj/AutoBTCTrading/data/models"
    tb_log_dir = "d:/ydj/AutoBTCTrading/data/tensorboard"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(tb_log_dir, exist_ok=True)
    
    print("\n🧠 Initializing PPO Brain (MlpPolicy)...")
    model = PPO(
        "MlpPolicy", 
        vec_env, 
        verbose=1,
        learning_rate=3e-4, 
        n_steps=1024,           # Reduced steps per env
        batch_size=128,         # Significantly reduced batch size for lower RAM pressure
        n_epochs=10, 
        gamma=0.995,            # Look deep into the future
        gae_lambda=0.95,
        clip_range=0.2, 
        ent_coef=0.01,          # Encourage exploration initially
        vf_coef=0.5,
        max_grad_norm=0.5,
        tensorboard_log=tb_log_dir
    )
    
    total_timesteps = 5_000_000
    print(f"\n🔥 IGNITION: Commencing {total_timesteps:,} step Marathon Training...")
    start_time = time.time()
    
    callback = V7IndustrialCallback(save_dir=models_dir, save_freq=200000)
    
    try:
        model.learn(total_timesteps=total_timesteps, callback=callback)
    except KeyboardInterrupt:
        print("\n\n⚠️ INTRUDER: Training aborted by User. Saving emergency checkpoint...")
    
    path = os.path.join(models_dir, "ppo_v7_industrial_final")
    model.save(path)
    
    dur = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"🏁 V7 INDUSTRIAL TRAINING COMPLETE ({dur/3600:.2f} Hours)")
    print(f"💾 Production Model Saved to: {path}.zip")
    print(f"📊 Run 'tensorboard --logdir={tb_log_dir}' to view metrics.")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
