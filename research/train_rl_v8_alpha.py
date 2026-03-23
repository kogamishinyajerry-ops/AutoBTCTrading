import os
import sys
import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rl.env_v8 import AutoBTCTradingEnvV8

def make_env(df, rank, seed=0):
    def _init():
        env = AutoBTCTradingEnvV8(df)
        env.reset(seed=seed + rank)
        return env
    return _init

def train_v8():
    data_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
    if not os.path.exists(data_path):
        print(f"❌ Error: Dataset not found at {data_path}")
        return

    print("📖 Loading 180-day V8 Training Dataset...")
    df = pd.read_parquet(data_path)
    
    # Smoke test: Initialize one env to check observation space
    test_env = AutoBTCTradingEnvV8(df)
    obs, _ = test_env.reset()
    print(f"✅ Observation Space Verified: {obs.shape}")
    print(f"📡 Alpha Signal Check (First Slice): {obs[150:161]}")

    num_cpu = 4  # Adjust based on system (V8 is more CPU-intensive due to AnalysisBrain)
    env = SubprocVecEnv([make_env(df, i) for i in range(num_cpu)])
    env = VecMonitor(env, "d:/ydj/AutoBTCTrading/data/tensorboard/V8_Alpha_Trial")

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=0.0003,
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        tensorboard_log="d:/ydj/AutoBTCTrading/data/tensorboard/"
    )

    print("🚀 Initiating V8 High-Dimensional Alpha Training...")
    checkpoint_callback = CheckpointCallback(
        save_freq=50000, 
        save_path="d:/ydj/AutoBTCTrading/data/models/",
        name_prefix="ppo_v8_alpha"
    )

    try:
        model.learn(
            total_timesteps=5000000, # V8 Marathon Scale
            callback=checkpoint_callback,
            progress_bar=True,
            tb_log_name="PPO_V8_Training"
        )
        model.save("d:/ydj/AutoBTCTrading/data/models/ppo_v8_alpha_final")
        print("🏁 V8 Training Session Complete.")
    except KeyboardInterrupt:
        print("⚠️ Training Interrupted. Saving current weights...")
        model.save("d:/ydj/AutoBTCTrading/data/models/ppo_v8_alpha_interrupted")

if __name__ == "__main__":
    train_v8()
