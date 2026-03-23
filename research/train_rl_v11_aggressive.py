import os
import sys
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rl.env_v11 import AutoBTCTradingEnvV11
from research.temporal_extractor_v11 import MultiAxisAttentionExtractorV11

def make_env(df, rank, seed=0):
    def _init():
        env = AutoBTCTradingEnvV11(df, seq_len=30)
        env.reset(seed=seed + rank)
        return env
    return _init

def train_v11_aggressive():
    data_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
    checkpoint_dir = "d:/ydj/AutoBTCTrading/data/models/checkpoints/v11_aggressive/"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    if not os.path.exists(data_path):
        print(f"❌ Error: Dataset not found at {data_path}")
        return

    print("🔥 Implementing V11-AGGRESSIVE: High-Octane PnL & Loosened Risk Constraints...")
    df = pd.read_parquet(data_path)
    
    # Verification
    test_env = AutoBTCTradingEnvV11(df, seq_len=30)
    obs, _ = test_env.reset()
    print(f"✅ V11-Aggressive Observation Verified: {obs.shape}")

    num_cpu = 8 
    env = SubprocVecEnv([make_env(df, i) for i in range(num_cpu)])
    env = VecMonitor(env, "d:/ydj/AutoBTCTrading/data/tensorboard/V11_Aggressive")

    policy_kwargs = dict(
        features_extractor_class=MultiAxisAttentionExtractorV11,
        features_extractor_kwargs=dict(
            features_dim=256, 
            n_heads=8,
            seq_len=30, 
            n_factors=15
        ),
        net_arch=dict(pi=[128, 64], vf=[128, 64])
    )

    # Resume Logic
    latest_checkpoint = None
    if os.path.exists(checkpoint_dir):
        files = [f for f in os.listdir(checkpoint_dir) if f.endswith(".zip")]
        if files:
            # Sort by modification time to get the latest
            files.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoint_dir, x)))
            latest_checkpoint = os.path.join(checkpoint_dir, files[-1])
            print(f"🔄 Resuming from checkpoint: {latest_checkpoint}")

    if latest_checkpoint:
        model = PPO.load(latest_checkpoint, env=env)
    else:
        model = PPO(
            "MlpPolicy",
            env,
            policy_kwargs=policy_kwargs,
            verbose=1,
            learning_rate=5e-5,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            ent_coef=0.02,
            tensorboard_log="d:/ydj/AutoBTCTrading/data/tensorboard/"
        )

    checkpoint_callback = CheckpointCallback(
        save_freq=20000,
        save_path=checkpoint_dir,
        name_prefix="ppo_v11_aggressive"
    )

    print("🚀 Commencing V11-AGGRESSIVE Production Training (1M Timesteps)...")
    try:
        model.learn(
            total_timesteps=1000000,
            progress_bar=True,
            tb_log_name="PPO_V11_Aggressive_Production",
            callback=checkpoint_callback
        )
        model.save("d:/ydj/AutoBTCTrading/data/models/ppo_v11_aggressive_production")
        print("🏁 V11-AGGRESSIVE Evolution SUCCESSFUL.")
    except Exception as e:
        print(f"❌ Training Failed: {e}")

if __name__ == "__main__":
    train_v11_aggressive()
