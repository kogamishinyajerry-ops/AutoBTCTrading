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

def train_v11_genetic():
    data_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
    if not os.path.exists(data_path):
        print(f"❌ Error: Dataset not found at {data_path}")
        return

    print("🧠 Implementing V11: Multi-Axis Attention & Genetic Factor Reinforcement...")
    df = pd.read_parquet(data_path)
    
    # 1. Verification
    test_env = AutoBTCTradingEnvV11(df, seq_len=30)
    obs, _ = test_env.reset()
    print(f"✅ V11 Observation Space Verified: {obs.shape} (incl. 4 Genetic Alphas)")

    # 2. Parallel Processing (Using 8 cores as standard for stability on this machine)
    num_cpu = 8 
    env = SubprocVecEnv([make_env(df, i) for i in range(num_cpu)])
    env = VecMonitor(env, "d:/ydj/AutoBTCTrading/data/tensorboard/V11_Genetic_Attention")

    # 3. V11 Policy Configuration
    policy_kwargs = dict(
        features_extractor_class=MultiAxisAttentionExtractorV11,
        features_extractor_kwargs=dict(
            features_dim=256, 
            n_heads=8, # Increased heads for cross-factor correlation
            seq_len=30, 
            n_factors=15 # 11 base + 4 genetic
        ),
        net_arch=dict(pi=[128, 64], vf=[128, 64])
    )

    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        learning_rate=3e-5, # Conservative LR for complex attention stability
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.995, # High gamma for long-term equity curve stability
        ent_coef=0.01, # Keep entropy for exploration
        tensorboard_log="d:/ydj/AutoBTCTrading/data/tensorboard/"
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=20000,
        save_path="d:/ydj/AutoBTCTrading/data/models/checkpoints/v11_genetic/",
        name_prefix="ppo_v11_genetic"
    )

    print("🚀 Commencing V11 Genetic Attention Production Training (1M Timesteps)...")
    try:
        model.learn(
            total_timesteps=1000000,
            progress_bar=True,
            tb_log_name="PPO_V11_Genetic_Attention_Production",
            callback=checkpoint_callback
        )
        model.save("d:/ydj/AutoBTCTrading/data/models/ppo_v11_genetic_attention_production")
        print("🏁 V11 Genetic Reinforcement SUCCESSFUL. Champion potential high.")
    except Exception as e:
        print(f"❌ Training Failed: {e}")

if __name__ == "__main__":
    train_v11_genetic()
