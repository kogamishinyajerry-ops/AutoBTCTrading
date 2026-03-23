import os
import sys
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rl.env_v10 import AutoBTCTradingEnvV10
from research.temporal_extractor_v9 import AttentionFeatureExtractorV9

def make_env(df, rank, seed=0):
    def _init():
        env = AutoBTCTradingEnvV10(df, seq_len=30)
        env.reset(seed=seed + rank)
        return env
    return _init

def train_v10_transformer():
    data_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
    if not os.path.exists(data_path):
        print(f"❌ Error: Dataset not found at {data_path}")
        return

    print("🧠 Initiating V10 Transformer-RL (Attention) Pipeline...")
    df = pd.read_parquet(data_path)
    
    # 1. Environment Verification
    test_env = AutoBTCTradingEnvV10(df, seq_len=30)
    obs, _ = test_env.reset()
    print(f"✅ V10 Temporal Observation Space: {obs.shape}")

    # 2. Parallel Processing
    num_cpu = 16  # Scaled up for production training
    env = SubprocVecEnv([make_env(df, i) for i in range(num_cpu)])
    env = VecMonitor(env, "d:/ydj/AutoBTCTrading/data/tensorboard/V10_Transformer_Trial")

    # 3. Inject Custom Transformer Extractor into PPO Policy
    policy_kwargs = dict(
        features_extractor_class=AttentionFeatureExtractorV9,
        features_extractor_kwargs=dict(
            features_dim=256, 
            n_heads=4, 
            seq_len=30, 
            n_factors=11
        ),
        # Define smaller MLP extractor afterwards so we don't overfit
        net_arch=[dict(pi=[128, 64], vf=[128, 64])]
    )

    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        learning_rate=0.0001,  # Lower LR for Transformer stability
        n_steps=1024,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        tensorboard_log="d:/ydj/AutoBTCTrading/data/tensorboard/"
    )

    print("🚀 Commencing V10 Multi-Head Attention Production Training (1M Timesteps)...")
    try:
        model.learn(
            total_timesteps=1000000,
            progress_bar=True,
            tb_log_name="PPO_V10_Transformer_Production"
        )
        model.save("d:/ydj/AutoBTCTrading/data/models/ppo_v10_transformer_production")
        print("🏁 V10 Transformer Production Compilation Success.")
    except KeyboardInterrupt:
        print("⚠️ Interrupted.")

if __name__ == "__main__":
    train_v10_transformer()
