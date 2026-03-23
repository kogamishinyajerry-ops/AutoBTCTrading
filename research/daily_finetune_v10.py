"""
MLOps: Daily Fine-tuning for V10 Transformer
Loads the current production champion and incrementally trains it on
the latest market data to keep its memory fresh (learning recent regimes).
"""
import os
import sys
import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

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

def daily_finetune():
    print("==================================================")
    print("🧠 MLOps Pipeline: Nightly V10 Fine-tuning")
    print("==================================================")
    
    champion_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v10_transformer_production.zip"
    challenger_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v10_transformer_challenger.zip"
    data_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
    
    if not os.path.exists(champion_path):
        print(f"❌ Error: Champion model not found at {champion_path}")
        return False
        
    print(f"⏳ Loading data lake from {data_path}...")
    df = pd.read_parquet(data_path)
    
    # --- REGIME DIVERSIFICATION (Prevent Catastrophic Forgetting) ---
    # We mix the last 30 days with 5 randomly sampled high-volatility 24h windows from history
    recent_window = 43200 # 30 days
    df_recent = df.iloc[-recent_window:]
    
    # Identify volatile regimes in the rest of history
    # Simple proxy: 24h rolling volatility of returns
    df_hist = df.iloc[:-recent_window].copy()
    if len(df_hist) > 10000:
        df_hist['ret'] = df_hist['close'].pct_change()
        df_hist['vol'] = df_hist['ret'].rolling(1440).std()
        # Get top 5% volatile timestamps
        threshold = df_hist['vol'].quantile(0.95)
        volatile_starts = df_hist[df_hist['vol'] > threshold].index.tolist()
        
        diverse_samples = []
        for _ in range(5):
            if not volatile_starts: break
            start_idx = np.random.choice(volatile_starts)
            # Take a 24h window (1440 mins)
            sample = df.iloc[max(0, start_idx-1440):start_idx]
            diverse_samples.append(sample)
        
        df_finetune = pd.concat([df_recent] + diverse_samples).reset_index(drop=True)
        print(f"🌈 Regime Diversification: Added {len(diverse_samples)} high-volatility historical anchors.")
    else:
        df_finetune = df_recent.copy()
        
    print(f"📊 Total training samples: {len(df_finetune):,} rows.")
    
    # 8-Core Parallelization
    num_cpu = 8
    print(f"🚀 Scaling out to {num_cpu} parallel environments (SubprocVecEnv)...")
    env = SubprocVecEnv([make_env(df_finetune, i) for i in range(num_cpu)])
    
    print("⏳ Loading Champion Model into memory...")
    # Load model and forcefully reduce the learning rate to prevent catastrophic forgetting
    custom_objects = {
        "learning_rate": 1e-5,
        "n_steps": 2048, # Larger batch for Transformer stability
    }
    model = PPO.load(champion_path, env=env, custom_objects=custom_objects)
    
    finetune_steps = 100000 # Increased from 20k to 100k for deeper regime adaptation
    
    print(f"🚀 Commencing Incremental Learning ({finetune_steps} steps) at LR=1e-5...")
    model.learn(
        total_timesteps=finetune_steps,
        progress_bar=True,
        tb_log_name="PPO_V10_Finetune_Optimized",
        reset_num_timesteps=False 
    )
    
    print(f"💾 Saving newly minted Challenger model to {challenger_path}...")
    model.save(challenger_path)
    print("✅ Optimized Nightly Fine-Tuning SUCCESSFUL. Ready for the Arena.")
    return True

if __name__ == "__main__":
    daily_finetune()
