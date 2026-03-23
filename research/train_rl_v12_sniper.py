import os
import sys
import json
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rl.env_v12 import AutoBTCTradingEnvV12
from research.temporal_extractor_v11 import MultiAxisAttentionExtractorV11

def make_env(df, rank, seed=0):
    def _init():
        env = AutoBTCTradingEnvV12(df, seq_len=30)
        env.reset(seed=seed + rank)
        return env
    return _init

def train_v12_sniper_production():
    data_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
    if not os.path.exists(data_path):
        print(f"❌ Error: Dataset not found at {data_path}")
        return

    print("🎯 Implementing V12-SNIPER: Optuna-Driven Trailing Stop Mastery...")
    df = pd.read_parquet(data_path)

    num_cpu = 8 
    env = SubprocVecEnv([make_env(df, i) for i in range(num_cpu)])
    env = VecMonitor(env, "d:/ydj/AutoBTCTrading/data/tensorboard/V12_Sniper")

    # Load Optuna best params
    params_path = "d:/ydj/AutoBTCTrading/data/v12_optuna_best_params.json"
    if os.path.exists(params_path):
        with open(params_path, "r") as f:
            best_params = json.load(f)
        print(f"✅ Loaded Optuna params: {best_params}")
    else:
        print("⚠️ Optuna params not found. Using V11-Aggressive fallbacks.")
        best_params = {
            "learning_rate": 5e-5,
            "ent_coef": 0.02,
            "gamma": 0.99,
            "batch_size": 256
        }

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

    checkpoint_dir = "d:/ydj/AutoBTCTrading/data/models/checkpoints/v12_sniper/"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Auto-Resume Logic
    latest_checkpoint = None
    files = [f for f in os.listdir(checkpoint_dir) if f.endswith(".zip")]
    if files:
        files.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoint_dir, x)))
        latest_checkpoint = os.path.join(checkpoint_dir, files[-1])
        print(f"🔄 Resuming from V12 checkpoint: {latest_checkpoint}")

    if latest_checkpoint:
        model = PPO.load(latest_checkpoint, env=env)
    else:
        model = PPO(
            "MlpPolicy",
            env,
            policy_kwargs=policy_kwargs,
            verbose=1,
            learning_rate=best_params.get("learning_rate"),
            n_steps=2048,
            batch_size=best_params.get("batch_size"),
            n_epochs=10,
            gamma=best_params.get("gamma"),
            ent_coef=best_params.get("ent_coef"),
            tensorboard_log="d:/ydj/AutoBTCTrading/data/tensorboard/"
        )

    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path=checkpoint_dir,
        name_prefix="ppo_v12_sniper"
    )

    print("🚀 Commencing V12-SNIPER Production Training (2M Timesteps)...")
    try:
        model.learn(
            total_timesteps=2000000,
            progress_bar=True,
            tb_log_name="PPO_V12_Sniper_Production",
            callback=checkpoint_callback
        )
        model.save("d:/ydj/AutoBTCTrading/data/models/ppo_v12_sniper_production")
        print("🏁 V12-SNIPER Evolution SUCCESSFUL.")
    except Exception as e:
        print(f"❌ V12 Training Failed: {e}")

if __name__ == "__main__":
    train_v12_sniper_production()
