"""
AutoBTCTrading V2 - Scaled PPO Training Pipeline
Trains a PPO agent on extended historical data with advanced reward shaping.
Supports TensorBoard monitoring and periodic checkpoint saves.
"""
import os
import time
import ccxt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from backend.rl.env import AutoBTCTradingEnv

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

class PerformanceCallback(BaseCallback):
    """Custom callback that logs training performance at each rollout."""
    def __init__(self, save_dir, save_freq=10000, verbose=0):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.save_freq = save_freq
        self.best_mean_reward = -np.inf
        
    def _on_step(self):
        if self.n_calls % self.save_freq == 0:
            save_path = os.path.join(self.save_dir, f"ppo_btc_checkpoint_{self.n_calls}")
            self.model.save(save_path)
            print(f"💾 [Checkpoint] Saved model at step {self.n_calls} -> {save_path}.zip")
        return True

def fetch_extended_history():
    """Fetch as much data as possible from Kraken via multiple paginated calls."""
    exchange = ccxt.kraken()
    
    all_klines = []
    # Kraken supports up to 720 candles per request
    # We'll make multiple requests backwards in time to accumulate data
    since = None
    
    for i in range(5):  # 5 batches x 720 = 3600 candles (~60 hours)
        try:
            params = {}
            if since is not None:
                # Go back 720 minutes from the earliest point we have
                params['since'] = since
                
            klines = exchange.fetch_ohlcv('BTC/USDT', '1m', limit=720, params=params)
            
            if not klines:
                break
                
            all_klines = klines + all_klines  # Prepend older data
            
            # Set `since` to 720 minutes before the earliest candle we just got
            earliest_ts = klines[0][0]
            since = earliest_ts - (720 * 60 * 1000)
            
            print(f"  📦 Batch {i+1}: grabbed {len(klines)} candles (total: {len(all_klines)})")
            time.sleep(1)  # Rate limit respect
            
        except Exception as e:
            print(f"  ⚠️ Batch {i+1} failed: {e}")
            time.sleep(2)
            
    return all_klines

def main():
    print("===================================================================")
    print("  🧬 AutoBTCTrading V2: SCALED Deep RL Training (100K Steps) 🧬  ")
    print("===================================================================")
    
    print("⏳ [1/4] Assembling extended market history from Kraken...")
    klines = fetch_extended_history()
    
    if len(klines) < 100:
        print("❌ Not enough data collected. Aborting.")
        return
        
    df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    # Remove duplicates by timestamp
    df = df.drop_duplicates(subset='timestamp').sort_values('timestamp').reset_index(drop=True)
    print(f"✅ Total unique candles: {len(df)} ({len(df)/60:.1f} hours of market data)")
    
    print("🌍 [2/4] Building Vectorized Training Environments...")
    
    # Create multiple parallel environments for faster training
    def make_env():
        def _init():
            return AutoBTCTradingEnv(df, initial_balance=100000.0, lookback_window_size=30)
        return _init
    
    n_envs = 4  # 4 parallel workers
    env = DummyVecEnv([make_env() for _ in range(n_envs)])
    
    tensorboard_path = "d:/ydj/AutoBTCTrading/data/tensorboard/"
    models_dir = "d:/ydj/AutoBTCTrading/data/models/"
    ensure_dir(tensorboard_path)
    ensure_dir(models_dir)
    
    print("🧠 [3/4] Instantiating PPO V2 with tuned hyperparameters...")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,           # Rollout buffer (longer trajectories for more context)
        batch_size=256,         # Larger batch for stable gradient estimates
        n_epochs=10,            # PPO clipping epochs
        gamma=0.995,            # Long-horizon discounting (financial = patient)
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,         # Encourage exploration (critical in early training)
        vf_coef=0.5,
        max_grad_norm=0.5,
        tensorboard_log=tensorboard_path
    )
    
    callback = PerformanceCallback(save_dir=models_dir, save_freq=25000)
    
    print("⚡ [4/4] Engaging 100,000-step Neural Evolution Tournament...")
    print(f"   Data: {len(df)} candles | Envs: {n_envs} parallel | Batch: 256")
    print("   This will take a few minutes. Tensorboard logs -> data/tensorboard/")
    print("-------------------------------------------------------------------")
    
    start_time = time.time()
    
    try:
        model.learn(total_timesteps=100000, callback=callback)
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user. Saving current state...")
        
    duration = time.time() - start_time
    
    final_path = os.path.join(models_dir, "ppo_btc_v2")
    model.save(final_path)
    
    print("===================================================================")
    print(f"✅ SCALED TRAINING COMPLETE")
    print(f"   Duration: {duration:.1f}s ({duration/60:.1f} min)")
    print(f"   Final model saved to: {final_path}.zip")
    print(f"   TensorBoard logs at: {tensorboard_path}")
    print(f"   Run `tensorboard --logdir {tensorboard_path}` to visualize")
    print("===================================================================")

if __name__ == '__main__':
    main()
