import os
import time
import ccxt
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from backend.rl.env import AutoBTCTradingEnv

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

def main():
    print("===================================================================")
    print("       🧬 AutoBTCTrading V2: Deep RL Training Genesis 🧬        ")
    print("===================================================================")
    
    print("⏳ [1/4] Fetching raw market data for training environment...")
    exchange = ccxt.kraken()
    
    # Kraken max limit is usually 720 without pagination. For a quick proof-of-concept epoch:
    try:
        klines = exchange.fetch_ohlcv('BTC/USDT', '1m', limit=720)
    except Exception as e:
        print(f"Failed to fetch: {e}")
        return
        
    df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    print(f"✅ Downloaded {len(df)} candles as initial environment states.")
    
    print("🌍 [2/4] Constructing Gym Environment (AutoBTCTradingEnv)...")
    env = DummyVecEnv([lambda: AutoBTCTradingEnv(df)])
    
    tensorboard_path = "d:/ydj/AutoBTCTrading/data/tensorboard/"
    ensure_dir(tensorboard_path)
    
    print("🧠 [3/4] Initializing PPO (Proximal Policy Optimization) Neural Network...")
    # Standard MLP policy taking 1d arrays, standard learning rate for financial data
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003, tensorboard_log=tensorboard_path)
    
    print("⚡ [4/4] Activating Neural Training (Self-Play / Exploration)...")
    start_time = time.time()
    
    try:
        # 10,000 steps might run multiple epochs over the 720 dataset
        model.learn(total_timesteps=10000)
    except KeyboardInterrupt:
        print("Training interrupted manually.")
        
    duration = time.time() - start_time
    print("===================================================================")
    print(f"✅ Epoch Zero completed in {duration:.2f} seconds.")
    
    models_dir = "d:/ydj/AutoBTCTrading/data/models/"
    ensure_dir(models_dir)
    save_path = os.path.join(models_dir, "ppo_btc_v1")
    model.save(save_path)
    print(f"💾 PPO Brain snapshot dumped to: {save_path}.zip")
    print("===================================================================")

if __name__ == '__main__':
    main()
