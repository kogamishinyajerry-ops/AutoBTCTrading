"""
AutoBTCTrading V3 - PPO Training with L2 Microstructure Features
Trains a PPO agent on the enhanced observation space that includes
orderbook imbalance, spread, momentum, and VWAP deviation.
"""
import os, time, ccxt
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from backend.rl.env import AutoBTCTradingEnv
from backend.rl.data_fetcher import load_cached_data

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def main():
    print("===================================================================")
    print("  🧬 PPO V3: Microstructure-Aware Neural Training 🧬              ")
    print("===================================================================")
    
    # Try cached data first, fall back to live fetch
    print("⏳ [1/3] Loading market data...")
    df = load_cached_data()
    if df is None:
        print("  No cache found. Fetching live from Kraken...")
        exchange = ccxt.kraken()
        for attempt in range(5):
            try:
                klines = exchange.fetch_ohlcv('BTC/USDT', '1m', limit=720)
                df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                break
            except:
                time.sleep(2)
    
    if df is None or len(df) < 100:
        print("❌ Not enough data.")
        return
        
    print(f"✅ Loaded {len(df)} candles")
    
    print("🌍 [2/3] Building V3 Environment (OHLCV + Microstructure)...")
    n_envs = 4
    env = DummyVecEnv([lambda: AutoBTCTradingEnv(df) for _ in range(n_envs)])
    
    obs_dim = env.observation_space.shape[0]
    print(f"  Observation space: {obs_dim} dimensions")
    
    tb_path = "d:/ydj/AutoBTCTrading/data/tensorboard/"
    models_dir = "d:/ydj/AutoBTCTrading/data/models/"
    ensure_dir(tb_path)
    ensure_dir(models_dir)
    
    print("🧠 [3/3] Training PPO V3 (100K steps)...")
    model = PPO(
        "MlpPolicy", env, verbose=1,
        learning_rate=3e-4, n_steps=2048, batch_size=256,
        n_epochs=10, gamma=0.995, gae_lambda=0.95,
        clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
        max_grad_norm=0.5, tensorboard_log=tb_path
    )
    
    start = time.time()
    model.learn(total_timesteps=100000)
    duration = time.time() - start
    
    save_path = os.path.join(models_dir, "ppo_btc_v3")
    model.save(save_path)
    
    print("===================================================================")
    print(f"✅ V3 TRAINING COMPLETE ({duration:.1f}s)")
    print(f"💾 Model saved: {save_path}.zip")
    print("===================================================================")
    
    # Quick evaluation
    print("\n🧪 Quick Validation...")
    eval_env = AutoBTCTradingEnv(df)
    obs, _ = eval_env.reset()
    eval_env.current_step = eval_env.lookback_window_size
    obs = eval_env._next_observation()
    
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated
    
    roi = (eval_env.net_worth - 100000) / 100000 * 100
    print(f"💸 V3 Final Capital: ${eval_env.net_worth:,.2f} | ROI: {roi:+.2f}%")

if __name__ == '__main__':
    main()
