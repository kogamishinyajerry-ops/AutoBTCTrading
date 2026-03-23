"""
AutoBTCTrading V6 - PPO Training with Full Macro Awareness
284-dim observation space:
  - 270 dims: 30-step lookback * (5 OHLCV + 4 microstructure)
  - 12 dims: Sentiment V2 (Fear&Greed, News NLP, Reddit, Cross-Asset ETH/SOL)
  - 2 dims: Account state (position, ROI)
"""
import os, time, ccxt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from backend.rl.env import AutoBTCTradingEnv
from backend.rl.data_fetcher import load_cached_data
from backend.rl.sentiment import SentimentFetcher

class V6Callback(BaseCallback):
    def __init__(self, save_dir, save_freq=50000, verbose=1):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.save_freq = save_freq
    def _on_step(self):
        if self.n_calls % self.save_freq == 0:
            self.model.save(os.path.join(self.save_dir, f"ppo_btc_v6_ckpt_{self.n_calls}"))
            print(f"  [V6 Checkpoint] step {self.n_calls}")
        return True

def main():
    print("=" * 60)
    print("  PPO V6: Full-Spectrum Training")
    print("  Obs: 284 dims (272 micro + 12 sentiment)")
    print("  Sources: F&G + News NLP + Reddit + ETH/SOL cross-asset")
    print("=" * 60)
    
    df = load_cached_data()
    if df is None:
        print("Fetching fresh data...")
        exchange = ccxt.kraken()
        for _ in range(5):
            try:
                klines = exchange.fetch_ohlcv('BTC/USDT', '1m', limit=720)
                df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                break
            except:
                time.sleep(2)
    
    print(f"Market data: {len(df)} candles")
    
    # Fetch live 12-dim sentiment snapshot
    print("Fetching 12-dim sentiment...")
    fetcher = SentimentFetcher()
    sentiment_vec, report = fetcher.fetch_all_with_report()
    print(f"  {report['fear_greed']}")
    print(f"  News: {report['news']}")
    print(f"  Reddit: {report['reddit']}")
    print(f"  Cross: {report['cross_asset']}")
    
    n_envs = 4
    env = DummyVecEnv([
        lambda s=sentiment_vec: AutoBTCTradingEnv(df, sentiment_features=s)
        for _ in range(n_envs)
    ])
    print(f"Obs space: {env.observation_space.shape[0]} dims")
    
    models_dir = "d:/ydj/AutoBTCTrading/data/models"
    os.makedirs(models_dir, exist_ok=True)
    
    model = PPO("MlpPolicy", env, verbose=1,
                learning_rate=3e-4, n_steps=2048, batch_size=256,
                n_epochs=10, gamma=0.995, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
                max_grad_norm=0.5,
                tensorboard_log="d:/ydj/AutoBTCTrading/data/tensorboard/")
    
    print("\nTraining 200K steps...")
    start = time.time()
    model.learn(total_timesteps=200000, callback=V6Callback(models_dir))
    duration = time.time() - start
    
    save_path = os.path.join(models_dir, "ppo_btc_v6")
    model.save(save_path)
    
    print(f"\n{'='*60}")
    print(f"V6 TRAINING COMPLETE ({duration:.1f}s)")
    print(f"Model: {save_path}.zip")
    print(f"{'='*60}")
    
    # Validation
    print("\nValidation...")
    eval_env = AutoBTCTradingEnv(df, sentiment_features=sentiment_vec)
    obs, _ = eval_env.reset()
    eval_env.current_step = eval_env.lookback_window_size
    obs = eval_env._next_observation()
    
    done, trade_count, prev_pos = False, 0, 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated
        if abs(info['position'] - prev_pos) > 0.05:
            trade_count += 1
        prev_pos = info['position']
    
    roi = (eval_env.net_worth - 100000) / 100000 * 100
    steps = eval_env.current_step - eval_env.lookback_window_size
    rate = trade_count / max(steps, 1) * 100
    print(f"ROI: {roi:+.2f}% | Trades: {trade_count}/{steps} ({rate:.1f}%)")
    print(f"Compare V5: +6.34% ROI, 22.3% trade rate")

if __name__ == '__main__':
    main()
