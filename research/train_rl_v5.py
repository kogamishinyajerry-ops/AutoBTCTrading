"""
AutoBTCTrading V5 - PPO Training with Sentiment-Enriched Observation
Builds on V4's anti-overtrading foundation, adding:
  - 6-dim macro sentiment features (Fear & Greed, News NLP, BTC Dominance)
  - Observation space: 278 dimensions (272 micro + 6 sentiment)
  - 200K steps from scratch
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

class V5Callback(BaseCallback):
    def __init__(self, save_dir, save_freq=50000, verbose=1):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.save_freq = save_freq
        
    def _on_step(self):
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(self.save_dir, f"ppo_btc_v5_ckpt_{self.n_calls}")
            self.model.save(path)
            print(f"  [Checkpoint] Saved at step {self.n_calls}")
        return True

def main():
    print("=" * 60)
    print("  PPO V5: Sentiment-Enriched Training")
    print("  Observation: 278 dims (272 micro + 6 sentiment)")
    print("  Anti-overtrading: V4 reward (preserved)")
    print("=" * 60)
    
    # 1. Load market data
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
    
    if df is None or len(df) < 100:
        print("No data!")
        return
    
    print(f"Market data: {len(df)} candles")
    
    # 2. Fetch live sentiment snapshot for training context
    print("Fetching market sentiment...")
    fetcher = SentimentFetcher()
    sentiment_vec, report = fetcher.fetch_all_with_report()
    
    print(f"  Fear & Greed: {report['fear_greed']}")
    print(f"  News Score:   {report['news_sentiment']}")
    print(f"  BTC Dominance:{report['btc_dominance']}")
    
    # 3. Create env with sentiment
    n_envs = 4
    env = DummyVecEnv([
        lambda s=sentiment_vec: AutoBTCTradingEnv(df, sentiment_features=s)
        for _ in range(n_envs)
    ])
    print(f"Obs space: {env.observation_space.shape[0]} dims")
    
    models_dir = "d:/ydj/AutoBTCTrading/data/models"
    tb_dir = "d:/ydj/AutoBTCTrading/data/tensorboard/"
    os.makedirs(models_dir, exist_ok=True)
    
    model = PPO(
        "MlpPolicy", env, verbose=1,
        learning_rate=3e-4, n_steps=2048, batch_size=256,
        n_epochs=10, gamma=0.995, gae_lambda=0.95,
        clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
        max_grad_norm=0.5, tensorboard_log=tb_dir
    )
    
    callback = V5Callback(models_dir, save_freq=50000)
    
    print("\nTraining 200K steps with sentiment...")
    start = time.time()
    model.learn(total_timesteps=200000, callback=callback)
    duration = time.time() - start
    
    save_path = os.path.join(models_dir, "ppo_btc_v5")
    model.save(save_path)
    
    print(f"\n{'=' * 60}")
    print(f"V5 TRAINING COMPLETE ({duration:.1f}s)")
    print(f"Model saved: {save_path}.zip")
    print(f"{'=' * 60}")
    
    # Quick validation
    print("\nQuick validation...")
    eval_env = AutoBTCTradingEnv(df, sentiment_features=sentiment_vec)
    obs, _ = eval_env.reset()
    eval_env.current_step = eval_env.lookback_window_size
    obs = eval_env._next_observation()
    
    done = False
    trade_count = 0
    prev_pos = 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated
        if abs(info['position'] - prev_pos) > 0.05:
            trade_count += 1
        prev_pos = info['position']
    
    roi = (eval_env.net_worth - 100000) / 100000 * 100
    steps = eval_env.current_step - eval_env.lookback_window_size
    trades_per_step = trade_count / max(steps, 1) * 100
    
    print(f"ROI: {roi:+.2f}% | Trades: {trade_count} in {steps} steps ({trades_per_step:.1f}% trade rate)")
    print(f"Compare V4: +3.38% ROI, 21.2% trade rate")

if __name__ == '__main__':
    main()
