"""
AutoBTCTrading V4 - PPO Training with Anti-Overtrading Reward
Clean start with the V4 reward function:
  - 50x higher turnover penalty (0.1 -> 5.0)
  - 3-minute minimum hold time enforcement
  - Patience bonus for holding steady
  - 200K steps for deeper convergence
"""
import os, time, ccxt
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from backend.rl.env import AutoBTCTradingEnv
from backend.rl.data_fetcher import load_cached_data

class V4Callback(BaseCallback):
    def __init__(self, save_dir, save_freq=50000, verbose=1):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.save_freq = save_freq
        
    def _on_step(self):
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(self.save_dir, f"ppo_btc_v4_ckpt_{self.n_calls}")
            self.model.save(path)
            print(f"  [Checkpoint] Saved at step {self.n_calls}")
        return True

def main():
    print("=" * 60)
    print("  PPO V4: Anti-Overtrading Surgery Training")
    print("  Turnover penalty: 5.0 (was 0.1)")
    print("  Min hold time: 3 steps")
    print("  Patience bonus: +0.1 per hold step")
    print("=" * 60)
    
    # Load cached data or fetch fresh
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
        
    print(f"Data: {len(df)} candles")
    
    n_envs = 4
    env = DummyVecEnv([lambda: AutoBTCTradingEnv(df) for _ in range(n_envs)])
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
    
    callback = V4Callback(models_dir, save_freq=50000)
    
    print("\nTraining 200K steps...")
    start = time.time()
    model.learn(total_timesteps=200000, callback=callback)
    duration = time.time() - start
    
    save_path = os.path.join(models_dir, "ppo_btc_v4")
    model.save(save_path)
    
    print(f"\n{'=' * 60}")
    print(f"V4 TRAINING COMPLETE ({duration:.1f}s)")
    print(f"Model saved: {save_path}.zip")
    print(f"{'=' * 60}")
    
    # Quick validation
    print("\nQuick validation...")
    eval_env = AutoBTCTradingEnv(df)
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
    print(f"Compare V3: ~386 trades in 400 steps (96.5%)")

if __name__ == '__main__':
    main()
