import os
import sys
import pandas as pd
import numpy as np
import ccxt
from stable_baselines3 import PPO

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rl.env_v11 import AutoBTCTradingEnvV11

def simulate_last_13h():
    model_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v11_aggressive_production.zip"
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return
        
    print(f"🧠 Loading V11-Aggressive Model from {model_path}")
    model = PPO.load(model_path)
    
    print("📡 Fetching last 1000 minutes of data from local Parquet Data Lake...")
    df_full = pd.read_parquet("d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet")
    df = df_full.tail(1000).reset_index(drop=True)
    
    # We want to simulate the last 13 hours (780 candles). 
    # But env needs warmup.
    # We will initialize the env with the full 1000 candles.
    env = AutoBTCTradingEnvV11(df, initial_balance=100000.0, seq_len=30)
    
    # Set current step to 1000 - 780 = 220
    start_idx = len(df) - 780
    env.current_step = start_idx
    
    # Needs to reset to fill brain buffer. But reset() randomize or sets to beginning.
    # Let's manually warm up the buffer like reset does.
    env.signal_buffer.clear()
    env.pnl_history.clear()
    env.net_worth = 100000.0
    env.max_net_worth = 100000.0
    env.position = 0.0
    env.prev_action = 0.0
    
    for i in range(start_idx - 30, start_idx):
        row = env.df.iloc[i].to_dict()
        mock_ob = {'bids': [[row['low'], 1.0]], 'asks': [[row['high'], 1.0]]}
        sigs, _, _ = env.brain.generate_composite_score(row, mock_ob, [])
        env.signal_buffer.append(sigs)
        
    obs = env._next_observation()
    
    print(f"🔥 Starting 13-Hour V11-Aggressive Simulation ({start_idx} to {len(df)-1})...")
    
    max_roi = 0.0
    min_roi = 0.0
    initial_balance = env.initial_balance
    
    for i in range(start_idx, len(df)-1):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        roi = (env.net_worth - initial_balance) / initial_balance * 100
        max_roi = max(max_roi, roi)
        min_roi = min(min_roi, roi)
        
        if terminated:
            print(f"💀 Liquidation at step {i}!")
            break
            
    final_roi = (env.net_worth - initial_balance) / initial_balance * 100
    print("\n" + "="*50)
    print("📊 13-HOUR COMBAT SIMULATION RESULTS (V11-Aggressive)")
    print("="*50)
    print(f"💰 Initial Capital: ${initial_balance:,.2f}")
    print(f"🏁 Final Capital:   ${env.net_worth:,.2f}")
    print(f"📈 Final ROI:       {final_roi:+.3f}%")
    print(f"🚀 Max Peak ROI:    {max_roi:+.3f}%")
    print(f"📉 Max Drawdown:    {min_roi:+.3f}%")
    print("="*50)
    
if __name__ == "__main__":
    simulate_last_13h()
