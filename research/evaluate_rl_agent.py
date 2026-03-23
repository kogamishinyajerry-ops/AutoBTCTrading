import os
import time
import ccxt
import pandas as pd
from stable_baselines3 import PPO
from backend.rl.env import AutoBTCTradingEnv

def main():
    print("===================================================================")
    print("      🧪 AutoBTCTrading V2: Deep RL Validation & Inference 🧪      ")
    print("===================================================================")
    
    model_path = "d:/ydj/AutoBTCTrading/data/models/ppo_btc_v2.zip"
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}. Please run train_rl_agent.py first.")
        return
        
    print(f"📥 Loading PPO weights from {model_path}...")
    model = PPO.load(model_path)
    
    print("⏳ Fetching REAL market data for blind evaluation (last 240 mins)...")
    exchange = ccxt.kraken()
    klines = None
    for attempt in range(5):
        try:
            klines = exchange.fetch_ohlcv('BTC/USDT', '1m', limit=240)
            break
        except Exception as e:
            print(f"Failed to fetch market data (attempt {attempt+1}): {e}")
            time.sleep(2)
            
    if not klines:
        print("❌ Could not connect to Kraken. Aborting evaluation.")
        return
        
    df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    
    print("🌍 Reconstructing Sandbox Environment...")
    # Instantiate the env directly (not vectorized since we are evaluating)
    env = AutoBTCTradingEnv(df, initial_balance=100000.0)
    
    obs, info = env.reset()
    
    print("⚡ Activating Neural Network Inference for trading choices...")
    done = False
    
    history = []
    
    step = 0
    while not done:
        # Pass the observation to the ML policy
        action, _states = model.predict(obs, deterministic=True)
        
        # Step the environment
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # Log what the neural network decided to do visually
        current_time_str = pd.to_datetime(df['timestamp'].iloc[env.current_step-1], unit='ms').strftime('%H:%M:%S')
        pos = info['position']
        net_worth = info['net_worth']
        
        action_str = f"HOLD/FLAT {pos:+.2f}"
        if pos > 0.1:
            action_str = f"🟩 LONG  [{pos*100:+.1f}%] "
        elif pos < -0.1:
            action_str = f"🟥 SHORT [{pos*100:+.1f}%] "
            
        history.append({
            'time': current_time_str,
            'action': action_str,
            'capital': net_worth,
            'pnl': info['step_pnl']
        })
        
        # Print every 10 steps to keep the console clean
        if step % 10 == 0:
            print(f"[{current_time_str}] AI Decision -> {action_str} | Capital: ${net_worth:,.2f} | PnL: {info['step_pnl']:+.2f}")
            
        step += 1
        
    print("===================================================================")
    print("✅ EVALUATION RUN COMPLETE")
    print(f"💸 Final Capital: ${env.net_worth:,.2f}")
    roi = (env.net_worth - env.initial_balance) / env.initial_balance * 100
    print(f"📈 Total ROI: {roi:+.2f}%")
    print("===================================================================")

if __name__ == '__main__':
    main()
