"""
V11 Live Combat Drill: Real-Time Paper Trading
Uses the promoted V11 model with 15-factor Genetic Attention architecture.
Polls 1m candles and executes paper trades based on model logic.
"""
import os, sys, time, json
import ccxt
import numpy as np
import pandas as pd
from datetime import datetime
from collections import deque
from stable_baselines3 import PPO

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.rl.env_v11 import AutoBTCTradingEnvV11
from research.temporal_extractor_v11 import MultiAxisAttentionExtractorV11

class combat_drill_v11:
    def __init__(self, model_path: str, initial_balance=100000.0):
        self.initial_balance = initial_balance
        self.net_worth = initial_balance
        self.position = 0.0
        
        # Load V11 Model
        print(f"🧠 Loading V11 Genetic Attention Model: {os.path.basename(model_path)}")
        self.model = PPO.load(model_path)
        
        # Initialize Exchange
        self.exchange = ccxt.binance({'enableRateLimit': True})
        
        # Setup Environment for state management
        # We start with empty DF and will fill it during warmup
        self.env = AutoBTCTradingEnvV11(pd.DataFrame(), initial_balance=initial_balance)
        self.last_candle_ms = 0
        
    def warmup(self):
        print("⏳ Warming up V11 buffer (fetching last 100 candles)...")
        klines = self.exchange.fetch_ohlcv('BTC/USDT', '1m', limit=100)
        df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        
        self.env.df = df
        self.env.current_step = len(df) - 1
        
        obs, _ = self.env.reset() # This will use the DF we just set
        # Reset again handles the internal brain initialization
        self.last_candle_ms = df['timestamp'].iloc[-1]
        print(f"✅ V11 Observation Armed: {obs.shape}")
        return obs

    def run(self):
        obs = self.warmup()
        
        print("\n" + "="*70)
        print("  🔥 V11 LIVE COMBAT DRILL INITIATED (POLLING EVERY 60s)  ")
        print("="*70 + "\n")
        
        while True:
            try:
                now = datetime.now()
                # Fetch at 10s past the minute to ensure candle closure
                if now.second != 10:
                    time.sleep(1)
                    continue
                
                # Fetch latest 5 candles to be safe
                klines = self.exchange.fetch_ohlcv('BTC/USDT', '1m', limit=5)
                if not klines or len(klines) < 2:
                    print(f"[{now.strftime('%H:%M:%S')}] ⚠️ Exchange returned insufficient data.")
                    time.sleep(5)
                    continue
                    
                df_new = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                # The second to last candle is the most recently closed one
                closed_candle_idx = len(df_new) - 2
                closed_candle = df_new.iloc[closed_candle_idx]
                closed_ms = closed_candle['timestamp']
                
                if closed_ms == self.last_candle_ms:
                    print(f"[{now.strftime('%H:%M:%S')}] ⏳ Waiting for candle closure...")
                    time.sleep(5)
                    continue
                
                self.last_candle_ms = closed_ms
                
                # Update Env DF
                # Logic: append new candle to env's historical dataframe
                self.env.df = pd.concat([self.env.df, pd.DataFrame([closed_candle])], ignore_index=True)
                
                # Get current observation (includes the newly added candle in buffer)
                # obs shape: (30 * 15) + 14 = 464
                obs = self.env._next_observation()
                action, _ = self.model.predict(obs, deterministic=True)
                
                # Execute step in the environment simulation part
                # Note: env_v11.step advanced current_step, but we handle the live candle manually
                # To keep env.step working correctly (it looks at df.iloc[current_step] and next),
                # we need to ensure current_step is correct.
                self.env.current_step = len(self.env.df) - 2
                
                # Mock a next price by using the flowing (latest) candle's open
                flowing_candle = df_new.iloc[-1]
                self.env.df = pd.concat([self.env.df, pd.DataFrame([flowing_candle])], ignore_index=True)
                
                obs_next, reward, terminated, truncated, info = self.env.step(action)
                
                # Update our loop observation
                obs = obs_next
                
                # Logging
                roi = (self.env.net_worth - self.initial_balance) / self.initial_balance * 100
                pos = self.env.position
                
                # Visual Bar
                bar_size = 20
                pos_ratio = min(1.0, abs(pos) / self.env.max_leverage)
                pos_bar = int(pos_ratio * bar_size)
                bar_ch = "🟩" if pos > 0 else "🟥" if pos < 0 else "⬜"
                bar = bar_ch * pos_bar + "⬜" * (bar_size - pos_bar)
                
                # Get brain signals for transparency
                sigs = self.env.signal_buffer[-1]
                # Genetic alphas are indices 11-14
                genetic_sig = np.mean(sigs[11:])
                
                print(f"[{now.strftime('%H:%M')}] BTC ${closed_candle['close']:,.2f} | "
                      f"Pos:[{bar}]{pos:+.2f}x | NW:${self.env.net_worth:,.2f} ({roi:+.3f}%) | "
                      f"GenSig:{genetic_sig:+.2f} | Rwd:{reward:+.4f}")
                
                if terminated:
                    print("💀 LIQUIDATION DETECTED in Paper Trading. Resetting...")
                    self.env.reset()
                
                time.sleep(45) # Wait for next cycle
                
            except KeyboardInterrupt:
                print("\n🛑 Combat Drill Terminated.")
                break
            except Exception as e:
                import traceback
                print(f"❌ Error in Live Loop: {e}")
                traceback.print_exc()
                time.sleep(10)

if __name__ == "__main__":
    model_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v10_transformer_production.zip"
    drill = combat_drill_v11(model_path)
    drill.run()
