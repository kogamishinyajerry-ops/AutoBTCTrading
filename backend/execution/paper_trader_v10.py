"""
AutoBTCTrading V10 - Real-Time Paper Trading Engine
Hooks the PPO V10 Transformer agent up to live Kraken data (1m candles).
Maintains a sliding 30-step temporal sequence buffer.
"""
import os
import sys
import time
import ccxt
import numpy as np
import pandas as pd
from datetime import datetime
from stable_baselines3 import PPO

# Add project root to path
import pathlib
ROOT_DIR = pathlib.Path(__file__).parent.parent.parent.resolve()
sys.path.append(str(ROOT_DIR))

from backend.rl.env_v10 import AutoBTCTradingEnvV10
from research.temporal_extractor_v9 import AttentionFeatureExtractorV9

class PaperTraderV10:
    def __init__(self, model_path: str, initial_balance: float = 100000.0, commission: float = 0.00015):
        # We need the class definition in scope before loading
        self.model = PPO.load(model_path)
        self.exchange = ccxt.kraken({'enableRateLimit': True})
        
        self.initial_balance = initial_balance
        self.commission = commission
        
        print("🧠 V10 Temporal Paper Trading Engine Initialized")
        print(f"💰 Initial Capital: ${self.initial_balance:,.2f}")
        print(f"📦 Model loaded: {model_path}")
        
    def fetch_warmup_data(self) -> pd.DataFrame:
        """Fetch enough recent 1m candles to pre-fill the V10 temporal buffer (30 steps + margin)."""
        print("⏳ Fetching 100 historical candles to warm up the attention buffer...")
        klines = self.exchange.fetch_ohlcv('BTC/USDT', '1m', limit=100)
        df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        return df
        
    def fetch_latest_candle(self) -> pd.DataFrame:
        klines = self.exchange.fetch_ohlcv('BTC/USDT', '1m', limit=2)
        df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        return df

    def run_live_loop(self):
        print("\n===================================================================")
        print("  🟢 STARTING LIVE V10 PAPER TRADING (POLLING EVERY 1 MINUTE)      ")
        print("===================================================================")
        
        # Initialize the environment internally just to manage the state buffer naturally
        warmup_df = self.fetch_warmup_data()
        self.env = AutoBTCTradingEnvV10(warmup_df, initial_balance=self.initial_balance, seq_len=30)
        obs, _ = self.env.reset()
        
        # Sync the environment up to the absolute latest candle
        self.env.current_step = len(warmup_df) - 1
        obs = self.env._next_observation()
        
        last_candle_ms = warmup_df['timestamp'].iloc[-1]
        
        print(f"✅ V10 Buffer Armed. Observation Shape: {obs.shape}")
        print("Waiting for next minute boundary...")
        
        while True:
            try:
                now = datetime.now()
                # Wait until exactly the top of the minute to fetch the closed candle
                if now.second != 5:  # Wait until 5 seconds past the minute to ensure exchange settled
                    time.sleep(1)
                    continue
                
                print(f"\n[{now.strftime('%H:%M:%S')}] 📡 Fetching live market state...")
                latest_df = self.fetch_latest_candle()
                
                latest_ms = latest_df['timestamp'].iloc[-2] # The closed candle
                latest_live_ms = latest_df['timestamp'].iloc[-1] # The flowing incomplete candle
                
                if latest_ms == last_candle_ms:
                    print("  ⚠️ No new stable candle yet. Skipping cycle.")
                    time.sleep(10)
                    continue
                    
                last_candle_ms = latest_ms
                closed_candle_series = latest_df.iloc[-2]
                
                # Manually step the environment with a dummy action just to roll the state forward
                # We do this by appending the new row to env.df and incrementing step
                self.env.df.loc[len(self.env.df)] = latest_df.iloc[-2]
                self.env.df.loc[len(self.env.df)] = latest_df.iloc[-1] # Append flowing for lookahead calc
                
                # Pre-calculate internal PnL logic before stepping
                action, _ = self.model.predict(obs, deterministic=True)
                
                # Execute step in the isolated env
                obs, reward, terminated, truncated, info = self.env.step(action)
                
                target_position = self.env.position # Reading back the filtered position (e.g. friction filter)
                
                # Display results
                latest_close = closed_candle_series['close']
                roi = (self.env.net_worth - self.initial_balance) / self.initial_balance * 100
                
                bar_size = 20
                pos_ratio = min(1.0, abs(self.env.position) / self.env.max_leverage)
                pos_bar = int(pos_ratio * bar_size)
                bar_str = ("🟩" if self.env.position > 0 else "🟥" if self.env.position < 0 else "⬜") * pos_bar + "⬜" * (bar_size - pos_bar)
                
                print(f"  📊 BTC: ${latest_close:,.2f} | Pos: [{bar_str}] {self.env.position:+.2f}x | Capital: ${self.env.net_worth:,.2f} (ROI: {roi:+.3f}%)")
                
                if self.env.steps_since_last_trade == 0:
                    direction = "LONG" if self.env.position > 0 else "SHORT" if self.env.position < 0 else "FLAT"
                    print(f"  ⚡ NEW TRADE EXECUTED -> {self.env.position:+.2f}x {direction}")
                    
                time.sleep(40) # Sleep remainder of the minute
                
            except Exception as e:
                print(f"❌ [CRITICAL] Live Loop Error: {e}")
                time.sleep(10)

def main():
    model_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v10_transformer_production.zip"
    if not os.path.exists(model_path):
        print(f"❌ No V10 model found at {model_path}.")
        return
        
    trader = PaperTraderV10(model_path)
    try:
        trader.run_live_loop()
    except KeyboardInterrupt:
        print("\n🔴 Paper Trading manually stopped by user.")
        roi = (trader.env.net_worth - trader.initial_balance) / trader.initial_balance * 100
        print(f"🏁 Final Capital: ${trader.env.net_worth:,.2f} | ROI: {roi:+.3f}%")

if __name__ == '__main__':
    main()
