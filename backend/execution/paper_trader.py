"""
AutoBTCTrading V3 - Real-Time Paper Trading Engine
Hooks the PPO V3 RL agent up to live Kraken data (1m candles) and simulates
real-time order execution with slippage, commissions, and a local portfolio balance.
"""
import os
import time
import ccxt
import numpy as np
import pandas as pd
from datetime import datetime
from stable_baselines3 import PPO

# Reuse the microstructure logic from env.py to ensure the identical observation space
def compute_live_microstructure(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    body = (df['close'] - df['open'])
    wick_range = (df['high'] - df['low']).replace(0, 1e-8)
    
    df['ob_imbalance'] = body / wick_range
    df['spread_proxy'] = wick_range / df['close']
    df['momentum'] = df['close'].pct_change().fillna(0)
    
    df['vwap'] = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum().replace(0, 1)
    df['vwap_dev'] = (df['close'] - df['vwap']) / df['vwap'].replace(0, 1)
    df['vwap_dev'] = df['vwap_dev'].clip(-0.1, 0.1)
    
    return df.fillna(0)

def extract_live_observation(df: pd.DataFrame, position: float, initial_balance: float, current_net_worth: float, lookback=30) -> np.ndarray:
    """Extract the exact 272-dim observation vector expected by PPO V3."""
    frame = df.iloc[-lookback:].copy()
    
    # Needs to match env.py EXACTLY:
    base_price = frame['close'].iloc[0]
    norm_frame = frame[['open', 'high', 'low', 'close', 'volume']].copy()
    
    for col in ['open', 'high', 'low', 'close']:
        norm_frame[col] = (norm_frame[col] - base_price) / base_price
        
    vol_mean = norm_frame['volume'].mean()
    if vol_mean > 0:
        norm_frame['volume'] = norm_frame['volume'] / vol_mean
        
    ohlcv_obs = norm_frame.values.flatten()
    
    micro_frame = frame[['ob_imbalance', 'spread_proxy', 'momentum', 'vwap_dev']].copy()
    micro_obs = micro_frame.values.flatten()
    
    account_info = np.array([
        position,
        (current_net_worth / initial_balance) - 1.0
    ], dtype=np.float32)
    
    obs = np.concatenate([ohlcv_obs, micro_obs, account_info])
    return obs.astype(np.float32).reshape(1, -1)  # SB3 expects batch dim

class PaperTrader:
    def __init__(self, model_path: str, initial_balance: float = 100000.0, commission: float = 0.0002, slippage: float = 0.0001):
        self.model = PPO.load(model_path)
        self.exchange = ccxt.kraken({'enableRateLimit': True})
        
        self.initial_balance = initial_balance
        self.net_worth = initial_balance
        self.position = 0.0  # -1.0 to 1.0
        
        self.commission = commission
        self.slippage = slippage
        self.lookback = 30
        
        # Track history for reporting
        self.trade_history = []
        self.last_candle_ms = 0
        
        print("🧠 Paper Trading Engine Initialized")
        print(f"💰 Initial Capital: ${self.initial_balance:,.2f}")
        print(f"📦 Model loaded: {model_path}")
        
    def fetch_recent_data(self) -> pd.DataFrame:
        """Fetch enough recent 1m candles to compute microstructure and build the observation window."""
        # Need at least lookback + a bit extra for VWAP/Momentum stabilization
        klines = self.exchange.fetch_ohlcv('BTC/USDT', '1m', limit=100)
        df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        return df

    def run_live_loop(self):
        print("\n===================================================================")
        print("  🟢 STARTING LIVE PAPER TRADING (POLLING EVERY 1 MINUTE)          ")
        print("===================================================================")
        print("Waiting for next minute boundary...")
        
        while True:
            try:
                now = datetime.now()
                # Wait until exactly the top of the minute to fetch the closed candle
                if now.second != 5:  # Wait until 5 seconds past the minute to ensure exchange settled the candle
                    time.sleep(1)
                    continue
                
                print(f"\n[{now.strftime('%H:%M:%S')}] 📡 Fetching market state...")
                df = self.fetch_recent_data()
                
                latest_ms = df['timestamp'].iloc[-1]
                if latest_ms == self.last_candle_ms:
                    print("  ⚠️ No new candle yet. Skipping cycle.")
                    time.sleep(10)
                    continue
                    
                self.last_candle_ms = latest_ms
                latest_close = df['close'].iloc[-1]
                
                # 1. Update organic PnL from market movement
                if len(self.trade_history) > 0 and self.position != 0.0:
                    prev_close = df['close'].iloc[-2]
                    price_change_pct = (latest_close - prev_close) / prev_close
                    unrealized_pnl = self.position * self.net_worth * price_change_pct
                    self.net_worth += unrealized_pnl
                
                # 2. Compute state and get AI decision
                df_micro = compute_live_microstructure(df)
                obs = extract_live_observation(df_micro, self.position, self.initial_balance, self.net_worth, self.lookback)
                
                action, _ = self.model.predict(obs, deterministic=True)
                target_position = float(action[0][0])
                
                # Filter out microscopic jitter
                if abs(target_position - self.position) < 0.05:
                    target_position = self.position
                
                # 3. Execute Trade (Simulated)
                position_change = target_position - self.position
                trade_pnl = 0.0
                
                if position_change != 0.0:
                    # Apply trading costs (commission + slippage)
                    execution_cost = abs(position_change) * self.net_worth * (self.commission + self.slippage)
                    self.net_worth -= execution_cost
                    self.position = target_position
                    
                    direction = "LONG" if position_change > 0 else "SHORT"
                    
                    print(f"  🤖 AI DECISION: Executive Action Needed!")
                    print(f"  ⚡ Executing {direction}: Exposing {abs(position_change)*100:.1f}% to market")
                    print(f"  💸 Paid Slippage+Fees: ${execution_cost:.2f}")
                else:
                    print("  🤖 AI DECISION: HOLD CURRENT POSITION")
                
                roi = (self.net_worth - self.initial_balance) / self.initial_balance * 100
                
                # Formatting the UI Output
                bar_size = 20
                pos_bar = int(abs(self.position) * bar_size)
                bar_str = ("🟩" if self.position > 0 else "🟥") * pos_bar + "⬜" * (bar_size - pos_bar)
                
                print(f"  📊 BTC: ${latest_close:,.2f} | Pos: [{bar_str}] {self.position*100:+.1f}% | Capital: ${self.net_worth:,.2f} (ROI: {roi:+.3f}%)")
                
                # Sleep so we don't spam the loop in the 5th second
                time.sleep(30)
                
            except Exception as e:
                print(f"❌ [CRITICAL] Live Loop Error: {e}")
                time.sleep(10)

def main():
    # Auto-detect latest model (the autopsy creates progressively improved versions)
    models_dir = "d:/ydj/AutoBTCTrading/data/models"
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.zip') and 'ppo_btc' in f]
    if not model_files:
        print("❌ No model found. Run training first.")
        return
    model_files.sort(key=lambda f: os.path.getmtime(os.path.join(models_dir, f)), reverse=True)
    model_path = os.path.join(models_dir, model_files[0])
    print(f"🧠 Auto-detected latest model: {model_path}")
        
    trader = PaperTrader(model_path)
    
    try:
        trader.run_live_loop()
    except KeyboardInterrupt:
        print("\n🔴 Paper Trading manually stopped by user.")
        roi = (trader.net_worth - trader.initial_balance) / trader.initial_balance * 100
        print(f"🏁 Final Capital: ${trader.net_worth:,.2f} | ROI: {roi:+.3f}%")

if __name__ == '__main__':
    main()
