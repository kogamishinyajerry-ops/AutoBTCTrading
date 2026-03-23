import os
import sys
import asyncio
import ccxt.pro as ccxtpro
import ccxt
import pandas as pd
import numpy as np
import time
import sqlite3
from datetime import datetime, timedelta

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from stable_baselines3 import PPO

class WardenV7:
    def __init__(self, db_path="d:/ydj/AutoBTCTrading/data/paper_v7_trial.db"):
        self.db_path = db_path
        self.symbol = 'BTC/USDT'
        self.ws_exchange = ccxtpro.kraken({'enableRateLimit': True})
        self.rest_exchange = ccxt.kraken({'enableRateLimit': True})
        self.initial_balance = 100000.0
        self.net_worth = 100000.0
        self.position = 0.0 
        self.target_pos_ratio = 0.0
        
        self.lookback = 30
        self.ohlcv_history = [] 
        
        # Load Model
        model_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v7_industrial_final.zip"
        self.model = PPO.load(model_path)
        print(f"🧠 [V7 Warden] Model loaded from {model_path}")
        
        self.init_db()

    def init_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute('''
            CREATE TABLE IF NOT EXISTS trial_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                price REAL,
                action REAL,
                net_worth REAL
            )
        ''')
        conn.commit()
        conn.close()

    async def fetch_initial_data(self):
        print("📥 Fetching initial 60m history...")
        ohlcv = self.rest_exchange.fetch_ohlcv(self.symbol, timeframe='1m', limit=60)
        self.ohlcv_history = [
            {'timestamp': x[0], 'open': x[1], 'high': x[2], 'low': x[3], 'close': x[4], 'volume': x[5]}
            for x in ohlcv
        ]
        print(f"✅ Loaded {len(self.ohlcv_history)} candles.")

    def derive_microstructure(self, df):
        body = (df['close'] - df['open'])
        wick_range = (df['high'] - df['low']).replace(0, 1e-8)
        df['ob_imbalance'] = body / wick_range
        df['spread_proxy'] = wick_range / df['close']
        df['momentum'] = df['close'].pct_change().fillna(0)
        df['vwap'] = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum().replace(0, 1)
        df['vwap_dev'] = (df['close'] - df['vwap']) / df['vwap'].replace(0, 1)
        df['vwap_dev'] = df['vwap_dev'].fillna(0).clip(-0.1, 0.1)
        return df

    def construct_observation(self):
        df = pd.DataFrame(self.ohlcv_history[-30:]).copy()
        df = self.derive_microstructure(df)
        
        base_price = df['close'].iloc[0]
        features = ['open', 'high', 'low', 'close', 'volume']
        norm_frame = df[features].copy()
        for col in ['open', 'high', 'low', 'close']:
            norm_frame[col] = (norm_frame[col] - base_price) / (base_price + 1e-8)
        
        vol_mean = norm_frame['volume'].mean()
        if vol_mean > 0:
            norm_frame['volume'] = norm_frame['volume'] / vol_mean
        
        ohlcv_obs = norm_frame.values.flatten()
        micro_features = ['ob_imbalance', 'spread_proxy', 'momentum', 'vwap_dev']
        micro_obs = df[micro_features].values.flatten()
        sentiment_obs = np.array([0.1, -0.2, 0.05, 0] * 3, dtype=np.float32)
        account_obs = np.array([self.target_pos_ratio, (self.net_worth / self.initial_balance) - 1.0], dtype=np.float32)
        
        obs = np.concatenate([ohlcv_obs, micro_obs, sentiment_obs, account_obs])
        return obs.astype(np.float32)

    async def run(self, duration_mins=60):
        await self.fetch_initial_data()
        start_time = datetime.now()
        end_time = start_time + timedelta(minutes=duration_mins)
        
        print(f"🚀 Warden V7 Trial started. End time: {end_time.strftime('%H:%M:%S')}")
        
        while datetime.now() < end_time:
            mid_price = 0
            try:
                # 1. Attempt WS for real-time ticker
                ticker = await asyncio.wait_for(self.ws_exchange.watch_ticker(self.symbol), timeout=10)
                mid_price = (ticker['bid'] + ticker['ask']) / 2
            except:
                # 2. Fallback to REST for robust trial
                print("⚠️ WS Timeout. Falling back to REST Polling...")
                ticker = self.rest_exchange.fetch_ticker(self.symbol)
                mid_price = (ticker['ask'] + ticker['bid']) / 2 if (ticker['ask'] and ticker['bid']) else ticker['last']
            
            # Predict
            obs = self.construct_observation()
            action, _ = self.model.predict(obs, deterministic=True)
            new_target_ratio = float(action[0])
            
            if abs(new_target_ratio - self.target_pos_ratio) > 0.05:
                change = new_target_ratio - self.target_pos_ratio
                trade_cost = abs(change) * self.net_worth * 0.00015
                self.net_worth -= trade_cost
                self.target_pos_ratio = new_target_ratio
                print(f"[{datetime.now().strftime('%H:%M:%S')}] 🛡️ ACTION: {new_target_ratio:+.2f} | Px: ${mid_price:.2f} | NW: ${self.net_worth:.2f}")
            
            # Log
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("INSERT INTO trial_logs (timestamp, price, action, net_worth) VALUES (?, ?, ?, ?)",
                       (datetime.now().isoformat(), mid_price, self.target_pos_ratio, self.net_worth))
            conn.commit()
            conn.close()
            
            await asyncio.sleep(20) # 20s cycle to prevent rate limits
            
        print(f"🏁 Warden V7 Trial Complete. Final Net Worth: ${self.net_worth:.2f}")
        await self.ws_exchange.close()

if __name__ == "__main__":
    warden = WardenV7()
    asyncio.run(warden.run(duration_mins=60))
