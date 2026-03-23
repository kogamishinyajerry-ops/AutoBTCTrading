import os
import sys
import asyncio
import ccxt.pro as ccxtpro
import pandas as pd
import numpy as np
import time
import sqlite3
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class PaperWarden:
    def __init__(self, db_path="d:/ydj/AutoBTCTrading/data/paper_trading.db"):
        self.db_path = db_path
        self.exchange = ccxtpro.kraken({'enableRateLimit': True})
        self.symbol = 'BTC/USDT'
        self.balance = 100000.0
        self.position = 0.0 # Base coin position
        
        self.init_db()
        print("🛡️ Paper Warden Initialized.")
        
    def init_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute('''
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                side TEXT,
                price REAL,
                amount REAL,
                pnl REAL,
                balance REAL,
                rationale TEXT
            )
        ''')
        conn.commit()
        conn.close()

    def log_trade(self, side, price, amount, pnl, rationale):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute('''
            INSERT INTO trades (timestamp, side, price, amount, pnl, balance, rationale)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (datetime.now().isoformat(), side, price, amount, pnl, self.balance, rationale))
        conn.commit()
        conn.close()
        
    async def run(self):
        print(f"📡 Connecting to {self.exchange.id} WebSocket...")
        
        from stable_baselines3 import PPO
        
        model_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v7_industrial_final.zip"
        if not os.path.exists(model_path):
            print(f"⚠️ V7 Model not found at {model_path}!")
            print("   Please run research/train_rl_v7_industrial.py first.")
            print("   Operating in dummy standby mode...")
            has_model = False
        else:
            model = PPO.load(model_path)
            has_model = True
            print("🧠 V7 Industrial Model Loaded Successfully.")
            
        print("====================================")
        print("⚔️ SANDBOX SENTINEL ACTIVATED")
        print("   Listening for tick data...")
        print("====================================")
        
        try:
            while True:
                # 1. Fetch live orderbook via WS
                orderbook = await self.exchange.watch_order_book(self.symbol)
                
                # 2. Fetch live trades via WS
                trades = await self.exchange.watch_trades(self.symbol)
                
                # 3. Create dummy observation (Requires integration with sliding window)
                # In full production, we pull the last 30 1m candles from DB and append this live tick
                
                best_bid = orderbook['bids'][0][0] if len(orderbook['bids']) > 0 else 0
                best_ask = orderbook['asks'][0][0] if len(orderbook['asks']) > 0 else 0
                mid_price = (best_bid + best_ask) / 2
                
                # Mock action for architecture skeleton
                action = 0.0
                if has_model:
                    # obs = construct_live_obs_vector(recent_candles, orderbook)
                    # action, _ = model.predict(obs, deterministic=True)
                    pass
                else:
                    # Random noise for testing the sentinel infrastructure
                    action = np.random.uniform(-1, 1)
                    
                target_pos_usd = action * self.balance
                current_pos_usd = self.position * mid_price
                
                delta_usd = target_pos_usd - current_pos_usd
                
                # If change is > 5% of portfolio, execute a ghost trade
                if abs(delta_usd) > self.balance * 0.05:
                    side = 'BUY' if delta_usd > 0 else 'SELL'
                    amount_btc = abs(delta_usd) / mid_price
                    
                    # Apply brutal slippage and fee simulation
                    fee = abs(delta_usd) * 0.00015
                    slippage = abs(delta_usd) * 0.0005
                    total_friction = fee + slippage
                    
                    self.balance -= total_friction
                    
                    if side == 'BUY':
                        self.position += amount_btc
                        self.balance -= abs(delta_usd)
                    else:
                        self.position -= amount_btc
                        self.balance += abs(delta_usd)
                        
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] 🛡️ GHOST {side} | Amount: {amount_btc:.4f} BTC @ ${mid_price:.2f} | Fee: ${total_friction:.2f} | Eq: ${self.balance + self.position*mid_price:.2f}")
                    
                    self.log_trade(side, mid_price, amount_btc, -total_friction, "V7 Model Delta Trigger")
                    
                await asyncio.sleep(3) # Pulse rate
                
        except Exception as e:
            print(f"🚨 WebSocket Error: {e}")
        finally:
            await self.exchange.close()

if __name__ == "__main__":
    warden = PaperWarden()
    asyncio.run(warden.run())
