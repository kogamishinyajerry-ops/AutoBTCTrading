import os
import sys
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from backend.rl.env_v12 import AutoBTCTradingEnvV12

class VisualCombatDrillV12:
    def __init__(self, model_path: str):
        print(f"🧠 Loading V12 Sniper Model: {model_path}")
        self.model = PPO.load(model_path)
        
        # Load local data lake
        df_full = pd.read_parquet("d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet")
        
        # Fast-forward replay setup: 200 candles warmup, 100 for live visual replay
        self.df_warmup = df_full.tail(300).head(200).reset_index(drop=True)
        self.df_live = df_full.tail(100).reset_index(drop=True)
        
        self.env = AutoBTCTradingEnvV12(self.df_warmup, initial_balance=100000.0)
        self.obs, _ = self.env.reset()
        
        print("⏳ Warming up V12 buffer (200 candles)...")
        for _ in range(190):
            action, _ = self.model.predict(self.obs, deterministic=True)
            self.obs, reward, terminated, truncated, info = self.env.step(action)
            if terminated or truncated: break
            
        # Matplotlib Setup
        plt.ion()
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [2, 1]})
        self.fig.canvas.manager.set_window_title('V12 Sniper Live Combat Monitor')
        self.fig.patch.set_facecolor('#1e1e1e')
        
        self.times = []
        self.prices = []
        self.nws = []
        self.positions = []
        self.entry_prices = []
        self.trailing_stops = []
        
    def run_visual_loop(self):
        print("🔥 Starting V12 Sniper Visual Drill...")
        for i in range(len(self.df_live)):
            new_candle = self.df_live.iloc[i]
            self.env.df = pd.concat([self.env.df, pd.DataFrame([new_candle])], ignore_index=True)
            
            action, _ = self.model.predict(self.obs, deterministic=True)
            self.obs, reward, terminated, truncated, info = self.env.step(action)
            
            current_price = new_candle['close']
            nw = info['net_worth']
            pos = info['leverage']
            entry = self.env.entry_price
            
            self.times.append(i)
            self.prices.append(current_price)
            self.nws.append(nw)
            self.positions.append(pos)
            self.entry_prices.append(entry)
            
            # Calculate dynamic trailing stop level for visualization
            trailing_stop = np.nan
            if abs(pos) > 0.1 and entry > 0:
                direction = 1.0 if pos > 0 else -1.0
                peak_roi = self.env.max_unrealized_roi
                if peak_roi >= 0.015:
                    # 0.5% below peak (this triggers the penalty logic in env_v12)
                    trailing_stop = entry * (1.0 + direction * (peak_roi - 0.01))
                    
            self.trailing_stops.append(trailing_stop)
            
            # Render Top Chart (Price & Stops)
            self.ax1.clear()
            self.ax1.set_facecolor('#1e1e1e')
            self.ax1.tick_params(colors='white')
            self.ax1.plot(self.times, self.prices, label='BTC Price', color='white', linewidth=2)
            
            if entry > 0:
                self.ax1.axhline(y=entry, color='cyan', linestyle='--', alpha=0.7, label='Entry Price')
            
            # Highlight trailing stop level if active
            stop_points_x = [t for t, s in zip(self.times, self.trailing_stops) if not np.isnan(s)]
            stop_points_y = [s for s in self.trailing_stops if not np.isnan(s)]
            if stop_points_x:
                self.ax1.plot(stop_points_x, stop_points_y, 'ro', markersize=4, label='Trailing Stop Trigger')
                
            pos_str = f"LONG {pos:.2f}x" if pos > 0 else f"SHORT {abs(pos):.2f}x" if pos < 0 else "FLAT"
            pos_color = '#00ff00' if pos > 0 else '#ff0000' if pos < 0 else 'white'
            
            self.ax1.set_title(f"V12 Sniper | {pos_str}", color=pos_color, fontsize=14, pad=10)
            self.ax1.legend(loc='upper left', facecolor='#1e1e1e', labelcolor='white')
            
            # Render Bottom Chart (Net Worth)
            self.ax2.clear()
            self.ax2.set_facecolor('#1e1e1e')
            self.ax2.tick_params(colors='white')
            
            roi = (nw/100000.0 - 1)*100
            roi_color = '#00ff00' if roi >= 0 else '#ff0000'
            self.ax2.plot(self.times, self.nws, color=roi_color, linewidth=2)
            self.ax2.set_title(f"Equity: ${nw:,.2f} (ROI: {roi:+.2f}%)", color=roi_color, fontsize=12)
            
            plt.tight_layout()
            plt.pause(0.15) # Animate at ~6 FPS
            
            if terminated:
                print("💀 Liquidation")
                break
                
        print("🏁 Visual Drill Complete. Window closing in 5 seconds...")
        plt.pause(5)
        plt.close()

if __name__ == "__main__":
    model_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v12_sniper_production.zip"
    drill = VisualCombatDrillV12(model_path)
    drill.run_visual_loop()
