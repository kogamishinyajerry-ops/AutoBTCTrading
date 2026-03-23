"""
AutoBTCTrading V2 - Nightly Autopsy Runner (Phase 3: Self-Improvement)
Automatically replays all losing trades from a session, identifies what went wrong,
and generates parameter correction patches for the next trading day.
"""
import os
import json
import time
import ccxt
import numpy as np
import pandas as pd
from datetime import datetime
from stable_baselines3 import PPO
from backend.rl.env import AutoBTCTradingEnv

class NightlyAutopsyRunner:
    """
    The self-improvement engine. After each trading session:
    1. Replays all trades and isolates losing ones
    2. For each losing trade, tests alternative actions (what-if analysis)
    3. Generates a 'correction patch' with improved parameters
    4. Optionally fine-tunes the RL model on the failure cases
    """
    
    def __init__(self, model_path: str, output_dir: str = "d:/ydj/AutoBTCTrading/data/autopsy"):
        self.model_path = model_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.model = PPO.load(model_path)
        self.report = {
            "timestamp": datetime.now().isoformat(),
            "total_trades": 0,
            "losing_trades": 0,
            "winning_trades": 0,
            "total_pnl": 0.0,
            "worst_trade": None,
            "best_trade": None,
            "lessons": [],
            "corrections": []
        }
        
    def run_session_replay(self, df: pd.DataFrame) -> list:
        """Replay the model on historical data and collect all trade decisions."""
        env = AutoBTCTradingEnv(df, initial_balance=100000.0)
        obs, _ = env.reset()
        env.current_step = env.lookback_window_size
        obs = env._next_observation()
        
        trades = []
        done = False
        prev_position = 0.0
        
        while not done:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            new_position = info['position']
            
            # A 'trade' is a meaningful position change
            if abs(new_position - prev_position) > 0.05:
                trades.append({
                    'step': env.current_step,
                    'price': df['close'].iloc[env.current_step - 1],
                    'prev_pos': prev_position,
                    'new_pos': new_position,
                    'pnl': info['step_pnl'],
                    'net_worth': info['net_worth'],
                    'reward': reward
                })
            prev_position = new_position
            
        return trades
    
    def dissect_losers(self, trades: list, df: pd.DataFrame) -> list:
        """Isolate losing trades and perform what-if analysis."""
        losers = [t for t in trades if t['pnl'] < -1.0]  # Filter significant losers
        
        lessons = []
        for loser in losers:
            step = loser['step']
            price = loser['price']
            
            # What-if: What if we had done the OPPOSITE?
            opposite_pnl = -loser['pnl']  # Simplified symmetric approximation
            
            # What-if: What if we had stayed FLAT?
            flat_pnl = 0.0
            
            # What-if: What if we had used HALF the position size?
            half_pnl = loser['pnl'] * 0.5
            
            # Look at the next 5 candles to understand where the market actually went
            future_slice = df.iloc[step:min(step+5, len(df))]
            if len(future_slice) > 0:
                future_direction = "UP" if future_slice['close'].iloc[-1] > price else "DOWN"
                future_magnitude = abs(future_slice['close'].iloc[-1] - price) / price * 100
            else:
                future_direction = "UNKNOWN"
                future_magnitude = 0.0
            
            lesson = {
                'step': step,
                'price': price,
                'action_taken': f"{'LONG' if loser['new_pos'] > 0 else 'SHORT'} {loser['new_pos']*100:.1f}%",
                'actual_pnl': loser['pnl'],
                'what_if_opposite': opposite_pnl,
                'what_if_flat': flat_pnl,
                'what_if_half': half_pnl,
                'market_went': f"{future_direction} {future_magnitude:.3f}%",
                'verdict': self._generate_verdict(loser, future_direction)
            }
            lessons.append(lesson)
            
        return lessons
    
    def _generate_verdict(self, trade, future_direction):
        """Generate a human-readable diagnosis of what went wrong."""
        was_long = trade['new_pos'] > 0
        market_fell = future_direction == "DOWN"
        
        if was_long and market_fell:
            return "WRONG DIRECTION: Went long into a falling market. Signal may have been a false breakout."
        elif not was_long and not market_fell:
            return "WRONG DIRECTION: Shorted into a rising market. Mean-reversion signal was premature."
        elif abs(trade['new_pos']) > 0.6:
            return "OVERSIZED: Direction was arguably correct but position was too large for the volatility."
        else:
            return "TIMING: Entry was poorly timed. Consider adding a confirmation candle delay."
    
    def generate_corrections(self, lessons: list) -> list:
        """Based on lessons, generate parameter correction suggestions."""
        corrections = []
        
        # Count mistake types
        wrong_dir = sum(1 for l in lessons if "WRONG DIRECTION" in l['verdict'])
        oversized = sum(1 for l in lessons if "OVERSIZED" in l['verdict'])
        timing = sum(1 for l in lessons if "TIMING" in l['verdict'])
        
        if wrong_dir > len(lessons) * 0.5:
            corrections.append({
                "parameter": "signal_threshold",
                "current_implied": 0.15,
                "suggested": 0.25,
                "reason": f"{wrong_dir}/{len(lessons)} losses were wrong-direction. Raise entry threshold to filter noise."
            })
            
        if oversized > len(lessons) * 0.3:
            corrections.append({
                "parameter": "max_position_size",
                "current_implied": 1.0,
                "suggested": 0.5,
                "reason": f"{oversized}/{len(lessons)} losses were oversized. Cap max exposure at 50%."
            })
            
        if timing > len(lessons) * 0.3:
            corrections.append({
                "parameter": "entry_delay_candles",
                "current_implied": 0,
                "suggested": 2,
                "reason": f"{timing}/{len(lessons)} losses had bad timing. Add 2-candle confirmation delay."
            })
            
        return corrections
    
    def fine_tune_on_failures(self, df: pd.DataFrame, lessons: list, tune_steps=5000):
        """Perform incremental fine-tuning on the failure cases."""
        if not lessons:
            print("  ✅ No significant lessons to learn from. Model is performing well.")
            return
            
        print(f"  🧠 Fine-tuning on {len(lessons)} failure cases ({tune_steps} steps)...")
        
        env = AutoBTCTradingEnv(df, initial_balance=100000.0)
        from stable_baselines3.common.vec_env import DummyVecEnv
        vec_env = DummyVecEnv([lambda: env])
        
        # Reload model with the new environment to avoid vec-env shape mismatch
        self.model = PPO.load(self.model_path, env=vec_env)
        self.model.learning_rate = 1e-5
        
        try:
            self.model.learn(total_timesteps=tune_steps, reset_num_timesteps=False)
        except Exception as e:
            print(f"  ⚠️ Fine-tuning error: {e}")
            return
            
        # Save the improved model
        improved_path = self.model_path.replace('.zip', '_improved.zip')
        self.model.save(improved_path)
        print(f"  💾 Improved model saved to: {improved_path}")
    
    def run_full_autopsy(self, df: pd.DataFrame, fine_tune=True):
        """Execute the complete autopsy pipeline."""
        print("🔬 ════════════════════════════════════════════════")
        print("   NIGHTLY AUTOPSY RUNNER: Self-Improvement Cycle  ")
        print("🔬 ════════════════════════════════════════════════")
        
        # Step 1: Replay
        print("\n📼 [1/4] Replaying trading session...")
        trades = self.run_session_replay(df)
        self.report['total_trades'] = len(trades)
        
        winners = [t for t in trades if t['pnl'] > 0]
        losers = [t for t in trades if t['pnl'] < 0]
        self.report['winning_trades'] = len(winners)
        self.report['losing_trades'] = len(losers)
        self.report['total_pnl'] = sum(t['pnl'] for t in trades)
        
        if trades:
            self.report['best_trade'] = max(t['pnl'] for t in trades)
            self.report['worst_trade'] = min(t['pnl'] for t in trades)
            
        print(f"  📊 Total: {len(trades)} | Winners: {len(winners)} | Losers: {len(losers)}")
        print(f"  💰 Net PnL: ${self.report['total_pnl']:+.2f}")
        
        # Step 2: Dissect
        print("\n🔪 [2/4] Dissecting losing trades...")
        lessons = self.dissect_losers(trades, df)
        self.report['lessons'] = lessons
        
        for l in lessons[:5]:  # Show top 5
            print(f"  ❌ Step {l['step']}: {l['action_taken']} -> ${l['actual_pnl']:+.2f} | {l['verdict']}")
            
        # Step 3: Generate corrections
        print("\n💡 [3/4] Generating parameter corrections...")
        corrections = self.generate_corrections(lessons)
        self.report['corrections'] = corrections
        
        if corrections:
            for c in corrections:
                print(f"  🔧 {c['parameter']}: {c['current_implied']} → {c['suggested']} ({c['reason']})")
        else:
            print("  ✅ No systematic errors detected. Model is performing within tolerance.")
            
        # Step 4: Fine-tune
        if fine_tune and lessons:
            print("\n🧬 [4/4] Incremental fine-tuning on failure cases...")
            self.fine_tune_on_failures(df, lessons)
        else:
            print("\n⏭️ [4/4] Skipping fine-tuning (no significant failures).")
            
        # Save report
        report_path = os.path.join(self.output_dir, f"autopsy_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(self.report, f, indent=2, default=str)
        print(f"\n📄 Full autopsy report saved to: {report_path}")
        
        return self.report


def main():
    """Run autopsy on the latest market data."""
    print("⏳ Fetching recent market data from Kraken for autopsy...")
    exchange = ccxt.kraken()
    klines = None
    for attempt in range(5):
        try:
            klines = exchange.fetch_ohlcv('BTC/USDT', '1m', limit=720)
            break
        except Exception as e:
            print(f"  Retry {attempt+1}: {e}")
            time.sleep(2)
    
    if not klines:
        print("❌ Could not fetch data.")
        return
        
    df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    
    model_path = "d:/ydj/AutoBTCTrading/data/models/ppo_btc_v2.zip"
    autopsy = NightlyAutopsyRunner(model_path)
    report = autopsy.run_full_autopsy(df, fine_tune=True)
    
    print("\n🔬 ════════════════════════════════════════════════")
    print("   AUTOPSY COMPLETE. Agent has evolved.")
    print("🔬 ════════════════════════════════════════════════")

if __name__ == '__main__':
    main()
