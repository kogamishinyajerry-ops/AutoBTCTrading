"""
MLOps: Automated Arena Deathmatch
Pits the recently fine-tuned Challenger model against the current Champion model
over the last 7 days of market data.
If the Challenger wins based on Total ROI (and/or Sharpe metrics), it is crowned
the new Champion and overwrites the production model file.
"""
import os, sys, shutil
import pandas as pd
from stable_baselines3 import PPO

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rl.env_v10 import AutoBTCTradingEnvV10
from research.temporal_extractor_v9 import AttentionFeatureExtractorV9

def run_evaluation(model, env, df, label):
    obs, _ = env.reset()
    env.current_step = 100 # Fast forward to common start
    obs = env._next_observation()
    
    done = False
    
    # We don't need UI generation, just pure silent logic
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
    roi = (env.net_worth - 100000.0) / 1000.0 # Percentage
    return env.net_worth, roi

def auto_arena():
    print("==================================================")
    print("⚔️ MLOps Pipeline: Automated Arena Deathmatch")
    print("==================================================")
    
    champion_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v10_transformer_production.zip"
    challenger_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v10_transformer_challenger.zip"
    data_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
    
    if not os.path.exists(champion_path) or not os.path.exists(challenger_path):
        print("❌ Error: Cannot find both Champion and Challenger models.")
        return False
        
    print("⏳ Loading Parquet Data Lake...")
    df = pd.read_parquet(data_path)
    
    # Evaluate on the last 7 days (7 * 24 * 60 = 10,080 minutes)
    eval_window = 10080
    if len(df) > eval_window:
        eval_df = df.iloc[-eval_window:].reset_index(drop=True)
    else:
        eval_df = df.copy()
        
    print(f"📊 Validating models on the last {len(eval_df):,} minutes (~7 days) of Out-Of-Sample data...")
    
    print("⏳ Loading Models into memory...")
    try:
        model_champ = PPO.load(champion_path)
        model_chall = PPO.load(challenger_path)
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return False
        
    env_champ = AutoBTCTradingEnvV10(eval_df, initial_balance=100000.0, seq_len=30)
    print("  [>] Simulating Champion...")
    nw_champ, roi_champ = run_evaluation(model_champ, env_champ, eval_df, "Champion")
    
    env_chall = AutoBTCTradingEnvV10(eval_df, initial_balance=100000.0, seq_len=30)
    print("  [>] Simulating Challenger...")
    nw_chall, roi_chall = run_evaluation(model_chall, env_chall, eval_df, "Challenger")
    
    print("\n🏆 SCORING RESULTS:")
    print(f"   Champion (Current) : {roi_champ:+.2f}%  (${nw_champ:,.2f})")
    print(f"   Challenger (New)   : {roi_chall:+.2f}%  (${nw_chall:,.2f})")
    
    # Standard replacement logic: if ROI is better (or loss is explicitly smaller)
    if nw_chall > nw_champ:
        print("\n👑 THE CHALLENGER WINS! CROWNING NEW CHAMPION...")
        try:
            # Backup old champion
            backup_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v10_transformer_production_backup.zip"
            shutil.copyfile(champion_path, backup_path)
            # Promote challenger
            shutil.copyfile(challenger_path, champion_path)
            print("✅ Production model overwritten successfully. Old champion backed up.")
            return True
        except Exception as e:
            print(f"❌ Error during model promotion: {e}")
            return False
            
    else:
        print("\n🛡️ THE CHAMPION DEFENDS ITS TITLE.")
        print("Challenger failed to outperform the incumbent model. It will be discarded.")
        return False

if __name__ == "__main__":
    auto_arena()
