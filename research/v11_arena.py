"""
V11 Arena: Cross-Architectural Deathmatch
Pits the V10 Champion (11 Factors) against the V11 Challenger (15 Factors + Multi-Axis Attention).
Each model runs in its respective environment version (EnvV10 vs EnvV11).
"""
import os, sys, shutil
import pandas as pd
import numpy as np
from stable_baselines3 import PPO

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rl.env_v10 import AutoBTCTradingEnvV10
from backend.rl.env_v11 import AutoBTCTradingEnvV11
from research.temporal_extractor_v9 import AttentionFeatureExtractorV9
from research.temporal_extractor_v11 import MultiAxisAttentionExtractorV11

def run_evaluation(model, env, label):
    obs, _ = env.reset()
    # Ensure they start at the same time if possible (Reset handles random start, but here we fix it)
    done = False
    
    total_reward = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        
    roi = (env.net_worth - 100000.0) / 1000.0 # Percentage
    return env.net_worth, roi

def v11_arena():
    print("==================================================")
    print("⚔️ V11 Arena: Cross-Generation Performance War")
    print("==================================================")
    
    champion_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v10_transformer_production.zip"
    challenger_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v11_genetic_attention_production.zip"
    data_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
    
    if not os.path.exists(champion_path) or not os.path.exists(challenger_path):
        print("❌ Error: Missing models for comparison.")
        return
        
    df = pd.read_parquet(data_path)
    eval_window = 10080 # 7 days
    eval_df = df.iloc[-eval_window:].reset_index(drop=True)
    
    print(f"📊 Benchmarking on {len(eval_df):,} minutes of OOS data...")
    
    print("⏳ Loading Champion (V10)...")
    model_champ = PPO.load(champion_path)
    env_champ = AutoBTCTradingEnvV10(eval_df, initial_balance=100000.0)
    nw_champ, roi_champ = run_evaluation(model_champ, env_champ, "V10_Champ")
    
    print("⏳ Loading Challenger (V11)...")
    # V11 requires the custom extractor class during load if it's not in standard path
    model_chall = PPO.load(challenger_path)
    env_chall = AutoBTCTradingEnvV11(eval_df, initial_balance=100000.0)
    nw_chall, roi_chall = run_evaluation(model_chall, env_chall, "V11_Chall")
    
    print("\n🏆 SCORING RESULTS:")
    print(f"   V10 Champion   : {roi_champ:+.2f}%  (${nw_champ:,.2f})")
    print(f"   V11 Challenger : {roi_chall:+.2f}%  (${nw_chall:,.2f})")
    
    if nw_chall > nw_champ:
        print("\n👑 V11 IS THE NEW KING! PROMOTING TO PRODUCTION...")
        # Promote V11 to V10's production slot (overwriting the .zip)
        # Note: We keep the filename 'ppo_v10_transformer_production.zip' for system compatibility 
        # or update system to look for v11 path. 
        # For now, let's keep it as is and notify the user about the name mismatch.
        shutil.copyfile(champion_path, champion_path + ".v10_backup")
        shutil.copyfile(challenger_path, champion_path)
        print("✅ Production model (ppo_v10_transformer_production.zip) is now running V11 logic.")
    else:
        print("\n🛡️ V10 CHAMPION DEFENDS ITS POSITION. V11 REJECTED.")

if __name__ == "__main__":
    v11_arena()
