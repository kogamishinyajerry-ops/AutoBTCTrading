"""
AutoBTCTrading - The Infinite RL Flywheel Orchestrator
Master Pipeline Script (Intended for Daily Cron Execution)

Flow:
1. Update Data Lake (latest 24h market state)
2. Fine-tune current Champion to produce Challenger
3. Arena Deathmatch (Challenger vs Champion)
4. Promote Challenger if victorious
"""
import sys
import os
import subprocess
import time
from datetime import datetime

def run_script(script_path, name):
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 🟢 STARTING PIPELINE STAGE: {name}")
    print(f"Executing: {script_path}")
    
    start_t = time.time()
    result = subprocess.run([sys.executable, script_path], capture_output=False)
    elapsed = time.time() - start_t
    
    if result.returncode != 0:
        print(f"❌ PIPELINE FAILURE AT STAGE: {name} (Error Code: {result.returncode})")
        return False
        
    print(f"✅ STAGE '{name}' COMPLETED IN {elapsed:.1f}s")
    return True

def main():
    print("==================================================================")
    print(" 🎡 AUTOBTCTRADING: THE INFINITE RL FLYWHEEL ORCHESTRATOR 🎡      ")
    print("==================================================================")
    
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    STAGE_1_DATA = os.path.join(ROOT_DIR, "data_mining", "daily_cron_updater.py")
    STAGE_2_TUNE = os.path.join(ROOT_DIR, "..", "research", "daily_finetune_v10.py")
    STAGE_3_EVAL = os.path.join(ROOT_DIR, "..", "research", "auto_arena.py")
    
    # Optional Stage 0: Kill active traders before updating weights? (Handled externally or by Docker)
    
    # STAGE 1
    if not run_script(STAGE_1_DATA, "1. Daily Data Lake Synchronization"):
        sys.exit(1)
        
    # STAGE 2
    if not run_script(STAGE_2_TUNE, "2. Nightly V10 Champion Fine-Tuning"):
        sys.exit(1)
        
    # STAGE 3
    if not run_script(STAGE_3_EVAL, "3. Automated Arena Deathmatch (Champion vs Challenger)"):
        sys.exit(1)
        
    print("\n==================================================================")
    print(" 🎉 MLOps PIPELINE COMPLETED SUCCESSFULLY FOR TODAY 🎉           ")
    print(f" 🎉 Local Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} 🎉")
    print("==================================================================")

if __name__ == "__main__":
    main()
