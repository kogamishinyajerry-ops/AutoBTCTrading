"""
AutoBTCTrading V2 - Nightly Evolution Scheduler
Orchestrates the automated self-improvement loop:
1. Fetch latest market data
2. Run Autopsy on latest model
3. Fine-tune the model on failure cases
4. Save the improved model as the new baseline

Can be triggered by Windows Task Scheduler or cron.
"""
import os
import sys
import json
import time
import logging
from datetime import datetime

# Setup logging
LOG_DIR = "d:/ydj/AutoBTCTrading/data/logs"
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, f"evolution_{datetime.now().strftime('%Y%m%d')}.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def find_latest_model(models_dir="d:/ydj/AutoBTCTrading/data/models"):
    """Find the most recent PPO model file."""
    if not os.path.exists(models_dir):
        return None
    
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.zip') and 'ppo_btc' in f]
    if not model_files:
        return None
    
    # Sort by modification time, newest first
    model_files.sort(key=lambda f: os.path.getmtime(os.path.join(models_dir, f)), reverse=True)
    return os.path.join(models_dir, model_files[0])

def run_evolution_cycle():
    """Execute one complete evolution cycle."""
    logger.info("=" * 60)
    logger.info("🧬 NIGHTLY EVOLUTION CYCLE STARTED")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # Step 1: Find latest model
    model_path = find_latest_model()
    if not model_path:
        logger.error("❌ No model found. Run initial training first.")
        return False
    logger.info(f"📦 Using model: {model_path}")
    
    # Step 2: Fetch fresh data
    logger.info("📡 Fetching fresh market data...")
    try:
        from backend.rl.data_fetcher import fetch_historical_data, save_to_parquet
        df = fetch_historical_data(days_back=1)
        if df is not None and len(df) > 100:
            save_to_parquet(df)
            logger.info(f"✅ Fetched {len(df)} candles")
        else:
            logger.warning("⚠️ Could not fetch fresh data, using cached")
            from backend.rl.data_fetcher import load_cached_data
            df = load_cached_data()
    except Exception as e:
        logger.error(f"❌ Data fetch failed: {e}")
        from backend.rl.data_fetcher import load_cached_data
        df = load_cached_data()
    
    if df is None or len(df) < 100:
        logger.error("❌ No data available. Aborting.")
        return False
    
    # Step 3: Run Autopsy
    logger.info("🔬 Running Autopsy...")
    try:
        from backend.rl.autopsy import NightlyAutopsyRunner
        autopsy = NightlyAutopsyRunner(model_path)
        report = autopsy.run_full_autopsy(df, fine_tune=True)
        
        logger.info(f"📊 Autopsy Results:")
        logger.info(f"   Total trades: {report['total_trades']}")
        logger.info(f"   Winners: {report['winning_trades']} | Losers: {report['losing_trades']}")
        logger.info(f"   Net PnL: ${report['total_pnl']:+.2f}")
        logger.info(f"   Corrections: {len(report['corrections'])}")
        
    except Exception as e:
        logger.error(f"❌ Autopsy failed: {e}")
        return False
    
    duration = time.time() - start_time
    logger.info(f"⏱️ Evolution cycle completed in {duration:.1f}s")
    logger.info("=" * 60)
    
    return True

def setup_windows_task_scheduler():
    """Print instructions for setting up Windows Task Scheduler."""
    script_path = os.path.abspath(__file__)
    python_path = sys.executable
    project_dir = "d:\\ydj\\AutoBTCTrading"
    
    # Generate the PowerShell command for Task Scheduler
    ps_script = f"""# AutoBTCTrading Nightly Evolution - Task Scheduler Setup
# Run this in an elevated PowerShell to create the scheduled task

$action = New-ScheduledTaskAction `
    -Execute "{python_path}" `
    -Argument "-m backend.rl.scheduler" `
    -WorkingDirectory "{project_dir}"

$trigger = New-ScheduledTaskTrigger -Daily -At "00:05"

$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -DontStopOnIdleEnd `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries

$env_vars = @{{
    PYTHONPATH = "{project_dir}"
}}

Register-ScheduledTask `
    -TaskName "AutoBTCTrading_NightlyEvolution" `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "Runs the AutoBTCTrading nightly self-improvement autopsy cycle" `
    -RunLevel Highest
"""
    
    ps_path = os.path.join(project_dir, "setup_scheduler.ps1")
    with open(ps_path, 'w', encoding='utf-8') as f:
        f.write(ps_script)
    
    logger.info(f"📋 PowerShell scheduler script generated: {ps_path}")
    logger.info("   Run it in an elevated PowerShell to install the nightly task.")
    return ps_path


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--setup':
        setup_windows_task_scheduler()
    else:
        run_evolution_cycle()
