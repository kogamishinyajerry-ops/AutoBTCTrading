"""
AutoBTCTrading V8 vs V10 - Head-to-Head Comparison
Runs both the V8 Alpha and V10 Transformer models on the same market data and generates a visual report.
"""
import os, time, json, sys
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rl.env_v8 import AutoBTCTradingEnvV8
from backend.rl.env_v10 import AutoBTCTradingEnvV10
from research.temporal_extractor_v9 import AttentionFeatureExtractorV9

def run_model_episode(model, env, df, label):
    """Run a single model through the entire dataset and collect metrics."""
    # Force start at the beginning for fair comparison
    obs, _ = env.reset()
    
    # Fast forward to common start
    warmup_steps = 100
    env.current_step = warmup_steps
    obs = env._next_observation()
    
    done = False
    history = []
    
    print(f"  [>] Simulating {label} (Obs shape: {obs.shape})...")
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        ts = df['timestamp'].iloc[env.current_step - 1]
        history.append({
            'timestamp': int(ts),
            'time': pd.to_datetime(ts, unit='ms').strftime('%H:%M:%S'),
            'net_worth': info['net_worth'],
            'position': env.position,
            'pnl': getattr(env, 'step_pnl', 0.0) # Might not be in info, safe fallback
        })
    
    final_roi = (env.net_worth - 100000.0) / 100000.0 * 100
    print(f"  [{label}] Final: ${env.net_worth:,.2f} | ROI: {final_roi:+.2f}% | Steps: {len(history)}")
    return history, env.net_worth, final_roi

def main():
    print("===================================================================")
    print("   ⚔️  PPO V8 Alpha vs V10 Transformer: Arena Deathmatch ⚔️        ")
    print("===================================================================")
    
    v8_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v8_alpha_final.zip"
    v10_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v10_transformer_production.zip"
    data_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
    
    if not os.path.exists(v8_path) or not os.path.exists(v10_path):
        print("❌ Both V8 and V10 models must exist. Aborting.")
        return
        
    if not os.path.exists(data_path):
        print("❌ Parquet dataset must exist. Aborting.")
        return
        
    print("⏳ Loading Models (Transformer compile may take a few seconds)...")
    # For V10, we don't strictly need to pass custom_objects if we load, 
    # but sometimes SB3 needs the class available in locals. We already imported AttentionFeatureExtractorV9.
    model_v8 = PPO.load(v8_path)
    model_v10 = PPO.load(v10_path)
    
    print("⏳ Loading Parquet Data Lake...")
    df = pd.read_parquet(data_path)
    
    # We will pick the last 1440 minutes (24 hours) for a realistic out-of-sample backtest comparison
    if len(df) > 2000:
        eval_df = df.iloc[-1440:].reset_index(drop=True)
    else:
        eval_df = df.copy()
        
    print(f"\n📊 [Arena 1] Out-Of-Sample 24-Hour Backtest ({len(eval_df)} candles)")
    
    env_v8 = AutoBTCTradingEnvV8(eval_df, initial_balance=100000.0)
    h_v8, nw_v8, roi_v8 = run_model_episode(model_v8, env_v8, eval_df, "V8-Alpha")
    
    env_v10 = AutoBTCTradingEnvV10(eval_df, initial_balance=100000.0, seq_len=30)
    h_v10, nw_v10, roi_v10 = run_model_episode(model_v10, env_v10, eval_df, "V10-Transformer")
    
    # Generate HTML comparison
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>PPO V8 vs V10 Arena</title>
<script src="https://unpkg.com/lightweight-charts/dist/lightweight-charts.standalone.production.js"></script>
<style>
body {{ font-family: 'Segoe UI', sans-serif; background: #0b0e14; color: #e2e8f0; margin: 0; padding: 20px; }}
h1 {{ text-align: center; font-size: 2.5rem; background: linear-gradient(45deg, #f59e0b, #3b82f6, #8b5cf6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
.arena {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 30px; }}
.card {{ background: #1e222d; border-radius: 12px; padding: 20px; border-top: 3px solid #3b82f6; }}
.card.v10 {{ border-top-color: #8b5cf6; }}
.card h3 {{ margin-top: 0; color: #94a3b8; }}
.metric {{ font-size: 2rem; font-weight: bold; }}
.profit {{ color: #10b981; }}
.loss {{ color: #ef4444; }}
.chart-wrap {{ width: 100%; height: 400px; margin-top: 10px; }}
.section-title {{ font-size: 1.5rem; color: #f8fafc; margin: 30px 0 15px; border-left: 4px solid #8b5cf6; padding-left: 12px; }}
</style>
</head>
<body>
<h1>⚔️ PPO V8 Alpha vs V10 Transformer: Arena Deathmatch</h1>

<div class="section-title">📊 Arena 1: Out-Of-Sample 24h Backtest</div>
<div class="arena">
  <div class="card">
    <h3>V8 Alpha (11-Dim Features, MLP)</h3>
    <div class="metric {'profit' if roi_v8 >= 0 else 'loss'}">{roi_v8:+.2f}%</div>
    <p>Final Capital: ${nw_v8:,.2f}</p>
  </div>
  <div class="card v10">
    <h3>V10 Transformer (Temporal Attention, 1M Steps)</h3>
    <div class="metric {'profit' if roi_v10 >= 0 else 'loss'}">{roi_v10:+.2f}%</div>
    <p>Final Capital: ${nw_v10:,.2f}</p>
  </div>
</div>

<div class="section-title">📈 Equity Curves (Net Worth over Time)</div>
<div id="chart1" class="chart-wrap"></div>

<script>
const v8Data = {json.dumps([{'time': int(h['timestamp']/1000), 'value': h['net_worth']} for h in h_v8])};
const v10Data = {json.dumps([{'time': int(h['timestamp']/1000), 'value': h['net_worth']} for h in h_v10])};

const chart = LightweightCharts.createChart(document.getElementById('chart1'), {{
  layout: {{ textColor: '#d1d4dc', background: {{ type: 'solid', color: '#1e222d' }} }},
  grid: {{ vertLines: {{ color: '#2B2B43' }}, horzLines: {{ color: '#2B2B43' }} }},
  timeScale: {{ timeVisible: true }},
  rightPriceScale: {{ borderColor: '#2B2B43' }}
}});

const v8Line = chart.addLineSeries({{ color: '#3b82f6', lineWidth: 2, title: 'V8 Alpha' }});
const v10Line = chart.addLineSeries({{ color: '#8b5cf6', lineWidth: 2, title: 'V10 Temporal' }});

// Deduplicate timestamp matches
function dedup(arr) {{
  const seen = new Set(); const out = [];
  for (const p of arr) {{ if (!seen.has(p.time)) {{ seen.add(p.time); out.push(p); }} }}
  return out;
}}
v8Line.setData(dedup(v8Data));
v10Line.setData(dedup(v10Data));
chart.timeScale().fitContent();
</script>
</body>
</html>"""
    
    out_path = 'd:/ydj/AutoBTCTrading/data/arena_v8_vs_v10.html'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"\n✨ Arena HTML Report generated: {out_path}")
    
    # Summary
    print("\n===================================================================")
    print("📊 FINAL OOS SCOREBOARD")
    print(f"   V8-Alpha : {roi_v8:+.2f}%  (${nw_v8:,.2f})")
    print(f"   V10-Trans: {roi_v10:+.2f}%  (${nw_v10:,.2f})")
    print(f"   -> WINNER: {'V10-Transformer 🏆' if nw_v10 > nw_v8 else 'V8-Alpha 🏆'}")
    print("===================================================================")

if __name__ == '__main__':
    main()
