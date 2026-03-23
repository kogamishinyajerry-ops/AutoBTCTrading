"""
AutoBTCTrading V2 - Head-to-Head Comparison: PPO V1 vs V2
Runs both models on the same market data and generates a visual report.
"""
import os, time, json, ccxt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from backend.rl.env import AutoBTCTradingEnv

def run_model_episode(model, df, label):
    """Run a single model through the entire dataset and collect metrics."""
    env = AutoBTCTradingEnv(df, initial_balance=100000.0)
    # Force start at the beginning for fair comparison
    obs, _ = env.reset()
    env.current_step = env.lookback_window_size  # Deterministic start
    obs = env._next_observation()
    
    done = False
    history = []
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        ts = df['timestamp'].iloc[env.current_step - 1]
        history.append({
            'timestamp': int(ts),
            'time': pd.to_datetime(ts, unit='ms').strftime('%H:%M'),
            'net_worth': info['net_worth'],
            'position': info['position'],
            'pnl': info['step_pnl']
        })
    
    final_roi = (env.net_worth - 100000.0) / 100000.0 * 100
    print(f"  [{label}] Final: ${env.net_worth:,.2f} | ROI: {final_roi:+.2f}% | Steps: {len(history)}")
    return history, env.net_worth, final_roi

def main():
    print("===================================================================")
    print("   ⚔️ PPO V1 vs V2: Head-to-Head Arena Deathmatch ⚔️              ")
    print("===================================================================")
    
    v1_path = "d:/ydj/AutoBTCTrading/data/models/ppo_btc_v1.zip"
    v2_path = "d:/ydj/AutoBTCTrading/data/models/ppo_btc_v2.zip"
    
    if not os.path.exists(v1_path) or not os.path.exists(v2_path):
        print("❌ Both V1 and V2 models must exist. Aborting.")
        return
        
    model_v1 = PPO.load(v1_path)
    model_v2 = PPO.load(v2_path)
    
    print("⏳ Fetching real market data from Kraken...")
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
        print("❌ Could not fetch data. Aborting.")
        return
        
    df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    
    # Find most volatile 120-min window for the stress test
    best_vol, best_idx = 0, 200
    for i in range(200, len(df) - 120):
        w = df.iloc[i:i+120]
        spread = w['high'].max() - w['low'].min()
        if spread > best_vol:
            best_vol, best_idx = spread, i
            
    volatile_df = df.iloc[best_idx:best_idx+120].reset_index(drop=True)
    calm_df = df.iloc[:240].reset_index(drop=True)
    
    print(f"\n🌊 [Arena 1] HIGH VOLATILITY (${best_vol:.2f} swing, 120 candles)")
    h1_v1, nw1_v1, roi1_v1 = run_model_episode(model_v1, volatile_df, "PPO-V1")
    h1_v2, nw1_v2, roi1_v2 = run_model_episode(model_v2, volatile_df, "PPO-V2")
    
    print(f"\n🧊 [Arena 2] CALM MARKET (first 240 candles)")
    h2_v1, nw2_v1, roi2_v1 = run_model_episode(model_v1, calm_df, "PPO-V1")
    h2_v2, nw2_v2, roi2_v2 = run_model_episode(model_v2, calm_df, "PPO-V2")
    
    # Generate HTML comparison
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>PPO V1 vs V2 Arena</title>
<script src="https://unpkg.com/lightweight-charts/dist/lightweight-charts.standalone.production.js"></script>
<style>
body {{ font-family: 'Segoe UI', sans-serif; background: #0b0e14; color: #e2e8f0; margin: 0; padding: 20px; }}
h1 {{ text-align: center; font-size: 2.5rem; background: linear-gradient(45deg, #f59e0b, #ef4444, #8b5cf6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
.arena {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 30px; }}
.card {{ background: #1e222d; border-radius: 12px; padding: 20px; border-top: 3px solid #3b82f6; }}
.card.v2 {{ border-top-color: #8b5cf6; }}
.card h3 {{ margin-top: 0; color: #94a3b8; }}
.metric {{ font-size: 2rem; font-weight: bold; }}
.profit {{ color: #10b981; }}
.loss {{ color: #ef4444; }}
.chart-wrap {{ width: 100%; height: 300px; margin-top: 10px; }}
.section-title {{ font-size: 1.5rem; color: #f8fafc; margin: 30px 0 15px; border-left: 4px solid #8b5cf6; padding-left: 12px; }}
table {{ width: 100%; border-collapse: collapse; background: #1e222d; border-radius: 8px; overflow: hidden; margin-bottom: 20px; }}
th {{ background: #0f172a; color: #94a3b8; padding: 10px 15px; text-align: left; }}
td {{ padding: 10px 15px; border-bottom: 1px solid #334155; }}
</style>
</head>
<body>
<h1>⚔️ PPO V1 vs V2: Arena Deathmatch</h1>

<div class="section-title">🌊 Arena 1: High Volatility Window (${best_vol:.2f} swing)</div>
<div class="arena">
  <div class="card">
    <h3>PPO V1 (10K steps, basic reward)</h3>
    <div class="metric {'profit' if roi1_v1 >= 0 else 'loss'}">{roi1_v1:+.2f}%</div>
    <p>Final Capital: ${nw1_v1:,.2f}</p>
  </div>
  <div class="card v2">
    <h3>PPO V2 (100K steps, Sharpe-shaped reward)</h3>
    <div class="metric {'profit' if roi1_v2 >= 0 else 'loss'}">{roi1_v2:+.2f}%</div>
    <p>Final Capital: ${nw1_v2:,.2f}</p>
  </div>
</div>

<div class="section-title">🧊 Arena 2: Calm / Choppy Market (240 candles)</div>
<div class="arena">
  <div class="card">
    <h3>PPO V1 (10K steps, basic reward)</h3>
    <div class="metric {'profit' if roi2_v1 >= 0 else 'loss'}">{roi2_v1:+.2f}%</div>
    <p>Final Capital: ${nw2_v1:,.2f}</p>
  </div>
  <div class="card v2">
    <h3>PPO V2 (100K steps, Sharpe-shaped reward)</h3>
    <div class="metric {'profit' if roi2_v2 >= 0 else 'loss'}">{roi2_v2:+.2f}%</div>
    <p>Final Capital: ${nw2_v2:,.2f}</p>
  </div>
</div>

<div class="section-title">📊 Equity Curves (High Volatility Arena)</div>
<div id="chart1" style="width:100%;height:400px;background:#1e222d;border-radius:12px;overflow:hidden;"></div>

<script>
const v1Data = {json.dumps([{{'time': int(h['timestamp']/1000), 'value': h['net_worth']}} for h in h1_v1])};
const v2Data = {json.dumps([{{'time': int(h['timestamp']/1000), 'value': h['net_worth']}} for h in h1_v2])};

const chart = LightweightCharts.createChart(document.getElementById('chart1'), {{
  layout: {{ textColor: '#d1d4dc', background: {{ type: 'solid', color: '#1e222d' }} }},
  grid: {{ vertLines: {{ color: '#2B2B43' }}, horzLines: {{ color: '#2B2B43' }} }},
  timeScale: {{ timeVisible: true }},
  rightPriceScale: {{ borderColor: '#2B2B43' }}
}});

const v1Line = chart.addLineSeries({{ color: '#3b82f6', lineWidth: 2, title: 'V1' }});
const v2Line = chart.addLineSeries({{ color: '#8b5cf6', lineWidth: 2, title: 'V2' }});

// Deduplicate
function dedup(arr) {{
  const seen = new Set(); const out = [];
  for (const p of arr) {{ if (!seen.has(p.time)) {{ seen.add(p.time); out.push(p); }} }}
  return out;
}}
v1Line.setData(dedup(v1Data));
v2Line.setData(dedup(v2Data));
chart.timeScale().fitContent();
</script>
</body>
</html>"""
    
    out_path = 'd:/ydj/AutoBTCTrading/data/arena_v1_vs_v2.html'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"\n✨ Arena report generated: {out_path}")
    
    # Summary
    print("\n===================================================================")
    print("📊 FINAL SCOREBOARD")
    print(f"   High Vol: V1={roi1_v1:+.2f}%  vs  V2={roi1_v2:+.2f}%  {'V2 WINS' if roi1_v2 > roi1_v1 else 'V1 WINS'}")
    print(f"   Calm Mkt: V1={roi2_v1:+.2f}%  vs  V2={roi2_v2:+.2f}%  {'V2 WINS' if roi2_v2 > roi2_v1 else 'V1 WINS'}")
    print("===================================================================")

if __name__ == '__main__':
    main()
