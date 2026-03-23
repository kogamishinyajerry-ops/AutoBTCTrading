"""
AutoBTCTrading - High Volatility Simulator (V10 Edition)
Finds the most volatile 60-minute window in the last 12 hours of real Kraken data
and unleashes the V10 production model to see how it handles extreme market swings.
"""
import os
import sys
import json
import ccxt
import time
import pandas as pd
from datetime import datetime
from stable_baselines3 import PPO

# Add project root to path
import pathlib
ROOT_DIR = pathlib.Path(__file__).parent.parent.resolve()
sys.path.append(str(ROOT_DIR))

from backend.rl.env_v10 import AutoBTCTradingEnvV10
from research.temporal_extractor_v9 import AttentionFeatureExtractorV9

def simulate_high_volatility():
    print("===================================================================")
    print(" 🌪️  V10 TRANSFORMER: HIGH VOLATILITY STRESS TEST 🌪️               ")
    print("===================================================================")
    
    model_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v10_transformer_production.zip"
    if not os.path.exists(model_path):
        print(f"❌ Error: V10 Champion model not found at {model_path}")
        return
        
    print("⏳ [1/4] Loading V10 Neural Network Weights...")
    model = PPO.load(model_path)
    
    print("⏳ [2/4] Fetching a large chunk of REAL recent history from Kraken (last ~12 hours)...")
    exchange = ccxt.kraken()
    try:
        klines = exchange.fetch_ohlcv('BTC/USDT', '1m', limit=720)
    except Exception as e:
        print(f"❌ Error fetching data: {e}")
        return

    print(f"✅ Fetched {len(klines)} actual 1-minute candles.")
    df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    
    print("🌪️ [3/4] Scanning for the most violently volatile 60-minute REAL market window...")
    max_volatility = 0
    best_window_start = 200
    
    for i in range(200, len(df) - 60):
        window = df.iloc[i:i+60]
        window_spread = window['high'].max() - window['low'].min()
        
        if window_spread > max_volatility:
            max_volatility = window_spread
            best_window_start = i
            
    best_window_end = best_window_start + 60
    volatile_df = df.iloc[best_window_start:best_window_end]
    
    start_dt_str = datetime.fromtimestamp(volatile_df['timestamp'].iloc[0]/1000).strftime('%Y-%m-%d %H:%M:%S')
    end_dt_str = datetime.fromtimestamp(volatile_df['timestamp'].iloc[-1]/1000).strftime('%Y-%m-%d %H:%M:%S')
    
    print(f"🎯 Target Acquired! Found a 60-min window with a massive ${max_volatility:.2f} price swing!")
    print(f"   Timeframe: {start_dt_str} to {end_dt_str}")

    print("⚔️ [4/4] Engaging V10 Trading Engine on this extreme volatility slice...")
    
    # We load the entire dataframe to allow the environment to calculate rolling features natively
    env = AutoBTCTradingEnvV10(df, initial_balance=100000.0, seq_len=30)
    obs, _ = env.reset()
    
    # Fast forward the environment to exactly the start of our volatile window
    env.current_step = best_window_start
    obs = env._next_observation()
    
    trades_history = []
    prices_history = []
    
    print(f"\n   [================= COMBAT LOG =================]")
    
    # Step through the 60 minute window
    for step_idx in range(60):
        current_idx = best_window_start + step_idx
        row = df.iloc[current_idx]
        dt_str = datetime.fromtimestamp(row['timestamp']/1000).strftime('%H:%M:%S')
        
        # Predict action
        action, _ = model.predict(obs, deterministic=True)
        # Execute action
        obs, reward, terminated, truncated, info = env.step(action)
        
        prices_history.append({
            'time': dt_str,
            'timestamp': row['timestamp'],
            'open': row['open'],
            'high': row['high'],
            'low': row['low'],
            'close': row['close']
        })
        
        # If a trade was executed (position changed) or we hold a position
        if env.steps_since_last_trade == 0 and env.position != 0:
            direction = "BUY (LONG)" if env.position > 0 else "SELL (SHORT)"
            # Retrieve the step PnL from the env if available, otherwise estimate
            step_pnl = getattr(env, 'step_pnl', 0.0)
            
            # The action array value acts as a proxy for confidence/weight in this strategy
            confidence = float(action.item()) if hasattr(action, 'item') else float(action)
            
            trades_history.append({
                'time': dt_str,
                'timestamp': row['timestamp'],
                'price': row['close'],
                'action': direction,
                'margin': abs(env.position) * env.net_worth,
                'pnl': step_pnl,
                'capital': env.net_worth,
                'rationale': f"V10 Temporal Attention Shift (Conf: {confidence:+.2f})",
                'score': confidence
            })
            
            pnl_color = "🟩" if step_pnl >= 0 else "🟥"
            print(f"   [{dt_str}] ⚡ {direction:12} | Price: ${row['close']:,.2f} | Pos: {env.position*100:+.1f}% | PnL: {pnl_color} ${step_pnl:+.2f}")
            
    net_profit = env.net_worth - 100000.0
    roi = (net_profit / 100000.0) * 100
    
    print("\n===================================================================")
    print(f"✅ HIGH VOLATILITY SIMULATION COMPLETE!")
    print(f"   Max 60min Swing: ${max_volatility:.2f}")
    print(f"   Final Capital:   ${env.net_worth:,.2f}")
    print(f"   Total Net PnL:   ${net_profit:+.2f} ({roi:+.2f}%)")
    print(f"   Decisive Strikes:{len(trades_history)}")
    print("===================================================================")
    
    # Generate HTML Report
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Trial By Fire - High Volatility Replay</title>
        <script src="https://unpkg.com/lightweight-charts/dist/lightweight-charts.standalone.production.js"></script>
        <style>
            body {{ font-family: 'Segoe UI', sans-serif; background-color: #0b0e14; color: #e2e8f0; margin: 0; padding: 20px; }}
            .header {{ text-align: center; margin-bottom: 20px; }}
            .header h1 {{ font-size: 2.5rem; background: -webkit-linear-gradient(45deg, #8b5cf6, #3b82f6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0; }}
            .stats-container {{ display: flex; justify-content: space-around; background: #1e222d; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3); margin-bottom: 20px; border-top: 2px solid #8b5cf6; }}
            .stat-box {{ text-align: center; }}
            .stat-label {{ font-size: 0.9rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; }}
            .stat-value {{ font-size: 1.8rem; font-weight: bold; margin-top: 5px; }}
            .profit {{ color: #10b981; }}
            .loss {{ color: #ef4444; }}
            #chart-container {{ width: 100%; height: 500px; background: #1e222d; border-radius: 12px; overflow: hidden; box-shadow: 0 0 20px rgba(139, 92, 246, 0.1); margin-bottom: 20px; }}
            table {{ width: 100%; border-collapse: collapse; background: #1e222d; border-radius: 12px; overflow: hidden; }}
            th, td {{ padding: 12px 15px; text-align: left; border-bottom: 1px solid #334155; }}
            th {{ background-color: #0f172a; color: #94a3b8; font-weight: 600; }}
            tr:hover {{ background-color: #1e293b; }}
            .badge-buy {{ background: rgba(16, 185, 129, 0.2); color: #10b981; padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 0.8rem; }}
            .badge-sell {{ background: rgba(239, 68, 68, 0.2); color: #ef4444; padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 0.8rem; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>TRIAL BY FIRE: V10 Transformer vs Volatility</h1>
            <p style="color: #94a3b8;">Isolated Real Data: {start_dt_str} to {end_dt_str} | Max Spread: ${max_volatility:.2f}</p>
        </div>
        
        <div class="stats-container">
            <div class="stat-box">
                <div class="stat-label">Initial Capital</div>
                <div class="stat-value">$100,000.00</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Final Capital</div>
                <div class="stat-value">${env.net_worth:,.2f}</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Total Net PnL</div>
                <div class="stat-value {( 'profit' if net_profit >= 0 else 'loss' )}">${net_profit:,.2f}</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Precision Strikes</div>
                <div class="stat-value">{len(trades_history)}</div>
            </div>
        </div>

        <div id="chart-container"></div>

        <h3 style="margin-top: 30px; font-size: 1.5rem; color: #f8fafc;">Combat Log & AI Rationales</h3>
        <table>
            <thead>
                <tr>
                    <th>Time</th>
                    <th>Direction</th>
                    <th>Price</th>
                    <th>Exposure (Leveraged)</th>
                    <th>Realized PnL</th>
                    <th>AI Confidence</th>
                    <th>Driving Factor</th>
                </tr>
            </thead>
            <tbody>
    """
    
    for t in trades_history:
        action_html = f'<span class="badge-buy">BUY (LONG)</span>' if 'BUY' in t['action'] else f'<span class="badge-sell">SELL (SHORT)</span>'
        pnl_class = "profit" if t['pnl'] > 0 else "loss" if t['pnl'] < 0 else ""
        pnl_str = f"{t['pnl']:+.2f}"
        
        html_content += f"""
                <tr>
                    <td>{t['time']}</td>
                    <td>{action_html}</td>
                    <td>${t['price']:.2f}</td>
                    <td>${t['margin']:.2f}</td>
                    <td class="{pnl_class}">${pnl_str}</td>
                    <td style="color: #60a5fa; font-weight: bold;">{t['score']:+.2f}</td>
                    <td style="font-size: 0.85rem; color: #a1a1aa;">{t['rationale']}</td>
                </tr>
        """
        
    html_content += f"""
            </tbody>
        </table>

        <script>
            const chartData = {json.dumps([{'time': int(p['timestamp']/1000), 'open': p['open'], 'high': p['high'], 'low': p['low'], 'close': p['close']} for p in prices_history])};
            const markersData = {json.dumps([{'time': int(t['timestamp']/1000), 'position': 'belowBar' if 'BUY' in t['action'] else 'aboveBar', 'color': '#10b981' if 'BUY' in t['action'] else '#ef4444', 'shape': 'arrowUp' if 'BUY' in t['action'] else 'arrowDown', 'text': t['action']} for t in trades_history])};
            
            const chartOptions = {{ 
                layout: {{ textColor: '#d1d4dc', background: {{ type: 'solid', color: '#1e222d' }} }},
                grid: {{ vertLines: {{ color: '#2B2B43' }}, horzLines: {{ color: '#2B2B43' }} }},
                crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
                rightPriceScale: {{ borderColor: '#2B2B43' }},
                timeScale: {{ borderColor: '#2B2B43', timeVisible: true, secondsVisible: false }}
            }};

            const chart = LightweightCharts.createChart(document.getElementById('chart-container'), chartOptions);
            const candleSeries = chart.addCandlestickSeries({{
                upColor: '#10b981', downColor: '#ef4444', borderDownColor: '#ef4444', borderUpColor: '#10b981', wickDownColor: '#ef4444', wickUpColor: '#10b981'
            }});
            
            // Remove duplicates
            const uniqueData = [];
            const times = new Set();
            for (let point of chartData) {{
                if (!times.has(point.time)) {{
                    uniqueData.push(point);
                    times.add(point.time);
                }}
            }}
            candleSeries.setData(uniqueData);
            candleSeries.setMarkers(markersData);
            chart.timeScale().fitContent();
            
            new ResizeObserver(entries => {{
                if (entries.length === 0 || entries[0].target !== document.getElementById('chart-container')) return;
                const newRect = entries[0].contentRect;
                chart.applyOptions({{ width: newRect.width, height: newRect.height }});
            }}).observe(document.getElementById('chart-container'));
        </script>
    </body>
    </html>
    """
    
    out_path = os.path.join(ROOT_DIR, 'data', 'high_volatility_report.html')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    print(f"✨ High Volatility V10 visual report generated at: {out_path}")

if __name__ == "__main__":
    simulate_high_volatility()
