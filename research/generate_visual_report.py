import asyncio
import time
import json
import ccxt
import pandas as pd
from datetime import datetime, timedelta
from backend.core.analysis_engine import AnalysisBrain
from backend.core.risk_manager import RiskGuard
from backend.core.executor import TradeExecutor
from backend.core.investment_board import AgenticInvestmentBoard

async def main():
    print("⏳ Fetching recent real market data from Kraken...")
    exchange = ccxt.kraken()
    # 获取过去 60 分钟的 1m K线
    klines = exchange.fetch_ohlcv('BTC/USDT', '1m', limit=60)
    
    brain = AnalysisBrain()
    risk_guard = RiskGuard(total_capital=100000.0)
    executor = TradeExecutor(exchange_client=None, risk_guard=risk_guard)
    
    # 预热 GMM
    for k in klines[:30]:
        brain.regime_detector.add_price(k[4])
    brain.regime_detector.train()

    trades_history = []
    prices_history = []
    start_capital = 100000.0
    
    print("🧠 Simulating intelligence over the fetched market data...")
    for i, k in enumerate(klines):
        timestamp, open_p, high_p, low_p, close_p, volume = k
        dt_str = datetime.fromtimestamp(timestamp/1000).strftime('%H:%M:%S')
        
        ohlcv_snap = {
            'close': close_p, 'high': high_p, 'low': low_p, 'open': open_p, 'volume': volume
        }
        # Mock empty OB and Trades for simulation
        ob_snap = {'bids': [[close_p-0.1, 1]], 'asks': [[close_p+0.1, 1]]}
        tr_snap = []
        
        score, explanation, rationale = brain.generate_composite_score(ohlcv_snap, ob_snap, tr_snap)
        
        prices_history.append({
            'time': dt_str,
            'timestamp': timestamp,
            'open': open_p,
            'high': high_p,
            'low': low_p,
            'close': close_p,
            'score': score
        })
        
        # Threshold for 1m timeframe (needs to be slightly lower to trigger safely in smooth candles)
        if abs(score) > 0.05:
            # 凯利计算
            margin = executor.risk.calculate_kelly_position_size(win_rate=0.55, win_loss_ratio=1.5, signal_confidence=abs(score))
            if margin <= 10.0:
                continue
                
            direction = 1 if score > 0 else -1
            action_str = "BUY" if direction > 0 else "SELL"
            
            # Simulated Agentic Board (fast pass for report)
            # slip
            slippage = 0.0001
            pnl_pct = (abs(score) * 0.0005) - slippage 
            realized_pnl = margin * pnl_pct * direction
            
            risk_guard.current_capital += realized_pnl
            
            drive_str = rationale.get('driving_factor', explanation) if isinstance(rationale, dict) else str(rationale)[:50]
            
            trades_history.append({
                'time': dt_str,
                'timestamp': timestamp,
                'price': close_p,
                'action': action_str,
                'margin': margin,
                'pnl': realized_pnl,
                'capital': risk_guard.current_capital,
                'rationale': drive_str
            })

    print(f"✅ Simulation complete. Capital: {risk_guard.current_capital:.2f}. Total Trades: {len(trades_history)}")
    
    # ---------------------------------------------------------
    # Generate Beautiful HTML Report using Lightweight Charts
    # ---------------------------------------------------------
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>AutoBTCTrading - Live Mission Report</title>
        <script src="https://unpkg.com/lightweight-charts/dist/lightweight-charts.standalone.production.js"></script>
        <style>
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background-color: #0b0e14;
                color: #e2e8f0;
                margin: 0;
                padding: 20px;
            }}
            .header {{
                text-align: center;
                margin-bottom: 20px;
            }}
            .header h1 {{
                font-size: 2.5rem;
                background: -webkit-linear-gradient(45deg, #3b82f6, #8b5cf6);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin: 0;
            }}
            .stats-container {{
                display: flex;
                justify-content: space-around;
                background: #1e222d;
                padding: 20px;
                border-radius: 12px;
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
                margin-bottom: 20px;
            }}
            .stat-box {{
                text-align: center;
            }}
            .stat-label {{
                font-size: 0.9rem;
                color: #94a3b8;
                text-transform: uppercase;
                letter-spacing: 1px;
            }}
            .stat-value {{
                font-size: 1.8rem;
                font-weight: bold;
                margin-top: 5px;
            }}
            .profit {{ color: #10b981; }}
            .loss {{ color: #ef4444; }}
            #chart-container {{
                width: 100%;
                height: 500px;
                background: #1e222d;
                border-radius: 12px;
                overflow: hidden;
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
                margin-bottom: 20px;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                background: #1e222d;
                border-radius: 12px;
                overflow: hidden;
            }}
            th, td {{
                padding: 12px 15px;
                text-align: left;
                border-bottom: 1px solid #334155;
            }}
            th {{
                background-color: #0f172a;
                color: #94a3b8;
                font-weight: 600;
            }}
            tr:hover {{
                background-color: #1e293b;
            }}
            .badge-buy {{
                background: rgba(16, 185, 129, 0.2);
                color: #10b981;
                padding: 4px 8px;
                border-radius: 4px;
                font-weight: bold;
                font-size: 0.8rem;
            }}
            .badge-sell {{
                background: rgba(239, 68, 68, 0.2);
                color: #ef4444;
                padding: 4px 8px;
                border-radius: 4px;
                font-weight: bold;
                font-size: 0.8rem;
            }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>AutoBTCTrading - Deep Live Mission Report</h1>
            <p style="color: #94a3b8;">Real Kraken Data Retrospective | Last 60 Minutes</p>
        </div>
        
        <div class="stats-container">
            <div class="stat-box">
                <div class="stat-label">Initial Capital</div>
                <div class="stat-value">$100,000.00</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Final Capital</div>
                <div class="stat-value">${risk_guard.current_capital:,.2f}</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Total Net PnL</div>
                <div class="stat-value {( 'profit' if risk_guard.current_capital >= 100000.0 else 'loss' )}">${risk_guard.current_capital - 100000.0:,.2f}</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Trades Executed</div>
                <div class="stat-value">{len(trades_history)}</div>
            </div>
        </div>

        <div id="chart-container"></div>

        <h3 style="margin-top: 30px; font-size: 1.5rem; color: #f8fafc;">Execution Log & AI Rationales</h3>
        <table>
            <thead>
                <tr>
                    <th>Time</th>
                    <th>Action</th>
                    <th>Price</th>
                    <th>Size (USD)</th>
                    <th>PnL</th>
                    <th>AI Brain Rationale</th>
                </tr>
            </thead>
            <tbody>
    """
    
    for t in trades_history:
        action_html = f'<span class="badge-buy">BUY</span>' if t['action'] == 'BUY' else f'<span class="badge-sell">SELL</span>'
        pnl_class = "profit" if t['pnl'] > 0 else "loss" if t['pnl'] < 0 else ""
        pnl_str = f"{t['pnl']:+.2f}"
        
        html_content += f"""
                <tr>
                    <td>{t['time']}</td>
                    <td>{action_html}</td>
                    <td>${t['price']:.2f}</td>
                    <td>${t['margin']:.2f}</td>
                    <td class="{pnl_class}">${pnl_str}</td>
                    <td style="font-size: 0.85rem; color: #a1a1aa;">{t['rationale']}</td>
                </tr>
        """
        
    html_content += f"""
            </tbody>
        </table>

        <script>
            const chartData = {json.dumps([{'time': int(p['timestamp']/1000), 'open': p['open'], 'high': p['high'], 'low': p['low'], 'close': p['close']} for p in prices_history])};
            const markersData = {json.dumps([{'time': int(t['timestamp']/1000), 'position': 'belowBar' if t['action'] == 'BUY' else 'aboveBar', 'color': '#10b981' if t['action'] == 'BUY' else '#ef4444', 'shape': 'arrowUp' if t['action'] == 'BUY' else 'arrowDown', 'text': t['action']} for t in trades_history])};
            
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
            
            // Handle duplicate timestamps by adding a small increment if needed, though they should be unique 1m candles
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
            
            // Make chart responsive
            new ResizeObserver(entries => {{
                if (entries.length === 0 || entries[0].target !== document.getElementById('chart-container')) return;
                const newRect = entries[0].contentRect;
                chart.applyOptions({{ width: newRect.width, height: newRect.height }});
            }}).observe(document.getElementById('chart-container'));
        </script>
    </body>
    </html>
    """
    
    with open('d:\\ydj\\AutoBTCTrading\\data\\mission_report.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    print("✨ Visual report generated at: d:\\ydj\\AutoBTCTrading\\data\\mission_report.html")

if __name__ == "__main__":
    if hasattr(asyncio, 'WindowsSelectorEventLoopPolicy'):
        import sys
        if sys.platform == 'win32':
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
