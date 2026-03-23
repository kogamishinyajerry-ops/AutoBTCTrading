"""
AutoBTCTrading V6 - Ultimate Daemon
Unified always-on process with:
  - PPO V6 AI (284-dim full-spectrum observation)
  - Multi-Agent Debate (Macro/Risk/Sniper consensus)
  - Live Executor with iceberg detection & order splitting
  - Enhanced Sentiment (12-dim: Fear&Greed, News NLP, Reddit, Cross-Asset)
  - 10-minute self-evolution autopsy cycle
"""
import os, sys, time, json
import ccxt
import numpy as np
import pandas as pd
from datetime import datetime
from stable_baselines3 import PPO
from backend.rl.sentiment import SentimentFetcher
from backend.agents.debate_protocol import DebateProtocol
from backend.execution.live_executor import LiveExecutor, IcebergDetector

# ---------------------------------------------------------------------------
# Microstructure helpers
# ---------------------------------------------------------------------------
def compute_microstructure(df):
    df = df.copy()
    body = (df['close'] - df['open'])
    wick_range = (df['high'] - df['low']).replace(0, 1e-8)
    df['ob_imbalance'] = body / wick_range
    df['spread_proxy'] = wick_range / df['close']
    df['momentum'] = df['close'].pct_change().fillna(0)
    df['vwap'] = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum().replace(0, 1)
    df['vwap_dev'] = ((df['close'] - df['vwap']) / df['vwap'].replace(0, 1)).clip(-0.1, 0.1).fillna(0)
    return df

def build_observation(df, position, initial_balance, net_worth, lookback=30, sentiment_vec=None):
    if sentiment_vec is None:
        sentiment_vec = np.zeros(12, dtype=np.float32)
    frame = df.iloc[-lookback:].copy()
    base_price = frame['close'].iloc[0]
    norm = frame[['open', 'high', 'low', 'close', 'volume']].copy()
    for c in ['open', 'high', 'low', 'close']:
        norm[c] = (norm[c] - base_price) / base_price
    vm = norm['volume'].mean()
    if vm > 0:
        norm['volume'] = norm['volume'] / vm
    ohlcv = norm.values.flatten()
    micro = frame[['ob_imbalance', 'spread_proxy', 'momentum', 'vwap_dev']].fillna(0).values.flatten()
    acct = np.array([position, (net_worth / initial_balance) - 1.0], dtype=np.float32)
    return np.concatenate([ohlcv, micro, sentiment_vec, acct]).astype(np.float32).reshape(1, -1)

# ---------------------------------------------------------------------------
# Model management
# ---------------------------------------------------------------------------
MODELS_DIR = "d:/ydj/AutoBTCTrading/data/models"
LOG_DIR = "d:/ydj/AutoBTCTrading/data/daemon_logs"
os.makedirs(LOG_DIR, exist_ok=True)

def find_latest_model():
    files = [f for f in os.listdir(MODELS_DIR) if f.endswith('.zip') and 'ppo_btc' in f]
    if not files:
        return None
    files.sort(key=lambda f: os.path.getmtime(os.path.join(MODELS_DIR, f)), reverse=True)
    return os.path.join(MODELS_DIR, files[0])

def load_model(path):
    print(f"[DAEMON] Loading model: {os.path.basename(path)}")
    return PPO.load(path)

# ---------------------------------------------------------------------------
# Autopsy (inline)
# ---------------------------------------------------------------------------
def run_hourly_autopsy(model_path, exchange):
    print("\n" + "=" * 60)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] AUTOPSY TRIGGERED")
    print("=" * 60)
    try:
        klines = exchange.fetch_ohlcv('BTC/USDT', '1m', limit=720)
        df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    except Exception as e:
        print(f"[AUTOPSY] Data fetch failed: {e}")
        return model_path

    from backend.rl.autopsy import NightlyAutopsyRunner
    try:
        autopsy = NightlyAutopsyRunner(model_path)
        report = autopsy.run_full_autopsy(df, fine_tune=True)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        rpath = os.path.join(LOG_DIR, f"hourly_{ts}.json")
        with open(rpath, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        print(f"[AUTOPSY] Trades: {report['total_trades']} | "
              f"W: {report['winning_trades']} L: {report['losing_trades']} | "
              f"PnL: ${report['total_pnl']:+.2f}")
    except Exception as e:
        print(f"[AUTOPSY] Error: {e}. Model unchanged.")
        return model_path
    return find_latest_model() or model_path

# ---------------------------------------------------------------------------
# Main Daemon Loop
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  AutoBTCTrading V6 ULTIMATE DAEMON")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("  Mode: Paper Trading + Multi-Agent Debate + Self-Evolution")
    print("=" * 60)

    model_path = find_latest_model()
    if not model_path:
        print("[FATAL] No model found!")
        return

    model = load_model(model_path)
    exchange = ccxt.kraken({'enableRateLimit': True})

    # V6: Enhanced modules
    sent_fetcher = SentimentFetcher()
    debate = DebateProtocol()
    executor = LiveExecutor(mode='paper')
    iceberg = IcebergDetector()

    try:
        sentiment_vec = sent_fetcher.fetch_all()
        print(f"[DAEMON] Sentiment: F&G={sentiment_vec[0]*100:.0f}, "
              f"News={sentiment_vec[1]:+.3f}, Reddit={sentiment_vec[6]:+.3f}, "
              f"ETH.corr={sentiment_vec[8]:+.3f}, SOL.corr={sentiment_vec[9]:+.3f}")
    except Exception:
        sentiment_vec = np.zeros(12, dtype=np.float32)
        print("[DAEMON] Sentiment: defaults")

    INITIAL = 100000.0
    net_worth = INITIAL
    position = 0.0
    COMMISSION = 0.0002
    SLIPPAGE = 0.0001

    last_candle_ms = 0
    last_autopsy_time = time.time()
    AUTOPSY_INTERVAL = 600
    trade_count = 0
    log_file = os.path.join(LOG_DIR, f"trades_{datetime.now().strftime('%Y%m%d')}.jsonl")

    print(f"[DAEMON] Capital: ${INITIAL:,.2f}")
    print(f"[DAEMON] Model: {os.path.basename(model_path)}")
    print(f"[DAEMON] Autopsy every {AUTOPSY_INTERVAL}s")
    print("[DAEMON] Running forever. Ctrl+C to stop.\n")

    while True:
        try:
            now = datetime.now()

            # ── Autopsy Check ─────────────────────────────────────
            elapsed = time.time() - last_autopsy_time
            if elapsed >= AUTOPSY_INTERVAL:
                roi = (net_worth - INITIAL) / INITIAL * 100
                print(f"\n[{now.strftime('%H:%M')}] PRE-AUTOPSY: "
                      f"${net_worth:,.2f} ROI={roi:+.3f}% Trades={trade_count}")

                new_mp = run_hourly_autopsy(model_path, exchange)
                if new_mp != model_path:
                    model_path = new_mp
                    model = load_model(model_path)
                    print(f"[DAEMON] Brain upgraded: {os.path.basename(model_path)}")

                # Refresh sentiment
                try:
                    sentiment_vec = sent_fetcher.fetch_all()
                    print(f"[DAEMON] Sentiment refreshed: F&G={sentiment_vec[0]*100:.0f}, "
                          f"News={sentiment_vec[1]:+.3f}, Reddit={sentiment_vec[6]:+.3f}")
                except Exception:
                    pass

                last_autopsy_time = time.time()
                print(f"[DAEMON] Next autopsy ~{datetime.fromtimestamp(last_autopsy_time + AUTOPSY_INTERVAL).strftime('%H:%M')}")
                print("[DAEMON] Resuming...\n")
                continue

            # ── Wait for minute boundary ──────────────────────────
            if now.second != 5:
                time.sleep(1)
                continue

            # ── Fetch Data ────────────────────────────────────────
            klines = exchange.fetch_ohlcv('BTC/USDT', '1m', limit=100)
            df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

            latest_ms = df['timestamp'].iloc[-1]
            if latest_ms == last_candle_ms:
                time.sleep(10)
                continue
            last_candle_ms = latest_ms
            latest_close = df['close'].iloc[-1]

            # Unrealized PnL
            if trade_count > 0 and position != 0.0:
                prev_close = df['close'].iloc[-2]
                pct = (latest_close - prev_close) / prev_close
                net_worth += position * net_worth * pct

            # ── Multi-Agent Debate ────────────────────────────────
            roi = (net_worth - INITIAL) / INITIAL * 100
            market_state = {
                'ohlcv_1m': df,
                'sentiment': sentiment_vec,
                'roi': roi,
                'position': position,
            }
            debate_result = debate.run_debate(market_state)

            # ── AI Decision (PPO + Debate Fusion) ─────────────────
            df_m = compute_microstructure(df)
            obs = build_observation(df_m, position, INITIAL, net_worth, sentiment_vec=sentiment_vec)
            action, _ = model.predict(obs, deterministic=True)
            ppo_target = float(action[0][0])

            # Fuse PPO signal with debate consensus
            debate_conv = debate_result['consensus_conviction']
            debate_conf = debate_result['consensus_confidence']

            # Risk Manager veto overrides AI
            if debate_result['veto_active']:
                target = position * 0.3  # Force 70% position reduction
            else:
                # Weighted fusion: 70% PPO + 30% debate
                target = ppo_target * 0.7 + debate_conv * 0.3

            target = np.clip(target, -1.0, 1.0)

            # Jitter filter
            if abs(target - position) < 0.05:
                target = position

            pos_change = target - position
            fee = 0.0

            if pos_change != 0.0:
                fee = abs(pos_change) * net_worth * (COMMISSION + SLIPPAGE)
                net_worth -= fee
                position = target
                trade_count += 1
                direction = "LONG" if pos_change > 0 else "SHORT"
            else:
                direction = "HOLD"

            roi = (net_worth - INITIAL) / INITIAL * 100
            mins_to = max(0, int((AUTOPSY_INTERVAL - (time.time() - last_autopsy_time)) / 60))

            bar_n = int(abs(position) * 20)
            bar_ch = "+" if position > 0 else "-"
            bar = bar_ch * bar_n + "." * (20 - bar_n)

            # Debate summary (compact)
            d_sig = debate_result['consensus_signal'][:5]
            d_conv = debate_result['consensus_conviction']

            print(f"[{now.strftime('%H:%M')}] BTC ${latest_close:,.2f} | "
                  f"{direction:5s} pos=[{bar}]{position*100:+5.1f}% | "
                  f"${net_worth:,.2f} ({roi:+.3f}%) | "
                  f"debate:{d_sig}({d_conv:+.2f}) | "
                  f"fee ${fee:.2f} | autopsy {mins_to}m")

            # Log trade
            with open(log_file, 'a') as f:
                f.write(json.dumps({
                    't': now.isoformat(), 'btc': latest_close,
                    'dir': direction, 'pos': round(position, 4),
                    'nw': round(net_worth, 2), 'roi': round(roi, 4),
                    'fee': round(fee, 2),
                    'debate': d_sig, 'debate_conv': round(d_conv, 3)
                }) + "\n")

            time.sleep(30)

        except KeyboardInterrupt:
            roi = (net_worth - INITIAL) / INITIAL * 100
            print(f"\n[DAEMON] Shutdown. Final: ${net_worth:,.2f} ROI={roi:+.3f}% Trades={trade_count}")
            break
        except Exception as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] ERROR: {e}")
            time.sleep(10)

if __name__ == '__main__':
    main()
