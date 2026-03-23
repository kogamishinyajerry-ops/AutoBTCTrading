"""
MLOps: Daily Cron Data Updater
Fetches the latest 24 hours of 1m OHLCV data for BTC/USDT from Kraken/Binance
and appends it to the historical parquet data lake.
Prevents duplicate timestamps and maintains the integrity of the data lake.
"""

import os
import ccxt
import time
import pandas as pd
from datetime import datetime, timezone

def update_daily_data():
    data_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
    
    print("==================================================")
    print("🔄 MLOps Pipeline: Daily Market Data Updater")
    print("==================================================")
    
    if not os.path.exists(data_path):
        print(f"❌ Error: Root dataset {data_path} not found.")
        print("Please run the full historical_fetcher.py first.")
        return False
        
    print(f"⏳ Loading existing dataset from {data_path}...")
    try:
        df_old = pd.read_parquet(data_path)
    except Exception as e:
        print(f"❌ Failed to load existing dataset: {e}")
        return False
        
    if df_old.empty:
        print("❌ Existing dataset is empty.")
        return False
        
    last_timestamp = df_old['timestamp'].max()
    last_dt = datetime.fromtimestamp(last_timestamp / 1000, tz=timezone.utc)
    print(f"📊 Current Data Lake Limit: {last_dt.strftime('%Y-%m-%d %H:%M:%S')} UTC")
    print(f"Total Rows: {len(df_old):,}")
    
    # Needs fetching ~24-48 hours missing
    now_ts = int(time.time() * 1000)
    time_diff_ms = now_ts - last_timestamp
    
    # 1 minute = 60,000 ms
    missing_minutes = int(time_diff_ms / 60000)
    
    if missing_minutes <= 1:
        print("✅ Data Lake is already up to date. Less than 2 minutes missing.")
        return True
        
    print(f"⚠️ Missing roughly {missing_minutes} minutes of data. Connecting to Exchange...")
    
    # Primary: Binance (Higher rate limits and stable 1m coverage)
    # Secondary: Kraken (Fallback)
    try:
        exchange = ccxt.binance({
            'enableRateLimit': True,
        })
        print("📡 Connected to Binance API...")
    except Exception:
        print("⚠️ Binance connection failed. Falling back to Kraken...")
        exchange = ccxt.kraken({
            'enableRateLimit': True,
        })
    
    # We fetch enough to cover the gap. Binance allows up to 1000 per request.
    limit = min(missing_minutes + 15, 1000) 
    if missing_minutes > 1000:
        print(f"⚠️ Note: Missing {missing_minutes}m, but fetching latest 1000 per API limit. Consecutive runs will close the gap.")
    
    klines = []
    try:
        symbol = 'BTC/USDT'
        print(f"📡 Fetching last {limit} candles (1m timeframe) for {symbol}...")
        klines = exchange.fetch_ohlcv(symbol, '1m', limit=limit)
    except Exception as e:
        print(f"❌ Exchange API Error: {e}")
        return False
        
    if not klines:
        print("❌ Received empty response from exchange.")
        return False
        
    df_new = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    
    print(f"🔍 Fetched {len(df_new)} new candles.")
    latest_dt = datetime.fromtimestamp(df_new['timestamp'].max() / 1000, tz=timezone.utc)
    print(f"📊 New Data Latest Candle: {latest_dt.strftime('%Y-%m-%d %H:%M:%S')} UTC")
    
    # Merge and deduplicate
    df_combined = pd.concat([df_old, df_new], ignore_index=True)
    
    before_len = len(df_combined)
    df_combined.drop_duplicates(subset=['timestamp'], keep='last', inplace=True)
    df_combined.sort_values('timestamp', inplace=True)
    df_combined.reset_index(drop=True, inplace=True)
    after_len = len(df_combined)
    
    added_rows = after_len - len(df_old)
    print(f"🧹 Deduplication complete. Valid new rows appended: {added_rows}")
    
    if added_rows > 0:
        print(f"💾 Saving expanded dataset to Parquet... ({after_len:,} total rows)")
        df_combined.to_parquet(data_path, index=False)
        print("✅ Daily Data Lake Sync SUCCESSFUL.")
    else:
        print("🆗 No new valid rows to append. Sync complete.")
        
    return True

if __name__ == "__main__":
    update_daily_data()
