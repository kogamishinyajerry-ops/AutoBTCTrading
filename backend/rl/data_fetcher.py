"""
AutoBTCTrading V2 - Historical Data Fetcher
Paginated downloader that accumulates days/weeks of BTC/USDT 1m candles
from Kraken and caches them locally as Parquet for unlimited RL training.
"""
import os
import time
import ccxt
import pandas as pd
from datetime import datetime, timedelta

CACHE_DIR = "d:/ydj/AutoBTCTrading/data/historical"

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def fetch_historical_data(symbol='BTC/USDT', timeframe='1m', days_back=7):
    """
    Fetch `days_back` days of 1-minute OHLCV data from Kraken.
    Kraken allows max 720 candles per request -> we paginate backwards.
    """
    exchange = ccxt.kraken()
    
    candles_per_request = 720
    total_minutes = days_back * 24 * 60
    total_requests = (total_minutes // candles_per_request) + 1
    
    print(f"📡 Fetching {days_back} days of {symbol} {timeframe} data from Kraken...")
    print(f"   Estimated {total_requests} API calls needed ({total_minutes} candles)")
    
    # Start from `days_back` ago and move forward
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - (days_back * 24 * 60 * 60 * 1000)
    
    all_candles = []
    current_since = start_ms
    request_count = 0
    
    while current_since < now_ms:
        request_count += 1
        try:
            candles = exchange.fetch_ohlcv(
                symbol, timeframe, 
                since=current_since, 
                limit=candles_per_request
            )
            
            if not candles:
                print(f"  ⚠️ No data returned at batch {request_count}. Stopping.")
                break
                
            all_candles.extend(candles)
            
            # Move forward past the last candle we received
            last_ts = candles[-1][0]
            current_since = last_ts + (60 * 1000)  # +1 minute
            
            fetched_dt = datetime.fromtimestamp(candles[0][0]/1000).strftime('%m-%d %H:%M')
            to_dt = datetime.fromtimestamp(candles[-1][0]/1000).strftime('%m-%d %H:%M')
            
            if request_count % 5 == 0 or request_count <= 3:
                print(f"  📦 Batch {request_count}: {fetched_dt} → {to_dt} | Total: {len(all_candles)} candles")
            
            # Respect rate limits (Kraken allows ~1 req/sec for public endpoints)
            time.sleep(1.5)
            
        except Exception as e:
            print(f"  ❌ Batch {request_count} failed: {e}. Retrying in 5s...")
            time.sleep(5)
            continue
    
    if not all_candles:
        print("❌ No data fetched at all.")
        return None
        
    # Build DataFrame and deduplicate
    df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df = df.drop_duplicates(subset='timestamp').sort_values('timestamp').reset_index(drop=True)
    
    start_str = datetime.fromtimestamp(df['timestamp'].iloc[0]/1000).strftime('%Y-%m-%d %H:%M')
    end_str = datetime.fromtimestamp(df['timestamp'].iloc[-1]/1000).strftime('%Y-%m-%d %H:%M')
    
    print(f"\n✅ Fetched {len(df)} unique candles")
    print(f"   Range: {start_str} → {end_str}")
    print(f"   Duration: {len(df)/60:.1f} hours ({len(df)/1440:.1f} days)")
    
    return df

def save_to_parquet(df: pd.DataFrame, symbol='BTC_USDT', timeframe='1m'):
    """Save DataFrame to a Parquet file for fast offline loading."""
    ensure_dir(CACHE_DIR)
    
    start_date = datetime.fromtimestamp(df['timestamp'].iloc[0]/1000).strftime('%Y%m%d')
    end_date = datetime.fromtimestamp(df['timestamp'].iloc[-1]/1000).strftime('%Y%m%d')
    
    filename = f"{symbol}_{timeframe}_{start_date}_{end_date}.parquet"
    filepath = os.path.join(CACHE_DIR, filename)
    
    df.to_parquet(filepath, index=False)
    file_size = os.path.getsize(filepath) / 1024
    print(f"💾 Saved to: {filepath} ({file_size:.1f} KB)")
    
    return filepath

def load_cached_data(pattern='BTC_USDT_1m'):
    """Load the most recent cached Parquet file."""
    ensure_dir(CACHE_DIR)
    
    files = [f for f in os.listdir(CACHE_DIR) if f.startswith(pattern) and f.endswith('.parquet')]
    if not files:
        return None
        
    files.sort(reverse=True)
    filepath = os.path.join(CACHE_DIR, files[0])
    df = pd.read_parquet(filepath)
    print(f"📂 Loaded cached data: {filepath} ({len(df)} candles)")
    return df

def main():
    print("===================================================================")
    print("  📡 AutoBTCTrading: Historical Data Expansion Pipeline            ")
    print("===================================================================")
    
    # Attempt to fetch 7 days of data
    df = fetch_historical_data(symbol='BTC/USDT', timeframe='1m', days_back=7)
    
    if df is not None and len(df) > 0:
        filepath = save_to_parquet(df)
        
        # Quick stats
        print("\n📊 Dataset Statistics:")
        print(f"   Price Range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
        print(f"   Max 1m Move: ${(df['high'] - df['low']).max():.2f}")
        print(f"   Avg Volume:  {df['volume'].mean():.4f} BTC/candle")
        print(f"   Volatility (std of returns): {df['close'].pct_change().std()*100:.4f}%")
    else:
        print("❌ Data fetch failed.")

if __name__ == '__main__':
    main()
