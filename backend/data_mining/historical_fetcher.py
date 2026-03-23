import os
import time
import ccxt
import pandas as pd
from datetime import datetime, timedelta

def fetch_historical_data(symbol='BTC/USDT', timeframe='1m', days=180, output_dir='d:/ydj/AutoBTCTrading/data'):
    """
    Fetches massive historical OHLCV data from Binance.
    Args:
        symbol: Trading pair (e.g., 'BTC/USDT')
        timeframe: Candle interval (e.g., '1m')
        days: Number of days into the past to fetch
        output_dir: Directory to save the parquet file
    """
    print(f"🚀 Initiating Heavy-Industry Data Mining for {symbol} ({timeframe})")
    print(f"📅 Target: Past {days} days")
    
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, f'historical_{timeframe}_dataset.parquet')
    
    exchange = ccxt.kucoin({
        'enableRateLimit': True,  # Honor rate limits strictly
    })
    
    # Calculate start time
    end_time = exchange.milliseconds()
    start_time = end_time - (days * 24 * 60 * 60 * 1000)
    
    all_klines = []
    current_time = start_time
    limit = 1500 # KuCoin allows up to 1500 per request
    
    total_expected = days * 24 * 60
    fetched = 0
    
    print("⏳ Beginning chunked download... This may take a while depending on rate limits.")
    
    while current_time < end_time:
        try:
            # Fetch klins
            klines = exchange.fetch_ohlcv(symbol, timeframe, since=current_time, limit=limit)
            
            if not klines:
                print("No more data returned or reached the end.")
                break
                
            all_klines.extend(klines)
            fetched += len(klines)
            
            # Update current_time for the next pagination (next candle after the last fetched one)
            current_time = klines[-1][0] + 1
            
            progress = (fetched / total_expected) * 100
            dt_str = datetime.fromtimestamp(klines[-1][0]/1000).strftime('%Y-%m-%d %H:%M')
            print(f"  [Progress] {progress:.1f}% | Fetched: {fetched}/{total_expected} candles | Current Date: {dt_str}")
            
            # Respect rate limit
            time.sleep(exchange.rateLimit / 1000.0) 
            
        except Exception as e:
            print(f"⚠️ Error encountered: {e}. Sleeping for 10 seconds before retrying...")
            time.sleep(10)
            
    print(f"\n✅ Download complete! Total candles: {len(all_klines)}")
    
    # Convert to DataFrame
    df = pd.DataFrame(all_klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    
    # Essential cleanup: drop duplicates just in case pagination overlapped
    df.drop_duplicates(subset=['timestamp'], inplace=True)
    df.sort_values('timestamp', inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    print(f"💾 Saving to Parquet format at {filename} ...")
    
    # Requires pyarrow or fastparquet
    try:
        df.to_parquet(filename, index=False)
        print("🎉 Data successfully saved!")
    except ImportError:
        print("⚠️ 'pyarrow' or 'fastparquet' missing. Falling back to CSV...")
        csv_filename = filename.replace('.parquet', '.csv')
        df.to_csv(csv_filename, index=False)
        print(f"🎉 Data successfully saved to {csv_filename}!")

if __name__ == "__main__":
    # Fetch 6 months (180 days) of 1m data
    fetch_historical_data(days=180)
