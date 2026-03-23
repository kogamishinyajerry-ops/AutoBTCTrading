"""
Fetch recent BTC/USDT 1-minute data from KuCoin for V13 training.
Extends the existing historical dataset with recent data.
"""
import os
import time
import ccxt
import pandas as pd
from datetime import datetime, timedelta

def fetch_recent_data(
    symbol='BTC/USDT',
    timeframe='1m',
    days=14,
    output_dir='D:/ydj/AutoBTCTrading/data/historical'
):
    """
    Fetches recent OHLCV data from KuCoin.
    Args:
        symbol: Trading pair (e.g., 'BTC/USDT')
        timeframe: Candle interval (e.g., '1m')
        days: Number of days into the past to fetch
        output_dir: Directory to save the parquet file
    """
    print(f"Fetching {symbol} ({timeframe}) for last {days} days from KuCoin")

    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, f'BTC_USDT_1m_extended.parquet')

    exchange = ccxt.kucoin({
        'enableRateLimit': True,
    })

    # Calculate start time (days ago)
    end_time = exchange.milliseconds()
    start_time = end_time - (days * 24 * 60 * 60 * 1000)

    all_klines = []
    current_time = start_time
    limit = 1500  # KuCoin allows up to 1500 per request

    total_expected = days * 24 * 60
    fetched = 0

    print(f"Starting download from {datetime.fromtimestamp(start_time/1000)}")
    print(f"Expected candles: ~{total_expected}")

    while current_time < end_time:
        try:
            klines = exchange.fetch_ohlcv(symbol, timeframe, since=current_time, limit=limit)

            if not klines:
                print("No more data returned or reached the end.")
                break

            all_klines.extend(klines)
            fetched += len(klines)

            # Update current_time for next pagination (next candle after last)
            current_time = klines[-1][0] + 1

            progress = (fetched / total_expected) * 100
            dt_str = datetime.fromtimestamp(klines[-1][0]/1000).strftime('%Y-%m-%d %H:%M')
            print(f"  Progress: {progress:.1f}% | Fetched: {fetched} candles | Current: {dt_str}")

            # Respect rate limit
            time.sleep(exchange.rateLimit / 1000.0)

        except Exception as e:
            print(f"Error: {e}. Sleeping for 10 seconds...")
            time.sleep(10)

    print(f"\nDownload complete! Total candles: {len(all_klines)}")

    if len(all_klines) == 0:
        print("No data fetched!")
        return None

    # Convert to DataFrame
    df = pd.DataFrame(all_klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

    # Cleanup: drop duplicates and sort
    df.drop_duplicates(subset=['timestamp'], inplace=True)
    df.sort_values('timestamp', inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"Saving {len(df)} rows to {filename}")
    df.to_parquet(filename, index=False)
    print("Done!")

    return df

def merge_with_existing(new_data_path, existing_path, output_path):
    """Merge new data with existing historical dataset."""
    try:
        new_df = pd.read_parquet(new_data_path)
        existing_df = pd.read_parquet(existing_path)

        # Combine and deduplicate
        combined = pd.concat([existing_df, new_df], ignore_index=True)
        combined.drop_duplicates(subset=['timestamp'], inplace=True)
        combined.sort_values('timestamp', inplace=True)
        combined.reset_index(drop=True, inplace=True)

        combined.to_parquet(existing_path, index=False)
        print(f"Merged dataset: {len(combined)} total rows")
        print(f"Date range: {pd.to_datetime(combined['timestamp'].min(), unit='ms')} to {pd.to_datetime(combined['timestamp'].max(), unit='ms')}")
        return combined
    except Exception as e:
        print(f"Merge failed: {e}")
        return None

if __name__ == "__main__":
    # Fetch last 14 days of data to fill the gap
    df = fetch_recent_data(days=14)

    if df is not None:
        # Merge with existing dataset
        existing_path = 'D:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet'
        new_path = 'D:/ydj/AutoBTCTrading/data/historical/BTC_USDT_1m_extended.parquet'

        if os.path.exists(existing_path):
            print("\nMerging with existing dataset...")
            merge_with_existing(new_path, existing_path, existing_path)
