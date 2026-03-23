import ccxt
import pandas as pd
import numpy as np
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

def fetch_alt_data(symbol='BTC/USDT', days=180, output_dir="d:/ydj/AutoBTCTrading/data"):
    """
    Fetches alternative data (Funding Rates) and generates proxies for Whale Activity.
    """
    print(f"🌊 Extracting Alternative Alpha: {symbol}")
    
    exchange = ccxt.bybit({'enableRateLimit': True})
    
    # 1. Fetch Funding Rate History
    # Note: Bybit allows fetching historical funding rates fairly easily.
    all_funding = []
    since = exchange.milliseconds() - (days * 24 * 60 * 60 * 1000)
    
    try:
        print(f"⏳ Fetching Funding Rate history for the past {days} days...")
        # Funding rates are typically every 8 hours. 180 days ~ 540 records.
        funding_rates = exchange.fetch_funding_rate_history(symbol, since=since, limit=1000)
        for fr in funding_rates:
            all_funding.append({
                'timestamp': fr['timestamp'],
                'funding_rate': fr['fundingRate']
            })
        
        df_funding = pd.DataFrame(all_funding)
        df_funding['datetime'] = pd.to_datetime(df_funding['timestamp'], unit='ms')
        
        # Save funding rates
        os.makedirs(output_dir, exist_ok=True)
        funding_path = os.path.join(output_dir, 'historical_funding_rates.parquet')
        df_funding.to_parquet(funding_path)
        print(f"✅ Funding Rates saved to {funding_path}")
        
    except Exception as e:
        print(f"❌ Failed to fetch funding rates: {e}")

    # 2. Generate Whale Concentration Proxy
    # Since historical tick-by-tick "Whale" data is hard to get for free via CCXT REST,
    # we use a "Volume Concentration" proxy: High volume + Low wick range ratio.
    # This logic will be integrated directly into the analysis engine later.
    
    print("🚀 Alternative Data Ingestion Completed.")

if __name__ == "__main__":
    fetch_alt_data(days=180)
