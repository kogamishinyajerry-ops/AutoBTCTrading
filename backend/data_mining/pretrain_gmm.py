import os
import sys
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.core.regime_detector import MarketRegimeDetector

def pretrain_global_gmm(data_dir="d:/ydj/AutoBTCTrading/data", days_to_scan=30):
    print("🧠 Initiating Global Regime Detector Pre-training...")
    filename = os.path.join(data_dir, 'historical_1m_dataset.parquet')
    
    if not os.path.exists(filename):
        print(f"❌ Cannot find historical data at {filename}. Please mine data first.")
        # Fallback to pure dummy data for testing the script structure
        print("🔧 Falling back to dummy synthetic data generation for testing.")
        base_price = 60000
        closes = []
        # Trending
        for _ in range(2000):
            base_price += np.random.normal(5, 10)
            closes.append(base_price)
        # Choppy
        for _ in range(5000):
            base_price += np.random.normal(0, 5)
            closes.append(base_price)
        
        df = pd.DataFrame({'close': closes})
    else:
        print(f"✅ Found data at {filename}. Loading...")
        df = pd.read_parquet(filename)
        # If massive, just sample the last N days
        df = df.tail(days_to_scan * 24 * 60).copy()
        print(f"  Loaded {len(df)} candles for anchoring.")
        
    detector = MarketRegimeDetector(history_size=len(df)+100)
    
    print("⏳ Pumping prices into Detector...")
    for price in df['close'].values:
        detector.add_price(price)
        
    print("🚀 Firing Global GMM Unsupervised Clustering...")
    detector.train()
    
    print("🔍 Testing detection on final frame...")
    print(f"   Final State Context: {detector.detect_regime()}")
    
    model_path = os.path.join(data_dir, "models", "regime_model_weights.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    detector.save_global_weights(model_path)
    print(f"🎉 Pre-computation finished. Global Anchor saved at: {model_path}")

if __name__ == "__main__":
    pretrain_global_gmm()
