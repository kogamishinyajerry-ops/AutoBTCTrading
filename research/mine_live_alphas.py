import pandas as pd
import numpy as np
import os
import sys
import logging

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from research.factor_miner import AutomatedAlphaFactory

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("LiveAlphaMiner")

def mine_real_btc_alphas():
    data_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
    if not os.path.exists(data_path):
        logger.error(f"Dataset not found at {data_path}")
        return

    logger.info(f"📂 Loading real data lake: {data_path}...")
    df = pd.read_parquet(data_path)
    
    # Pre-calculate base factors for the factory
    logger.info("🛠️ Building base factor matrix for GP engine...")
    df['ret_1'] = df['close'].pct_change(1)
    df['ret_5'] = df['close'].pct_change(5)
    df['ret_15'] = df['close'].pct_change(15)
    df['vol_5'] = df['ret_1'].rolling(5).std()
    df['vol_15'] = df['ret_1'].rolling(15).std()
    
    # Simple RSI proxy
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, 1e-5)
    df['rsi_14'] = 100 - (100 / (1 + rs))
    
    # MACD & VWAP Div
    df['macd_hist'] = df['close'].ewm(span=12).mean() - df['close'].ewm(span=26).mean()
    df['vwap_div'] = (df['close'] - df['close'].rolling(20).mean()) / df['close'].rolling(20).mean()
    
    # Forward return (Target for IC evaluation)
    df['forward_ret_5'] = df['close'].pct_change(5).shift(-5)
    df = df.dropna()

    factory = AutomatedAlphaFactory()
    
    # Mine Alphas with higher population and generations for real data
    logger.info("⛏️ Starting Genetic Programming (GP) Alpha Mining on historical BTC data...")
    alphas = factory.mine_alphas(df, population_size=200, generations=3)
    
    if not alphas:
        logger.warning("No significant alphas found in this run.")
        return

    logger.info("\n" + "💎" * 10)
    logger.info("TOP GENETIC ALPHAS DISCOVERED")
    logger.info("💎" * 10)
    for i, (formula, ic) in enumerate(alphas[:5]):
        logger.info(f"Rank {i+1} | IC: {ic:.5f} | Formula: {formula}")
    
    # Save the top 4 formulas to a simple text file for the V11 extractor to use
    with open("d:/ydj/AutoBTCTrading/data/genetic_alpha_formulas.txt", "w") as f:
        for formula, ic in alphas[:4]:
            f.write(f"{formula}\n")
    logger.info("✅ Top 4 formulas saved to data/genetic_alpha_formulas.txt")

if __name__ == "__main__":
    mine_real_btc_alphas()
