"""
测试真实数据采集 - 使用 CCXT Pro
"""
import pytest
import asyncio
from backend.data.exchange_data import ExchangeDataCollector, MultiExchangeDataCollector


@pytest.mark.asyncio
async def test_binance_ticker():
    """测试 Binance 行情获取"""
    collector = ExchangeDataCollector("binance")

    try:
        ticker = await collector.fetch_ticker("BTC/USDT")

        assert "last" in ticker
        assert "bid" in ticker
        assert "ask" in ticker
        assert ticker["last"] > 0
        assert ticker["bid"] > 0
        assert ticker["ask"] > 0

        print(f"\n[Binance Ticker] ${ticker['last']:.2f}")

    finally:
        await collector.close()


@pytest.mark.asyncio
async def test_binance_ohlcv():
    """测试 Binance K线数据获取"""
    collector = ExchangeDataCollector("binance")

    try:
        df = await collector.fetch_ohlcv("BTC/USDT", "1h", 100)

        assert len(df) > 0
        assert "open" in df.columns
        assert "high" in df.columns
        assert "low" in df.columns
        assert "close" in df.columns
        assert "volume" in df.columns

        print(f"\n[OHLCV data] {len(df)} records")
        print(df.head())

    finally:
        await collector.close()


@pytest.mark.asyncio
async def test_multi_exchange():
    """测试多交易所数据采集"""
    collector = MultiExchangeDataCollector(["binance", "bybit"])

    try:
        best_ticker = await collector.fetch_best_ticker("BTC/USDT")

        assert "best_bid" in best_ticker
        assert "best_ask" in best_ticker
        assert "best_bid_exchange" in best_ticker
        assert "best_ask_exchange" in best_ticker
        assert "spread_pct" in best_ticker

        print(f"\n[Multi-Exchange Ticker]")
        print(f"  Best Bid: ${best_ticker['best_bid']:.2f} ({best_ticker['best_bid_exchange']})")
        print(f"  Best Ask: ${best_ticker['best_ask']:.2f} ({best_ticker['best_ask_exchange']})")
        print(f"  Spread: {best_ticker['spread_pct']:.4f}%")

    finally:
        await collector.close()


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v", "-s"])
