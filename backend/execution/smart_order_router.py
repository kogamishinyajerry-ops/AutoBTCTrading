import ccxt.async_support as ccxt
import asyncio
import logging
import numpy as np
from typing import Dict, List

logger = logging.getLogger("SmartRouter")

class SmartOrderRouter:
    """
    V9 Institutional Smart Order Router (SOR)
    Orchestrates multi-venue execution to minimize Market Impact and Slippage.
    """
    def __init__(self, venues=["bybit", "binance", "okx"], mock_mode=False):
        self.venue_names = venues
        self.mock_mode = mock_mode
        self.exchanges = {}
        if not mock_mode:
            for v in venues:
                self.exchanges[v] = getattr(ccxt, v)({
                    'enableRateLimit': True,
                })

    async def fetch_depths(self, symbol: str) -> Dict[str, dict]:
        """Parallel fetch of order books from all configured venues."""
        if self.mock_mode:
            # Return deterministic mock data for testing
            return {
                "bybit": {"asks": [[70000, 1.0], [70001, 2.0]], "bids": [[69999, 1.0]]},
                "binance": {"asks": [[70000.5, 3.0], [70002, 5.0]], "bids": [[69998, 2.0]]},
                "okx": {"asks": [[70000.2, 0.5], [70001.5, 4.0]], "bids": [[69999.5, 1.5]]}
            }
        
        tasks = []
        for name, ex in self.exchanges.items():
            tasks.append(ex.fetch_order_book(symbol, limit=20))
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        depths = {}
        for name, res in zip(self.venue_names, results):
            if isinstance(res, Exception):
                logger.error(f"❌ [SOR] Failed to fetch depth from {name}: {res}")
                continue
            depths[name] = res
        return depths

    def calculate_optimal_routing(self, symbol: str, total_amount: float, side: str, depths: Dict[str, dict]) -> Dict[str, float]:
        """
        Optimal Alpha Allocation:
        Uses a Greedy Fill algorithm across venues to minimize volume-weighted average slippage.
        """
        logger.info(f"⚖️ [SOR] Calculating optimal split for {total_amount} {symbol} {side}...")
        
        splits = {name: 0.0 for name in self.venue_names}
        remaining = total_amount
        
        # Extract relevant side (bids for sell, asks for buy)
        venue_books = {}
        for name, book in depths.items():
            venue_books[name] = book['asks' if side == 'buy' else 'bids']
            
        # Ptr logic for greedy fill
        ptrs = {name: 0 for name in depths}
        
        while remaining > 1e-8:
            best_venue = None
            best_price = float('inf') if side == 'buy' else float('-inf')
            
            for name, book in venue_books.items():
                if ptrs[name] < len(book):
                    price, vol = book[ptrs[name]]
                    if (side == 'buy' and price < best_price) or (side == 'sell' and price > best_price):
                        best_price = price
                        best_venue = name
            
            if best_venue is None:
                logger.warning("⚠️ [SOR] Liquidity exhausted across ALL venues. Executing remaining with market impact.")
                # Force split remaining among top venues
                splits[self.venue_names[0]] += remaining
                break
                
            # Fill from best venue
            price, vol = venue_books[best_venue][ptrs[best_venue]]
            fill = min(remaining, vol)
            splits[best_venue] += fill
            remaining -= fill
            ptrs[best_venue] += 1
            
        total_fill = sum(splits.values())
        logger.info(f"✅ [SOR] Optimal Allocation Found: {splits}")
        return splits

    async def execute_routed_order(self, symbol: str, total_amount: float, side: str):
        """High-level entry point for V8-V10 models."""
        try:
            depths = await self.fetch_depths(symbol)
            if not depths:
                logger.error("❌ [SOR] No venue connectivity. Execution aborted.")
                return None
                
            routing = self.calculate_optimal_routing(symbol, total_amount, side, depths)
            
            # TODO: Final execution calls to exchanges[v].create_order()
            # For now, we simulate the 'Fire-and-Forget' execution
            return routing
            
        finally:
            # Clean up async resources
            for ex in self.exchanges.values():
                await ex.close()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sor = SmartOrderRouter(mock_mode=True)
    
    # Run the async router
    loop = asyncio.get_event_loop()
    symbol = "BTC/USDT"
    amount = 5.0 # Institutional size for a 3s window
    result = loop.run_until_complete(sor.execute_routed_order(symbol, amount, "buy"))
    print(f"Final SOR Distribution (MOCK): {result}")
