"""
AutoBTCTrading - Live Execution Layer (Phase 10)
Handles real Kraken API order execution with:
  - Limit order splitting (Maker tactics for rebate)
  - Iceberg order detection from orderbook depth
  - Paper/Live mode switch
  - Order lifecycle management
"""
import os
import time
import json
import ccxt
import numpy as np
from datetime import datetime
from collections import deque

class IcebergDetector:
    """Detects hidden iceberg orders from orderbook depth patterns."""
    
    def __init__(self, history_depth=10):
        self.bid_history = deque(maxlen=history_depth)
        self.ask_history = deque(maxlen=history_depth)
    
    def analyze(self, orderbook: dict) -> dict:
        """
        Analyze orderbook for iceberg patterns.
        Returns detection signals and wall analysis.
        """
        bids = orderbook.get('bids', [])[:20]  # Top 20 levels
        asks = orderbook.get('asks', [])[:20]
        
        if not bids or not asks:
            return {'iceberg_buy': False, 'iceberg_sell': False,
                    'buy_wall': 0.0, 'sell_wall': 0.0, 'imbalance': 0.0}
        
        bid_volumes = [float(b[1]) for b in bids]
        ask_volumes = [float(a[1]) for a in asks]
        
        total_bid = sum(bid_volumes)
        total_ask = sum(ask_volumes)
        
        # Buy/Sell wall detection: single level > 3x average
        avg_bid = np.mean(bid_volumes) if bid_volumes else 0
        avg_ask = np.mean(ask_volumes) if ask_volumes else 0
        
        buy_wall = max(bid_volumes) / avg_bid if avg_bid > 0 else 0
        sell_wall = max(ask_volumes) / avg_ask if avg_ask > 0 else 0
        
        # Orderbook imbalance
        imbalance = (total_bid - total_ask) / (total_bid + total_ask) if (total_bid + total_ask) > 0 else 0
        
        # Iceberg detection: check if top level keeps refilling (volume stays stable
        # despite fills, indicating hidden liquidity)
        self.bid_history.append(bid_volumes[:3])
        self.ask_history.append(ask_volumes[:3])
        
        iceberg_buy = False
        iceberg_sell = False
        
        if len(self.bid_history) >= 5:
            # If top bid volume is suspiciously stable (std < 10% of mean), likely iceberg
            top_bids = [h[0] for h in self.bid_history]
            if np.std(top_bids) < np.mean(top_bids) * 0.1 and np.mean(top_bids) > avg_bid * 2:
                iceberg_buy = True
        
        if len(self.ask_history) >= 5:
            top_asks = [h[0] for h in self.ask_history]
            if np.std(top_asks) < np.mean(top_asks) * 0.1 and np.mean(top_asks) > avg_ask * 2:
                iceberg_sell = True
        
        return {
            'iceberg_buy': iceberg_buy,
            'iceberg_sell': iceberg_sell,
            'buy_wall': float(buy_wall),
            'sell_wall': float(sell_wall),
            'imbalance': float(imbalance),
            'total_bid_depth': float(total_bid),
            'total_ask_depth': float(total_ask)
        }

class OrderSplitter:
    """Splits large orders into limit orders across price levels (Maker tactics)."""
    
    def __init__(self, n_splits=5, spread_bps=2):
        self.n_splits = n_splits  # Number of sub-orders
        self.spread_bps = spread_bps  # Basis points between levels
    
    def create_split_orders(self, side: str, total_amount: float, 
                           current_price: float, orderbook: dict) -> list:
        """
        Split a single order into multiple limit orders.
        Returns list of (price, amount) tuples.
        """
        if total_amount <= 0:
            return []
        
        chunk = total_amount / self.n_splits
        orders = []
        
        if side == 'buy':
            # Place limit buys at progressively lower prices (inside spread)
            best_bid = float(orderbook['bids'][0][0]) if orderbook['bids'] else current_price
            for i in range(self.n_splits):
                offset = (i + 1) * self.spread_bps / 10000
                price = round(best_bid * (1 - offset), 2)
                orders.append({'side': 'buy', 'price': price, 'amount': chunk, 'type': 'limit'})
        else:
            # Place limit sells at progressively higher prices
            best_ask = float(orderbook['asks'][0][0]) if orderbook['asks'] else current_price
            for i in range(self.n_splits):
                offset = (i + 1) * self.spread_bps / 10000
                price = round(best_ask * (1 + offset), 2)
                orders.append({'side': 'sell', 'price': price, 'amount': chunk, 'type': 'limit'})
        
        return orders

class LiveExecutor:
    """
    Handles real order execution on Kraken.
    Supports paper mode (simulation) and live mode (real orders).
    """
    
    def __init__(self, api_key=None, api_secret=None, mode='paper'):
        self.mode = mode  # 'paper' or 'live'
        self.splitter = OrderSplitter(n_splits=5, spread_bps=2)
        self.iceberg = IcebergDetector()
        
        self.exchange = ccxt.kraken({
            'apiKey': api_key or os.environ.get('KRAKEN_API_KEY', ''),
            'secret': api_secret or os.environ.get('KRAKEN_API_SECRET', ''),
            'enableRateLimit': True,
            'options': {'defaultType': 'future'} # Enable perpetual futures margin trading
        })
        
        # Track open orders
        self.open_orders = []
        self.trade_log = []
        self.log_dir = "d:/ydj/AutoBTCTrading/data/execution_logs"
        os.makedirs(self.log_dir, exist_ok=True)
    
    def get_orderbook(self, symbol='BTC/USDT', limit=20) -> dict:
        """Fetch live orderbook."""
        try:
            return self.exchange.fetch_order_book(symbol, limit=limit)
        except Exception as e:
            print(f"[EXECUTOR] Orderbook error: {e}")
            return {'bids': [], 'asks': []}
    
    def analyze_market_microstructure(self, symbol='BTC/USDT') -> dict:
        """Full microstructure analysis: orderbook + iceberg detection."""
        ob = self.get_orderbook(symbol)
        iceberg = self.iceberg.analyze(ob)
        
        # Compute effective spread
        if ob['bids'] and ob['asks']:
            best_bid = float(ob['bids'][0][0])
            best_ask = float(ob['asks'][0][0])
            spread_bps = (best_ask - best_bid) / best_bid * 10000
        else:
            spread_bps = 0
        
        return {
            **iceberg,
            'spread_bps': spread_bps,
            'best_bid': float(ob['bids'][0][0]) if ob['bids'] else 0,
            'best_ask': float(ob['asks'][0][0]) if ob['asks'] else 0,
        }
    
    def execute_order(self, side: str, amount_usd: float, 
                      current_price: float, use_splitting=True) -> dict:
        """
        Execute an order. In paper mode, simulates. In live mode, places real orders.
        
        Args:
            side: 'buy' or 'sell'
            amount_usd: Dollar amount to trade
            current_price: Current BTC price
            use_splitting: Whether to use limit order splitting
        """
        amount_btc = amount_usd / current_price
        
        if self.mode == 'paper':
            return self._paper_execute(side, amount_btc, current_price)
        
        # Live execution
        ob = self.get_orderbook()
        
        if use_splitting and amount_usd > 500:
            # Split into limit orders for large trades (earn maker rebate)
            orders = self.splitter.create_split_orders(side, amount_btc, current_price, ob)
            results = []
            for order in orders:
                try:
                    result = self.exchange.create_limit_order(
                        'BTC/USDT', order['side'], order['amount'], order['price']
                    )
                    results.append(result)
                    self.open_orders.append(result)
                    time.sleep(0.2)  # Rate limit protection
                except Exception as e:
                    print(f"[EXECUTOR] Order error: {e}")
                    results.append({'error': str(e)})
            
            return {'type': 'split_limit', 'sub_orders': len(results), 
                    'total_btc': amount_btc, 'results': results}
        else:
            # Small orders: market order for immediate execution
            try:
                result = self.exchange.create_market_order('BTC/USDT', side, amount_btc)
                return {'type': 'market', 'result': result}
            except Exception as e:
                print(f"[EXECUTOR] Market order error: {e}")
                return {'type': 'market', 'error': str(e)}
    
    def _paper_execute(self, side, amount_btc, current_price) -> dict:
        """Simulate execution with realistic slippage."""
        slippage = np.random.uniform(0.0001, 0.0003)
        fill_price = current_price * (1 + slippage if side == 'buy' else 1 - slippage)
        
        trade = {
            'time': datetime.now().isoformat(),
            'side': side, 'amount_btc': round(amount_btc, 8),
            'price': round(fill_price, 2), 'slippage_bps': round(slippage * 10000, 2),
            'mode': 'paper'
        }
        self.trade_log.append(trade)
        return trade
    
    def cancel_all_open(self):
        """Cancel all open limit orders."""
        if self.mode == 'paper':
            return
        for order in self.open_orders:
            try:
                self.exchange.cancel_order(order['id'], 'BTC/USDT')
            except:
                pass
        self.open_orders = []
    
    def get_execution_features(self) -> np.ndarray:
        """Return execution microstructure as a feature vector for the RL agent."""
        micro = self.analyze_market_microstructure()
        return np.array([
            micro['imbalance'],
            micro['spread_bps'] / 100.0,  # Normalize
            1.0 if micro['iceberg_buy'] else 0.0,
            1.0 if micro['iceberg_sell'] else 0.0,
            micro['buy_wall'] / 10.0,  # Normalize
            micro['sell_wall'] / 10.0,
        ], dtype=np.float32)


if __name__ == '__main__':
    print("Testing Live Executor (Paper Mode)...")
    executor = LiveExecutor(mode='paper')
    
    # Test microstructure analysis
    micro = executor.analyze_market_microstructure()
    print(f"\nOrderbook Analysis:")
    print(f"  Spread: {micro['spread_bps']:.2f} bps")
    print(f"  Imbalance: {micro['imbalance']:+.4f}")
    print(f"  Buy wall: {micro['buy_wall']:.2f}x | Sell wall: {micro['sell_wall']:.2f}x")
    print(f"  Iceberg buy: {micro['iceberg_buy']} | Iceberg sell: {micro['iceberg_sell']}")
    
    # Test paper execution
    trade = executor.execute_order('buy', 1000, 72000)
    print(f"\nPaper trade: {trade}")
    
    # Test split orders
    ob = executor.get_orderbook()
    splits = executor.splitter.create_split_orders('buy', 0.1, 72000, ob)
    print(f"\nSplit orders ({len(splits)} slices):")
    for s in splits:
        print(f"  {s['side']} {s['amount']:.6f} BTC @ ${s['price']:,.2f}")
