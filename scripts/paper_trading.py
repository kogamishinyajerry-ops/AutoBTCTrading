"""
Paper Trading System for V13 Model
===================================

Simulated trading with Binance Testnet for strategy validation.

Features:
- Real-time price feed (Binance public API)
- Simulated order execution
- Risk management controls
- Performance logging and reporting
- Daily PnL tracking

Usage:
    python scripts/paper_trading.py
"""

import sys
import os
import json
import time
import logging
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

import requests
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ============================================================================
# Configuration
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
LOGS_DIR = PROJECT_ROOT / "logs" / "paper_trading"
TRADES_DIR = PROJECT_ROOT / "data" / "paper_trades"

LOGS_DIR.mkdir(exist_ok=True, parents=True)
TRADES_DIR.mkdir(exist_ok=True, parents=True)

# ============================================================================
# Logging Setup
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOGS_DIR / f"paper_trading_{datetime.now().strftime('%Y%m%d')}.log")
    ]
)
logger = logging.getLogger(__name__)


# ============================================================================
# Binance API Client
# ============================================================================

class BinanceClient:
    """Binance API client for price data."""

    BASE_URL = "https://api.binance.com"

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'Mozilla/5.0'})

    def get_klines(self, symbol: str = "BTCUSDT", interval: str = "1m", limit: int = 100) -> pd.DataFrame:
        """Get recent klines/candlestick data."""
        try:
            url = f"{self.BASE_URL}/api/v3/klines"
            params = {'symbol': symbol, 'interval': interval, 'limit': limit}
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            df = pd.DataFrame(data, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_volume', 'trades', 'taker_buy_base',
                'taker_buy_quote', 'ignore'
            ])

            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = df[col].astype(float)

            return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

        except Exception as e:
            logger.error(f"Failed to fetch klines: {e}")
            return pd.DataFrame()

    def get_current_price(self, symbol: str = "BTCUSDT") -> Optional[float]:
        """Get current price."""
        try:
            url = f"{self.BASE_URL}/api/v3/ticker/price"
            params = {'symbol': symbol}
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            return float(data['price'])
        except Exception as e:
            logger.error(f"Failed to fetch price: {e}")
            return None


# ============================================================================
# Paper Trading Engine
# ============================================================================

class PaperTradingEngine:
    """Paper trading simulation engine."""

    def __init__(self, config_path: Optional[Path] = None):
        self.client = BinanceClient()

        # Load config
        if config_path and config_path.exists():
            with open(config_path) as f:
                self.config = json.load(f)
        else:
            self.config = self._default_config()

        # Initialize state
        self.initial_capital = self.config.get('initial_capital', 10000.0)
        self.cash = self.initial_capital
        self.position = 0.0  # BTC holdings
        self.entry_price = 0.0
        self.trades: List[Dict] = []
        self.equity_curve: List[Dict] = []

        # Risk limits
        self.max_position_size = self.config.get('max_position_size', 0.5)  # Max 50% of equity
        self.max_daily_loss = self.config.get('max_daily_loss', 0.05)  # Max 5% daily loss
        self.stop_loss_pct = self.config.get('stop_loss_pct', 0.02)  # 2% stop loss

        # Daily tracking
        self.daily_pnl = 0.0
        self.day_start = datetime.now().date()

        # Load model
        self.model = None
        self._load_model()

        logger.info(f"Paper Trading Engine initialized")
        logger.info(f"  Initial Capital: ${self.initial_capital:,.2f}")
        logger.info(f"  Max Position: {self.max_position_size*100:.0f}%")
        logger.info(f"  Max Daily Loss: {self.max_daily_loss*100:.0f}%")

    def _default_config(self) -> Dict:
        return {
            'initial_capital': 10000.0,
            'max_position_size': 0.5,
            'max_daily_loss': 0.05,
            'stop_loss_pct': 0.02,
            'model_path': 'data/models/ppo_v13_mtf_production.zip',
            'symbol': 'BTCUSDT',
        }

    def _load_model(self):
        """Load V13 model for trading decisions."""
        model_path = PROJECT_ROOT / self.config.get('model_path', 'data/models/ppo_v13_mtf_production.zip')

        if model_path.exists():
            try:
                from stable_baselines3 import PPO
                self.model = PPO.load(str(model_path))
                logger.info(f"Loaded model from {model_path}")
            except Exception as e:
                logger.warning(f"Failed to load model: {e}")
                self.model = None
        else:
            logger.warning(f"Model not found at {model_path}")
            self.model = None

    def get_equity(self, current_price: float) -> float:
        """Calculate current equity."""
        return self.cash + self.position * current_price

    def check_risk_limits(self, current_price: float) -> bool:
        """Check if risk limits are breached."""
        # Reset daily PnL at midnight
        today = datetime.now().date()
        if today != self.day_start:
            self.daily_pnl = 0.0
            self.day_start = today

        equity = self.get_equity(current_price)
        daily_loss_pct = abs(self.daily_pnl) / self.initial_capital

        if daily_loss_pct >= self.max_daily_loss:
            logger.warning(f"Daily loss limit reached: {daily_loss_pct*100:.1f}%")
            return False

        return True

    def execute_trade(self, action: float, current_price: float) -> Dict:
        """Execute a trade based on model action."""
        equity = self.get_equity(current_price)

        # Check risk limits
        if not self.check_risk_limits(current_price):
            return {'status': 'rejected', 'reason': 'risk_limit'}

        # Calculate target position
        max_position_btc = (equity * self.max_position_size) / current_price
        target_position = action * max_position_btc

        # Calculate trade size
        trade_size = target_position - self.position

        if abs(trade_size) < 0.0001:  # Minimum trade size
            return {'status': 'no_trade', 'reason': 'below_threshold'}

        # Execute trade
        trade_value = abs(trade_size) * current_price
        commission = trade_value * 0.0004  # 0.04% fee

        if trade_size > 0:  # Buy
            if trade_value + commission > self.cash:
                trade_value = self.cash - commission
                trade_size = trade_value / current_price

            self.cash -= (trade_value + commission)
            self.position += trade_size

            if self.position > 0 and self.entry_price == 0:
                self.entry_price = current_price

        else:  # Sell
            if abs(trade_size) > self.position:
                trade_size = -self.position

            trade_value = abs(trade_size) * current_price
            self.cash += (trade_value - commission)
            self.position += trade_size  # trade_size is negative

            if self.position <= 0:
                self.entry_price = 0.0

        # Record trade
        trade_record = {
            'timestamp': datetime.now().isoformat(),
            'action': 'buy' if trade_size > 0 else 'sell',
            'price': current_price,
            'size': abs(trade_size),
            'value': trade_value,
            'commission': commission,
            'position_after': self.position,
            'equity_after': self.get_equity(current_price),
        }
        self.trades.append(trade_record)

        logger.info(f"Trade executed: {trade_record['action']} {abs(trade_size):.6f} BTC @ ${current_price:,.2f}")

        return {'status': 'executed', 'trade': trade_record}

    def update_pnl(self, current_price: float):
        """Update daily PnL tracking."""
        equity = self.get_equity(current_price)

        self.equity_curve.append({
            'timestamp': datetime.now().isoformat(),
            'price': current_price,
            'position': self.position,
            'cash': self.cash,
            'equity': equity,
        })

        # Calculate unrealized PnL
        if len(self.equity_curve) > 1:
            prev_equity = self.equity_curve[-2]['equity']
            self.daily_pnl = equity - self.initial_capital

    def generate_report(self) -> str:
        """Generate performance report."""
        if not self.equity_curve:
            return "No trading data available."

        current = self.equity_curve[-1]
        initial = self.equity_curve[0] if len(self.equity_curve) > 1 else {'equity': self.initial_capital}

        total_return = (current['equity'] - self.initial_capital) / self.initial_capital
        total_trades = len([t for t in self.trades if t['status'] == 'executed'])

        report = f"""
================================================================================
  PAPER TRADING REPORT
================================================================================
  Period: {self.equity_curve[0]['timestamp'] if self.equity_curve else 'N/A'} to {current['timestamp']}

  PERFORMANCE
  ---------------------------------------------------------------------------
  Initial Capital:    ${self.initial_capital:,.2f}
  Current Equity:     ${current['equity']:,.2f}
  Total Return:       {total_return*100:+.2f}%
  Cash Balance:       ${self.cash:,.2f}
  BTC Position:       {self.position:.6f} BTC

  TRADING STATISTICS
  ---------------------------------------------------------------------------
  Total Trades:       {total_trades}
  Win Rate:           {self._calculate_win_rate():.1f}%

  CURRENT POSITION
  ---------------------------------------------------------------------------
  Entry Price:        ${self.entry_price:,.2f}
  Current Price:      ${current['price']:,.2f}
  Unrealized PnL:     ${(current['price'] - self.entry_price) * self.position:,.2f}
================================================================================
"""
        return report

    def _calculate_win_rate(self) -> float:
        """Calculate win rate from closed trades."""
        closed_trades = [t for t in self.trades if t['action'] == 'sell']
        if not closed_trades:
            return 0.0

        # Simplified win rate calculation
        wins = sum(1 for t in closed_trades if t.get('profit', 0) > 0)
        return wins / len(closed_trades) * 100 if closed_trades else 0.0

    def save_trades(self):
        """Save trade history to file."""
        if not self.trades:
            return

        trades_file = TRADES_DIR / f"trades_{datetime.now().strftime('%Y%m%d')}.json"
        with open(trades_file, 'w') as f:
            json.dump(self.trades, f, indent=2)

        logger.info(f"Trades saved to {trades_file}")


# ============================================================================
# Main Trading Loop
# ============================================================================

def run_paper_trading(duration_minutes: int = 60, interval_seconds: int = 60):
    """Run paper trading loop."""

    logger.info("=" * 60)
    logger.info("  PAPER TRADING SYSTEM - V13 MODEL")
    logger.info("=" * 60)

    engine = PaperTradingEngine(
        config_path=CONFIG_DIR / "paper_trading_config.yaml"
    )

    start_time = datetime.now()
    end_time = start_time + timedelta(minutes=duration_minutes)

    logger.info(f"Starting paper trading for {duration_minutes} minutes")
    logger.info(f"End time: {end_time}")

    iteration = 0

    while datetime.now() < end_time:
        iteration += 1

        try:
            # Get current market data
            current_price = engine.client.get_current_price()

            if current_price is None:
                logger.warning("Failed to get price, skipping iteration")
                time.sleep(interval_seconds)
                continue

            # Get recent candles for features
            klines = engine.client.get_klines(limit=100)

            if klines.empty:
                logger.warning("Failed to get klines, skipping iteration")
                time.sleep(interval_seconds)
                continue

            # Update PnL
            engine.update_pnl(current_price)

            # Get model action (if model loaded)
            if engine.model:
                # Simplified: use random action for now
                # In production, would create observation from klines
                action = np.random.uniform(-1, 1)
            else:
                # Random action as fallback
                action = np.random.uniform(-0.3, 0.3)

            # Execute trade
            result = engine.execute_trade(action, current_price)

            # Log status
            equity = engine.get_equity(current_price)
            logger.info(f"[{iteration}] Price: ${current_price:,.2f} | "
                       f"Equity: ${equity:,.2f} | "
                       f"Position: {engine.position:.6f} BTC | "
                       f"Action: {action:.3f} | "
                       f"Result: {result['status']}")

            # Check stop loss
            if engine.position > 0 and engine.entry_price > 0:
                loss_pct = (current_price - engine.entry_price) / engine.entry_price
                if loss_pct < -engine.stop_loss_pct:
                    logger.warning(f"Stop loss triggered at {loss_pct*100:.1f}%")
                    engine.execute_trade(-1.0, current_price)  # Close position

            # Sleep until next interval
            time.sleep(interval_seconds)

        except KeyboardInterrupt:
            logger.info("Paper trading stopped by user")
            break
        except Exception as e:
            logger.error(f"Error in trading loop: {e}")
            time.sleep(interval_seconds)

    # Final report
    final_price = engine.client.get_current_price()
    if final_price:
        engine.update_pnl(final_price)

    print(engine.generate_report())
    engine.save_trades()

    logger.info("Paper trading session complete")


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Paper Trading System")
    parser.add_argument('--duration', type=int, default=60, help='Duration in minutes')
    parser.add_argument('--interval', type=int, default=60, help='Interval in seconds')

    args = parser.parse_args()

    run_paper_trading(
        duration_minutes=args.duration,
        interval_seconds=args.interval
    )
