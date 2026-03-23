"""
Risk Manager Module for Paper Trading
=====================================

Comprehensive risk management system with:
- Daily loss limits
- Position size limits
- Cooldown periods after losses
- Emergency stop functionality
- Kill switch for network issues
- Fat finger protection

Author: OpenClaw Paper Trading Agent
"""

import time
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from enum import Enum
import json
import os

logger = logging.getLogger("PaperRiskManager")


class RiskState(str, Enum):
    """Risk manager states."""
    ACTIVE = "active"
    COOLDOWN = "cooldown"
    HALTED = "halted"
    EMERGENCY = "emergency"


@dataclass
class TradeRecord:
    """Record of a completed trade."""
    timestamp: float
    side: str
    entry_price: float
    exit_price: float
    amount: float
    pnl: float
    pnl_pct: float
    reason: str = ""


@dataclass
class DailyStats:
    """Daily trading statistics."""
    date: str
    starting_balance: float
    current_balance: float
    trades: int = 0
    wins: int = 0
    losses: int = 0
    total_pnl: float = 0.0
    max_drawdown: float = 0.0
    peak_balance: float = 0.0
    consecutive_losses: int = 0
    max_consecutive_losses: int = 0

    def update_peak(self):
        if self.current_balance > self.peak_balance:
            self.peak_balance = self.current_balance

    @property
    def win_rate(self) -> float:
        if self.trades == 0:
            return 0.0
        return self.wins / self.trades

    @property
    def daily_pnl_pct(self) -> float:
        if self.starting_balance == 0:
            return 0.0
        return (self.current_balance - self.starting_balance) / self.starting_balance

    @property
    def drawdown(self) -> float:
        if self.peak_balance == 0:
            return 0.0
        return (self.peak_balance - self.current_balance) / self.peak_balance


class PaperRiskManager:
    """
    Comprehensive Risk Manager for Paper Trading.

    Features:
    - Daily loss limits with automatic halt
    - Position size limits based on portfolio
    - Cooldown periods after losing trades
    - Emergency stop functionality
    - Kill switch for latency/network issues
    - Fat finger protection for price deviation
    - Consecutive loss monitoring
    """

    def __init__(self, config: Dict[str, Any], alert_callback: Optional[Callable] = None):
        """
        Initialize the Risk Manager.

        Args:
            config: Risk configuration dictionary
            alert_callback: Optional callback for alerts (message: str) -> None
        """
        self.config = config
        self.alert_callback = alert_callback

        # Risk limits from config
        self.stop_loss_pct = config.get('stop_loss_pct', 0.02)
        self.take_profit_pct = config.get('take_profit_pct', 0.04)
        self.max_daily_loss_pct = config.get('max_daily_loss_pct', 0.05)
        self.max_daily_trades = config.get('max_daily_trades', 50)
        self.max_drawdown_pct = config.get('max_drawdown_pct', 0.10)
        self.cooldown_after_loss_sec = config.get('cooldown_after_loss_sec', 60)
        self.cooldown_after_halt_sec = config.get('cooldown_after_halt_sec', 300)
        self.max_price_deviation_pct = config.get('max_price_deviation_pct', 0.03)
        self.max_network_latency_ms = config.get('max_network_latency_ms', 1500)
        self.heartbeat_timeout_sec = config.get('heartbeat_timeout_sec', 15)

        # Account limits from account config
        account_config = config.get('account', {})
        self.initial_balance = account_config.get('initial_balance', 10000.0)
        self.max_position_size_pct = account_config.get('max_position_size', 0.1)
        self.max_leverage = account_config.get('max_leverage', 3.0)
        self.max_total_position_pct = account_config.get('max_total_position', 0.3)

        # Emergency triggers
        emergency_config = config.get('emergency', {})
        self.max_loss_usd = emergency_config.get('triggers', {}).get('max_loss_usd', 500)
        self.max_consecutive_losses = emergency_config.get('triggers', {}).get('max_consecutive_losses', 5)
        self.api_error_threshold = emergency_config.get('triggers', {}).get('api_error_threshold', 3)

        # State tracking
        self.state = RiskState.ACTIVE
        self.daily_stats = self._init_daily_stats()
        self.trade_history: List[TradeRecord] = []
        self.cooldown_until: Optional[float] = None
        self.halt_until: Optional[float] = None
        self.last_heartbeat = time.time()
        self.api_error_count = 0
        self.emergency_stop_triggered = False

        # Current position tracking
        self.current_position = 0.0
        self.entry_price = 0.0
        self.position_value = 0.0

        logger.info("PaperRiskManager initialized")
        logger.info(f"  Max daily loss: {self.max_daily_loss_pct*100}%")
        logger.info(f"  Max drawdown: {self.max_drawdown_pct*100}%")
        logger.info(f"  Max position size: {self.max_position_size_pct*100}%")
        logger.info(f"  Max leverage: {self.max_leverage}x")

    def _init_daily_stats(self) -> DailyStats:
        """Initialize daily statistics."""
        today = datetime.utcnow().strftime('%Y-%m-%d')
        return DailyStats(
            date=today,
            starting_balance=self.initial_balance,
            current_balance=self.initial_balance,
            peak_balance=self.initial_balance
        )

    def _send_alert(self, level: str, message: str) -> None:
        """Send alert through callback."""
        alert_msg = f"[{level}] {message}"
        logger.log(
            logging.CRITICAL if level == "CRITICAL" else
            logging.ERROR if level == "ERROR" else
            logging.WARNING if level == "WARNING" else
            logging.INFO,
            message
        )
        if self.alert_callback:
            try:
                self.alert_callback(alert_msg)
            except Exception as e:
                logger.error(f"Alert callback failed: {e}")

    def update_heartbeat(self) -> None:
        """Update heartbeat timestamp."""
        self.last_heartbeat = time.time()

    def check_kill_switch(self, network_latency_ms: float) -> bool:
        """
        Check if kill switch should be triggered.

        Args:
            network_latency_ms: Current network latency in milliseconds

        Returns:
            True if kill switch triggered (trading should stop)
        """
        time_since_heartbeat = time.time() - self.last_heartbeat

        if network_latency_ms > self.max_network_latency_ms:
            self._send_alert("CRITICAL",
                f"KILL SWITCH: Network latency {network_latency_ms:.1f}ms exceeds {self.max_network_latency_ms}ms")
            self.state = RiskState.EMERGENCY
            return True

        if time_since_heartbeat > self.heartbeat_timeout_sec:
            self._send_alert("CRITICAL",
                f"KILL SWITCH: Heartbeat timeout {time_since_heartbeat:.1f}s exceeds {self.heartbeat_timeout_sec}s")
            self.state = RiskState.EMERGENCY
            return True

        return False

    def check_fat_finger(self, order_price: float, market_price: float) -> bool:
        """
        Check for fat finger (unreasonable price deviation).

        Args:
            order_price: Proposed order price
            market_price: Current market price

        Returns:
            True if order is valid, False if rejected
        """
        if market_price <= 0:
            return False

        deviation = abs(order_price - market_price) / market_price
        if deviation > self.max_price_deviation_pct:
            self._send_alert("WARNING",
                f"FAT FINGER: Order price {order_price:.2f} deviates {deviation*100:.2f}% from market {market_price:.2f}")
            return False

        return True

    def check_pre_trade_limits(self, required_margin: float, current_price: float) -> Dict[str, Any]:
        """
        Comprehensive pre-trade risk check.

        Args:
            required_margin: Required margin for the trade
            current_price: Current market price

        Returns:
            Dict with 'approved' boolean and 'reasons' list
        """
        result = {"approved": True, "reasons": [], "risk_score": 0.0}

        # Check state
        if self.state == RiskState.EMERGENCY:
            result["approved"] = False
            result["reasons"].append("System in emergency state")
            return result

        if self.state == RiskState.HALTED:
            if self.halt_until and time.time() < self.halt_until:
                result["approved"] = False
                result["reasons"].append(f"System halted until {datetime.fromtimestamp(self.halt_until)}")
                return result
            else:
                self.state = RiskState.ACTIVE
                logger.info("Risk halt expired, resuming trading")

        if self.state == RiskState.COOLDOWN:
            if self.cooldown_until and time.time() < self.cooldown_until:
                result["approved"] = False
                result["reasons"].append(f"Cooldown until {datetime.fromtimestamp(self.cooldown_until)}")
                return result
            else:
                self.state = RiskState.ACTIVE
                logger.info("Cooldown expired, resuming trading")

        # Check daily trade limit
        if self.daily_stats.trades >= self.max_daily_trades:
            result["approved"] = False
            result["reasons"].append(f"Daily trade limit reached ({self.max_daily_trades})")

        # Check daily loss limit
        daily_loss = self.daily_stats.daily_pnl_pct
        if daily_loss < -self.max_daily_loss_pct:
            result["approved"] = False
            result["reasons"].append(f"Daily loss limit reached ({daily_loss*100:.2f}%)")
            self._trigger_halt("daily_loss_limit")

        # Check drawdown
        drawdown = self.daily_stats.drawdown
        if drawdown >= self.max_drawdown_pct:
            result["approved"] = False
            result["reasons"].append(f"Max drawdown reached ({drawdown*100:.2f}%)")
            self._trigger_halt("max_drawdown")

        # Check absolute loss
        absolute_loss = self.daily_stats.starting_balance - self.daily_stats.current_balance
        if absolute_loss >= self.max_loss_usd:
            result["approved"] = False
            result["reasons"].append(f"Max loss USD reached (${absolute_loss:.2f})")
            self._trigger_emergency("max_loss_usd")

        # Check position size
        max_allowed_margin = self.daily_stats.current_balance * self.max_position_size_pct
        if required_margin > max_allowed_margin:
            result["approved"] = False
            result["reasons"].append(
                f"Position size {required_margin:.2f} exceeds limit {max_allowed_margin:.2f}")

        # Check total exposure
        current_exposure = abs(self.current_position) * current_price
        max_exposure = self.daily_stats.current_balance * self.max_total_position_pct
        if current_exposure + required_margin > max_exposure:
            result["approved"] = False
            result["reasons"].append(
                f"Total exposure would exceed {self.max_total_position_pct*100}% of portfolio")

        # Calculate risk score
        if not result["approved"]:
            result["risk_score"] = 1.0
        else:
            result["risk_score"] = self._calculate_risk_score(required_margin)

        return result

    def _calculate_risk_score(self, position_size: float) -> float:
        """Calculate risk score (0-1, higher is riskier)."""
        score = 0.0

        # Position size contribution
        max_pos = self.daily_stats.current_balance * self.max_position_size_pct
        score += min(position_size / max_pos, 1.0) * 0.3

        # Daily loss contribution
        daily_loss_pct = abs(min(self.daily_stats.daily_pnl_pct, 0))
        score += min(daily_loss_pct / self.max_daily_loss_pct, 1.0) * 0.3

        # Consecutive losses contribution
        score += min(self.daily_stats.consecutive_losses / self.max_consecutive_losses, 1.0) * 0.2

        # Drawdown contribution
        score += min(self.daily_stats.drawdown / self.max_drawdown_pct, 1.0) * 0.2

        return min(score, 1.0)

    def record_trade(self, trade: TradeRecord) -> None:
        """
        Record a completed trade and update statistics.

        Args:
            trade: Completed trade record
        """
        self.trade_history.append(trade)
        self.daily_stats.trades += 1

        # Update balance
        self.daily_stats.current_balance += trade.pnl
        self.daily_stats.total_pnl += trade.pnl
        self.daily_stats.update_peak()

        # Update win/loss stats
        if trade.pnl >= 0:
            self.daily_stats.wins += 1
            self.daily_stats.consecutive_losses = 0
        else:
            self.daily_stats.losses += 1
            self.daily_stats.consecutive_losses += 1
            self.daily_stats.max_consecutive_losses = max(
                self.daily_stats.max_consecutive_losses,
                self.daily_stats.consecutive_losses
            )

            # Trigger cooldown after loss
            self._trigger_cooldown()

            # Check consecutive loss emergency
            if self.daily_stats.consecutive_losses >= self.max_consecutive_losses:
                self._trigger_emergency("consecutive_losses")

        # Update drawdown
        current_drawdown = (self.daily_stats.peak_balance - self.daily_stats.current_balance) / self.daily_stats.peak_balance
        self.daily_stats.max_drawdown = max(self.daily_stats.max_drawdown, current_drawdown)

        logger.info(
            f"Trade recorded: {trade.side} {trade.amount:.6f} @ {trade.entry_price:.2f} -> "
            f"PnL: ${trade.pnl:.2f} ({trade.pnl_pct*100:.2f}%)"
        )

    def update_position(self, position: float, entry_price: float, current_price: float) -> None:
        """Update current position tracking."""
        self.current_position = position
        self.entry_price = entry_price
        self.position_value = abs(position) * current_price

    def mark_to_market(self, current_price: float) -> Dict[str, float]:
        """Calculate mark-to-market values."""
        unrealized_pnl = 0.0
        if self.current_position != 0 and self.entry_price > 0:
            unrealized_pnl = (current_price - self.entry_price) * self.current_position

        equity = self.daily_stats.current_balance + (self.current_position * current_price)

        return {
            "cash_balance": self.daily_stats.current_balance,
            "equity": equity,
            "position": self.current_position,
            "position_value": self.position_value,
            "unrealized_pnl": unrealized_pnl,
            "realized_pnl": self.daily_stats.total_pnl,
        }

    def _trigger_cooldown(self) -> None:
        """Trigger cooldown period after a loss."""
        self.state = RiskState.COOLDOWN
        self.cooldown_until = time.time() + self.cooldown_after_loss_sec
        logger.warning(f"Cooldown triggered for {self.cooldown_after_loss_sec}s")
        self._send_alert("WARNING",
            f"Cooldown triggered after loss. Trading paused for {self.cooldown_after_loss_sec}s")

    def _trigger_halt(self, reason: str) -> None:
        """Trigger trading halt."""
        self.state = RiskState.HALTED
        self.halt_until = time.time() + self.cooldown_after_halt_sec
        logger.error(f"Trading HALTED: {reason}")
        self._send_alert("ERROR",
            f"Trading HALTED: {reason}. Resume at {datetime.fromtimestamp(self.halt_until)}")

    def _trigger_emergency(self, reason: str) -> None:
        """Trigger emergency stop."""
        self.state = RiskState.EMERGENCY
        self.emergency_stop_triggered = True
        logger.critical(f"EMERGENCY STOP: {reason}")
        self._send_alert("CRITICAL",
            f"EMERGENCY STOP TRIGGERED: {reason}. Manual intervention required.")

    def increment_api_error(self) -> bool:
        """
        Increment API error counter and check threshold.

        Returns:
            True if emergency triggered
        """
        self.api_error_count += 1
        if self.api_error_count >= self.api_error_threshold:
            self._trigger_emergency("api_error_threshold")
            return True
        return False

    def reset_api_errors(self) -> None:
        """Reset API error counter."""
        self.api_error_count = 0

    def check_new_day(self) -> bool:
        """
        Check if it's a new trading day and reset daily stats if so.

        Returns:
            True if day was reset
        """
        today = datetime.utcnow().strftime('%Y-%m-%d')
        if today != self.daily_stats.date:
            # Log previous day's summary
            self._log_daily_summary()

            # Reset for new day
            self.daily_stats = DailyStats(
                date=today,
                starting_balance=self.daily_stats.current_balance,
                current_balance=self.daily_stats.current_balance,
                peak_balance=self.daily_stats.current_balance
            )

            # Reset state if not in emergency
            if self.state != RiskState.EMERGENCY:
                self.state = RiskState.ACTIVE
                self.cooldown_until = None
                self.halt_until = None

            logger.info(f"New trading day: {today}")
            return True
        return False

    def _log_daily_summary(self) -> None:
        """Log daily trading summary."""
        stats = self.daily_stats
        logger.info("=" * 60)
        logger.info("DAILY TRADING SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Date: {stats.date}")
        logger.info(f"Starting Balance: ${stats.starting_balance:,.2f}")
        logger.info(f"Ending Balance: ${stats.current_balance:,.2f}")
        logger.info(f"Total PnL: ${stats.total_pnl:,.2f} ({stats.daily_pnl_pct*100:.2f}%)")
        logger.info(f"Trades: {stats.trades} (Wins: {stats.wins}, Losses: {stats.losses})")
        logger.info(f"Win Rate: {stats.win_rate*100:.1f}%")
        logger.info(f"Max Drawdown: {stats.max_drawdown*100:.2f}%")
        logger.info(f"Max Consecutive Losses: {stats.max_consecutive_losses}")
        logger.info("=" * 60)

    def get_status(self) -> Dict[str, Any]:
        """Get current risk manager status."""
        return {
            "state": self.state.value,
            "daily_stats": {
                "date": self.daily_stats.date,
                "trades": self.daily_stats.trades,
                "wins": self.daily_stats.wins,
                "losses": self.daily_stats.losses,
                "win_rate": self.daily_stats.win_rate,
                "total_pnl": self.daily_stats.total_pnl,
                "daily_pnl_pct": self.daily_stats.daily_pnl_pct,
                "drawdown": self.daily_stats.drawdown,
                "max_drawdown": self.daily_stats.max_drawdown,
                "consecutive_losses": self.daily_stats.consecutive_losses,
            },
            "current_position": self.current_position,
            "entry_price": self.entry_price,
            "position_value": self.position_value,
            "cooldown_remaining": max(0, (self.cooldown_until or 0) - time.time()) if self.state == RiskState.COOLDOWN else 0,
            "halt_remaining": max(0, (self.halt_until or 0) - time.time()) if self.state == RiskState.HALTED else 0,
            "api_error_count": self.api_error_count,
            "emergency_triggered": self.emergency_stop_triggered,
        }

    def force_resume(self) -> bool:
        """
        Force resume trading (clears halt/cooldown, not emergency).

        Returns:
            True if resumed successfully
        """
        if self.state == RiskState.EMERGENCY:
            logger.error("Cannot force resume from emergency state")
            return False

        self.state = RiskState.ACTIVE
        self.cooldown_until = None
        self.halt_until = None
        logger.info("Trading force resumed")
        return True

    def clear_emergency(self) -> bool:
        """
        Clear emergency state (requires manual confirmation).

        Returns:
            True if emergency cleared
        """
        if self.state != RiskState.EMERGENCY:
            return True

        # Reset emergency state
        self.state = RiskState.ACTIVE
        self.emergency_stop_triggered = False
        self.api_error_count = 0
        self.cooldown_until = None
        self.halt_until = None
        logger.info("Emergency state cleared - trading resumed")
        self._send_alert("INFO", "Emergency state cleared - trading resumed")
        return True

    def save_state(self, filepath: str) -> None:
        """Save risk manager state to file."""
        state = {
            "state": self.state.value,
            "daily_stats": {
                "date": self.daily_stats.date,
                "starting_balance": self.daily_stats.starting_balance,
                "current_balance": self.daily_stats.current_balance,
                "trades": self.daily_stats.trades,
                "wins": self.daily_stats.wins,
                "losses": self.daily_stats.losses,
                "total_pnl": self.daily_stats.total_pnl,
                "max_drawdown": self.daily_stats.max_drawdown,
                "peak_balance": self.daily_stats.peak_balance,
                "consecutive_losses": self.daily_stats.consecutive_losses,
                "max_consecutive_losses": self.daily_stats.max_consecutive_losses,
            },
            "current_position": self.current_position,
            "entry_price": self.entry_price,
            "trade_history": [
                {
                    "timestamp": t.timestamp,
                    "side": t.side,
                    "entry_price": t.entry_price,
                    "exit_price": t.exit_price,
                    "amount": t.amount,
                    "pnl": t.pnl,
                    "pnl_pct": t.pnl_pct,
                    "reason": t.reason,
                }
                for t in self.trade_history[-100:]  # Keep last 100 trades
            ],
            "cooldown_until": self.cooldown_until,
            "halt_until": self.halt_until,
            "emergency_triggered": self.emergency_stop_triggered,
        }

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2)
        logger.debug(f"Risk state saved to {filepath}")

    def load_state(self, filepath: str) -> bool:
        """Load risk manager state from file."""
        if not os.path.exists(filepath):
            return False

        try:
            with open(filepath, 'r') as f:
                state = json.load(f)

            self.state = RiskState(state.get("state", "active"))
            self.emergency_stop_triggered = state.get("emergency_triggered", False)
            self.cooldown_until = state.get("cooldown_until")
            self.halt_until = state.get("halt_until")
            self.current_position = state.get("current_position", 0.0)
            self.entry_price = state.get("entry_price", 0.0)

            stats = state.get("daily_stats", {})
            self.daily_stats = DailyStats(
                date=stats.get("date", datetime.utcnow().strftime('%Y-%m-%d')),
                starting_balance=stats.get("starting_balance", self.initial_balance),
                current_balance=stats.get("current_balance", self.initial_balance),
                trades=stats.get("trades", 0),
                wins=stats.get("wins", 0),
                losses=stats.get("losses", 0),
                total_pnl=stats.get("total_pnl", 0.0),
                max_drawdown=stats.get("max_drawdown", 0.0),
                peak_balance=stats.get("peak_balance", self.initial_balance),
                consecutive_losses=stats.get("consecutive_losses", 0),
                max_consecutive_losses=stats.get("max_consecutive_losses", 0),
            )

            # Restore trade history
            for t in state.get("trade_history", []):
                self.trade_history.append(TradeRecord(
                    timestamp=t["timestamp"],
                    side=t["side"],
                    entry_price=t["entry_price"],
                    exit_price=t["exit_price"],
                    amount=t["amount"],
                    pnl=t["pnl"],
                    pnl_pct=t["pnl_pct"],
                    reason=t.get("reason", ""),
                ))

            logger.info(f"Risk state loaded from {filepath}")
            return True

        except Exception as e:
            logger.error(f"Failed to load risk state: {e}")
            return False


# Convenience function
def create_risk_manager(config_path: str = None, alert_callback: Callable = None) -> PaperRiskManager:
    """Create a risk manager from config file."""
    import yaml

    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            full_config = yaml.safe_load(f)
        risk_config = full_config.get('risk', {})
        account_config = full_config.get('account', {})
        emergency_config = full_config.get('emergency', {})

        # Merge configs
        config = {**risk_config}
        config['account'] = account_config
        config['emergency'] = emergency_config
    else:
        config = {}

    return PaperRiskManager(config, alert_callback)


if __name__ == "__main__":
    # Test the risk manager
    logging.basicConfig(level=logging.INFO)

    print("Testing PaperRiskManager...")

    config = {
        'stop_loss_pct': 0.02,
        'take_profit_pct': 0.04,
        'max_daily_loss_pct': 0.05,
        'max_daily_trades': 50,
        'max_drawdown_pct': 0.10,
        'cooldown_after_loss_sec': 60,
        'max_position_size': 0.1,
        'max_leverage': 3.0,
        'max_total_position': 0.3,
        'account': {
            'initial_balance': 10000.0,
        },
        'emergency': {
            'triggers': {
                'max_loss_usd': 500,
                'max_consecutive_losses': 5,
            }
        }
    }

    rm = PaperRiskManager(config)

    # Test kill switch
    assert not rm.check_kill_switch(100), "Normal latency should pass"
    assert rm.check_kill_switch(2000), "High latency should trigger kill switch"
    rm.state = RiskState.ACTIVE  # Reset

    # Test fat finger
    assert rm.check_fat_finger(85000, 85000), "Same price should pass"
    assert not rm.check_fat_finger(80000, 85000), "Large deviation should fail"

    # Test pre-trade limits
    result = rm.check_pre_trade_limits(500, 85000)
    assert result["approved"], "Small position should pass"
    print(f"Risk check result: {result}")

    # Test trade recording
    trade = TradeRecord(
        timestamp=time.time(),
        side="buy",
        entry_price=85000,
        exit_price=85500,
        amount=0.01,
        pnl=50,
        pnl_pct=0.005,
    )
    rm.record_trade(trade)
    print(f"Status after trade: {rm.get_status()}")

    print("\nPaperRiskManager tests passed!")
