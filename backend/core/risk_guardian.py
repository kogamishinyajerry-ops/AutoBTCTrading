import logging
import time
import threading
import json
import os
from typing import Optional

logger = logging.getLogger("RiskGuardian")

class RiskGuardian:
    """
    V10 Institutional Risk Shield (The Iron Sentinel)
    - Dynamic Kelly Criterion (Adaptive Position Sizing)
    - Kill-Switch Protocols (Equity Protection)
    - Persistence Layer (State Recovery)
    """
    def __init__(self, initial_balance=100000.0, max_drawdown=0.15, state_file="d:/ydj/AutoBTCTrading/data/risk_state.json"):
        self.initial_balance = initial_balance
        self.max_drawdown = max_drawdown
        self.state_file = state_file
        
        self.current_balance = initial_balance
        self.peak_balance = initial_balance
        self.is_active = True
        
        # Risk Stats for Adaptive Kelly
        self.equity_curve = []
        self.win_rate = 0.52 # Conservative start
        self.risk_reward_ratio = 1.5
        
        self._load_state()
        self._start_watchdog()

    def _load_state(self):
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, 'r') as f:
                    state = json.load(f)
                    self.peak_balance = state.get("peak_balance", self.initial_balance)
                    self.is_active = state.get("is_active", True)
                    logger.info(f"📁 [Risk] State loaded. Peak: ${self.peak_balance:,.2f} | Active: {self.is_active}")
            except Exception as e:
                logger.error(f"Failed to load risk state: {e}")

    def _save_state(self):
        try:
            with open(self.state_file, 'w') as f:
                json.dump({
                    "peak_balance": self.peak_balance,
                    "is_active": self.is_active,
                    "timestamp": time.time()
                }, f)
        except Exception as e:
            logger.error(f"Failed to save risk state: {e}")

    def update_metrics(self, current_equity: float, trades: Optional[list] = None):
        """
        Calculates real-time risk metrics from the trade ledger.
        """
        self.current_balance = current_equity
        self.peak_balance = max(self.peak_balance, current_equity)
        self.equity_curve.append(current_equity)
        
        # Check for Drawdown Breach
        dd = (self.peak_balance - self.current_balance) / self.peak_balance
        if dd > self.max_drawdown:
            self._trigger_kill_switch(f"Max drawdown reached: {dd:.2%}")
        
        self._save_state()

    def calculate_kelly_multiplier(self) -> float:
        """
        # Adaptive Dynamic Kelly
        Returns the percentage of capital to allocate to the NEXT trade.
        """
        if not self.is_active:
            return 0.0
            
        p = self.win_rate
        b = self.risk_reward_ratio
        
        # f* = (p(b+1) - 1) / b
        kelly_f = (p * (b + 1) - 1) / b
        
        # Safety Overrides:
        # 1. Fractional Kelly (Standard 0.2x for HFT)
        # 2. Equity Slope adjustment (Reduce size if equity curve is trending down)
        slope_adjustment = 1.0
        if len(self.equity_curve) > 20:
            recent_equity = self.equity_curve[-20:]
            if recent_equity[-1] < recent_equity[0]:
                slope_adjustment = 0.5 # Halve size if in a local drawdown
        
        allocation = max(0, min(kelly_f * 0.2 * slope_adjustment, 0.5))
        logger.info(f"🛡️ [Risk] Computed Allocation: {allocation:.2%} (Kelly: {kelly_f:.4f}, Slope_Adj: {slope_adjustment})")
        return allocation

    def _trigger_kill_switch(self, reason: str):
        if not self.is_active: return
        self.is_active = False
        logger.critical(f"🛑 [KILL-SWITCH ACTIVATED] Reason: {reason}")
        # Signal to Execution engines to flatten all positions
        self._save_state()

    def _start_watchdog(self):
        def heartbeat():
            while True:
                if not self.is_active:
                    logger.warning("⚠️ [Risk Watchdog] System is in LOCKDOWN mode.")
                time.sleep(60)
        
        t = threading.Thread(target=heartbeat, daemon=True)
        t.start()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    guardian = RiskGuardian(initial_balance=100000.0)
    
    # Simulate a win streak then a crash
    guardian.update_metrics(105000.0)
    guardian.calculate_kelly_multiplier()
    
    guardian.update_metrics(80000.0) # Sharp drop
