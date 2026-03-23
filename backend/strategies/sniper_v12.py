"""
Sniper V12 Strategy - Freqtrade-style Wrapper

This module wraps the existing V12 PPO Sniper model into the IStrategy interface.
It maintains compatibility with the existing service_brain architecture while
providing a clean strategy interface.

Key Components:
- PPO V12 Model Integration
- Genetic Signal Extraction
- Trailing Stop Logic
- Regime-Aware Execution
"""

import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

# Add paths for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))

sys.path.insert(0, project_root)

try:
    from backend.rl.env_v12 import AutoBTCTradingEnvV12
except ImportError:
    # For testing without the actual RL environment
    AutoBTCTradingEnvV12 = None

from backend.strategies.base_strategy import (
    IStrategy,
    StrategyConfig,
    SignalType,
    IndicatorSet,
    TradeSignal,
    register_strategy,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | SNIPER_V12 | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("SniperV12")


# ============================================================================
# Sniper V12 Strategy Configuration
# ============================================================================

@dataclass
class SniperV12Config(StrategyConfig):
    """
    Extended configuration for Sniper V12 Strategy.

    Attributes:
        model_path: Path to the V12 PPO model
        seq_len: Sequence length for temporal attention (default: 30)
        initial_balance: Initial account balance
        max_leverage: Maximum leverage
        commission: Trading commission rate
        trailing_stop_roi_threshold: ROI threshold to activate trailing stop (default: 1.5%)
        min_hold_steps: Minimum steps before allowing exit (default: 1)
    """
    model_path: str = ""
    seq_len: int = 30
    initial_balance: float = 100000.0
    max_leverage: float = 10.0
    commission: float = 0.0004
    trailing_stop_roi_threshold: float = 0.015
    min_hold_steps: int = 1

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, including V12-specific config."""
        base_dict = super().to_dict()
        base_dict.update({
            "model_path": self.model_path,
            "seq_len": self.seq_len,
            "initial_balance": self.initial_balance,
            "max_leverage": self.max_leverage,
            "commission": self.commission,
            "trailing_stop_roi_threshold": self.trailing_stop_roi_threshold,
            "min_hold_steps": self.min_hold_steps,
        })
        return base_dict


# ============================================================================
# Sniper V12 Strategy
# ============================================================================

class SniperV12Strategy(IStrategy):
    """
    Sniper V12 Strategy wrapper.

    This strategy wraps the production V12 PPO model with:
    - RL-based signal generation (PPO action)
    - Genetic signal blending
    - Trailing stop lock mechanism
    - Regime-aware execution

    Model: ppo_v12_sniper_production.zip
    Environment: AutoBTCTradingEnvV12 (15-dim signal matrix + 12-dim sentiment)
    """

    def __init__(self, config: SniperV12Config):
        """
        Initialize Sniper V12 Strategy.

        Args:
            config: Sniper V12 configuration
        """
        super().__init__(config)
        self.v12_config = config

        # Load PPO V12 Model
        self.model_path = config.model_path or self._get_default_model_path()
        self._load_model()

        # Initialize environment
        self.env: Optional[AutoBTCTradingEnvV12] = None
        self.obs: Optional[np.ndarray] = None
        self.last_timestamp_ms: int = 0

        # Trading state
        self.position: float = 0.0
        self.prev_action: float = 0.0
        self.steps_since_last_trade: int = 0

        # Sniper Trailing Stop State
        self.entry_price: float = 0.0
        self.max_unrealized_roi: float = 0.0

        # Signal tracking
        self.genetic_sig: float = 0.0
        self.current_reward: float = 0.0

        # Execution regime (from service_brain)
        self.execution_regime: str = "baseline"
        self.deployment_profile: str = "conservative"

    def _get_default_model_path(self) -> str:
        """Get default model path."""
        # Try production model first
        prod_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v12_sniper_production.zip"
        if os.path.exists(prod_path):
            return prod_path

        # Try project-relative path
        relative_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "..",
            "data",
            "models",
            "ppo_v12_sniper_production.zip"
        )
        if os.path.exists(relative_path):
            return relative_path

        raise FileNotFoundError(
            f"V12 Sniper model not found. Expected at: {prod_path}"
        )

    def _load_model(self) -> None:
        """Load the V12 PPO model."""
        logger.info(f"Loading V12 Sniper model from {self.model_path}")
        try:
            self.model = PPO.load(self.model_path)
            logger.info("V12 PPO model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load V12 model: {e}")
            raise

    # ========================================================================
    # IStrategy Implementation
    # ========================================================================

    async def populate_indicators(self, dataframe: pd.DataFrame) -> IndicatorSet:
        """
        Populate indicators for V12 Sniper.

        V12 uses the environment's signal buffer which contains
        15 technical signals + 12 sentiment features.

        Args:
            dataframe: OHLCV data

        Returns:
            IndicatorSet with V12-specific indicators
        """
        indicators = IndicatorSet()

        # Store reference dataframe for environment initialization
        indicators.set("dataframe", dataframe)

        # Basic technical indicators for fallback/analysis
        if len(dataframe) >= 20:
            indicators.set("sma_20", dataframe['close'].rolling(20).mean())
        if len(dataframe) >= 14:
            indicators.set("rsi_14", self._calculate_rsi(dataframe['close'], 14))

        # V12-specific indicators
        indicators.set("genetic_sig", self.genetic_sig)
        indicators.set("trailing_stop_active", self.max_unrealized_roi >= self.v12_config.trailing_stop_roi_threshold)
        indicators.set("current_position", self.position)
        indicators.set("max_unrealized_roi", self.max_unrealized_roi)

        return indicators

    async def populate_buy_trend(
        self,
        dataframe: pd.DataFrame,
        indicators: IndicatorSet
    ) -> List[TradeSignal]:
        """
        Generate buy signals using V12 PPO model.

        The V12 model outputs a continuous action in [-1, 1]:
        - Negative: Sell/Close position
        - Near 0: Hold
        - Positive: Buy/Open position

        Args:
            dataframe: OHLCV data with indicators
            indicators: Calculated indicator set

        Returns:
            List of buy signals
        """
        signals = []

        # Ensure environment is initialized
        if self.env is None:
            await self._initialize_environment(dataframe)

        # Get current price
        if len(dataframe) < 1:
            return []
        current_price = dataframe['close'].iloc[-1]

        # Run V12 inference
        action, _ = self.model.predict(self.obs, deterministic=True)
        action_value = float(action.item()) if hasattr(action, 'item') else float(action[0])

        # Update environment state
        self.obs, reward, _, _, info = self.env.step(action)
        self.current_reward = reward
        self.prev_action = action_value

        # Extract genetic signals (last 4 factors in signal buffer)
        if hasattr(self.env, 'signal_buffer') and len(self.env.signal_buffer) > 0:
            current_sigs = self.env.signal_buffer[-1]
            self.genetic_sig = float(np.mean(current_sigs[11:15]))
        else:
            self.genetic_sig = 0.0

        # Update trading state
        self.steps_since_last_trade += 1

        # Check trailing stop activation
        trailing_active = (
            abs(self.position) > 0 and
            self.max_unrealized_roi >= self.v12_config.trailing_stop_roi_threshold
        )

        # Generate buy signal based on V12 action
        # Action > 0.1 indicates BUY intent
        if action_value > 0.1:
            confidence = min((action_value + 1) / 2, 1.0)  # Normalize to [0, 1]

            signal = TradeSignal(
                signal_type=SignalType.BUY,
                symbol="BTC/USDT",
                price=current_price,
                confidence=confidence,
                reason=f"V12 PPO Action: {action_value:+.2f}",
                metadata={
                    "model_version": "ppo_v12_sniper_production",
                    "feature_version": "env_v12_runtime",
                    "action_value": action_value,
                    "genetic_sig": self.genetic_sig,
                    "trailing_stop_active": trailing_active,
                    "peak_roi": self.max_unrealized_roi,
                    "reward": self.current_reward,
                    "execution_regime": self.execution_regime,
                    "deployment_profile": self.deployment_profile,
                }
            )
            signals.append(signal)

        return signals

    async def populate_sell_trend(
        self,
        dataframe: pd.DataFrame,
        indicators: IndicatorSet
    ) -> List[TradeSignal]:
        """
        Generate sell signals using V12 PPO model.

        Args:
            dataframe: OHLCV data with indicators
            indicators: Calculated indicator set

        Returns:
            List of sell signals
        """
        signals = []

        if len(dataframe) < 1:
            return []

        current_price = dataframe['close'].iloc[-1]

        # Generate sell signal based on V12 action
        # Action < -0.1 indicates SELL intent
        action_value = self.prev_action

        if action_value < -0.1:
            confidence = min((1 - action_value) / 2, 1.0)

            rationale = f"V12 PPO Action: {action_value:+.2f}"
            if self.max_unrealized_roi >= self.v12_config.trailing_stop_roi_threshold:
                rationale += " | Sniper Lock: ON"

            signal = TradeSignal(
                signal_type=SignalType.SELL,
                symbol="BTC/USDT",
                price=current_price,
                confidence=confidence,
                reason=rationale,
                metadata={
                    "model_version": "ppo_v12_sniper_production",
                    "action_value": action_value,
                    "genetic_sig": self.genetic_sig,
                    "trailing_stop_active": self.max_unrealized_roi >= self.v12_config.trailing_stop_roi_threshold,
                    "peak_roi": self.max_unrealized_roi,
                    "execution_regime": self.execution_regime,
                }
            )
            signals.append(signal)

        return signals

    # ========================================================================
    # V12-Specific Methods
    # ========================================================================

    async def _initialize_environment(self, dataframe: pd.DataFrame) -> None:
        """
        Initialize the V12 trading environment.

        Args:
            dataframe: OHLCV data for warmup
        """
        logger.info("Initializing V12 environment with temporal buffer")

        # Ensure we have enough data
        warmup_needed = 60 + self.v12_config.seq_len
        if len(dataframe) < warmup_needed:
            logger.warning(
                f"Insufficient data for V12 warmup. "
                f"Need {warmup_needed}, have {len(dataframe)}"
            )

        # Initialize environment
        self.env = AutoBTCTradingEnvV12(
            df=dataframe.copy(),
            initial_balance=self.v12_config.initial_balance,
            seq_len=self.v12_config.seq_len,
            commission=self.v12_config.commission,
            max_leverage=self.v12_config.max_leverage,
        )

        # Reset and get initial observation
        self.obs, _ = self.env.reset()

        # Fast forward to end of data
        self.env.current_step = len(dataframe) - 1
        self.obs = self.env._next_observation()

        logger.info(f"V12 environment initialized. Obs shape: {self.obs.shape}")

    def update_position(self, position: float, entry_price: Optional[float] = None) -> None:
        """
        Update trading position state.

        Args:
            position: Current position (positive=long, negative=short, 0=flat)
            entry_price: Entry price if entering new position
        """
        old_position = self.position
        self.position = position

        if entry_price is not None:
            self.entry_price = entry_price

        # Reset steps if position changed
        if old_position != position:
            self.steps_since_last_trade = 0
            if abs(position) > 0:
                # Entering position
                self.max_unrealized_roi = 0.0
            else:
                # Exiting position
                self.max_unrealized_roi = 0.0

    def calculate_roi(self, current_price: float) -> float:
        """
        Calculate current ROI for the open position.

        Args:
            current_price: Current market price

        Returns:
            ROI ratio (e.g., 0.015 = 1.5%)
        """
        if self.position == 0 or self.entry_price == 0:
            return 0.0

        # ROI = (current - entry) / entry for long
        # ROI = (entry - current) / entry for short
        if self.position > 0:
            return (current_price - self.entry_price) / self.entry_price
        else:
            return (self.entry_price - current_price) / self.entry_price

    def update_max_roi(self, current_price: float) -> None:
        """
        Update the maximum realized ROI for trailing stop.

        Args:
            current_price: Current market price
        """
        current_roi = self.calculate_roi(current_price)
        if current_roi > self.max_unrealized_roi:
            self.max_unrealized_roi = current_roi

    @staticmethod
    def _calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
        """
        Calculate Relative Strength Index (RSI).

        Args:
            prices: Price series
            period: RSI period

        Returns:
            RSI series
        """
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    # ========================================================================
    # Signal Generation for Brain Service
    # ========================================================================

    async def generate_brain_signal(
        self,
        ohlcv: Dict[str, Any],
        orderbook: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Generate signal payload compatible with service_brain.

        This method produces the exact format expected by the existing
        brain service for publication to Redis.

        Args:
            ohlcv: OHLCV data dictionary
            orderbook: Order book data

        Returns:
            Signal payload dictionary
        """
        current_price = ohlcv.get("close", 0)

        # Get V12 action and genetic signals
        action, _ = self.model.predict(self.obs, deterministic=True)
        action_value = float(action.item()) if hasattr(action, 'item') else float(action[0])

        # Check trailing stop
        trailing_active = (
            abs(self.position) > 0 and
            self.max_unrealized_roi >= self.v12_config.trailing_stop_roi_threshold
        )

        # Build rationale
        rationale = f"V12 Genetic Output: {action_value:+.2f} | Sniper Lock: {'ON' if trailing_active else 'OFF'}"

        # Build signal payload (matching service_brain format)
        payload = {
            "schema_version": "1.0.0",
            "type": "tick",
            "signal_score": action_value,
            "current_price": current_price,
            "orderbook": orderbook,
            "explanation": f"V12 PPO Action: {action_value:+.2f}",
            "rationale": rationale,
            "timestamp": time.time(),
            "ohlcv": ohlcv,
            "model_version": "ppo_v12_sniper_production",
            "feature_version": "env_v12_runtime",
            "telemetry": {
                "genetic_sig": self.genetic_sig,
                "trailing_stop_active": trailing_active,
                "peak_roi": self.max_unrealized_roi,
                "reward": self.current_reward,
            }
        }

        return payload

    def set_execution_regime(self, regime: str) -> None:
        """
        Set the execution regime.

        Args:
            regime: Execution regime (baseline, volatile, etc.)
        """
        self.execution_regime = regime
        logger.info(f"Execution regime set to: {regime}")

    def set_deployment_profile(self, profile: str) -> None:
        """
        Set the deployment profile.

        Args:
            profile: Deployment profile (conservative, aggressive, etc.)
        """
        self.deployment_profile = profile
        logger.info(f"Deployment profile set to: {profile}")


# ============================================================================
# Register Strategy
# ============================================================================

register_strategy(SniperV12Strategy)


# ============================================================================
# Factory Function
# ============================================================================

def create_sniper_v12_strategy(
    model_path: Optional[str] = None,
    **kwargs
) -> SniperV12Strategy:
    """
    Factory function to create Sniper V12 strategy.

    Args:
        model_path: Optional path to V12 model
        **kwargs: Additional configuration parameters

    Returns:
        SniperV12Strategy instance
    """
    config = SniperV12Config(
        strategy_name="SniperV12",
        model_path=model_path or "",
        **kwargs
    )
    return SniperV12Strategy(config)


if __name__ == "__main__":
    # Test the Sniper V12 strategy
    import asyncio

    async def test_sniper_v12():
        print("Creating Sniper V12 Strategy...")

        # Create strategy
        strategy = create_sniper_v12_strategy(
            trailing_stop_roi_threshold=0.015,
            min_hold_steps=1
        )

        print(f"Strategy created: {strategy.config.strategy_name}")
        print(f"Model loaded: {strategy.model_path}")

        # Test with dummy data
        dummy_df = pd.DataFrame({
            'timestamp': range(200),
            'open': np.linspace(85000, 86000, 200),
            'high': np.linspace(85100, 86100, 200),
            'low': np.linspace(84900, 85900, 200),
            'close': np.linspace(85000, 86000, 200),
            'volume': np.random.uniform(0.5, 2.0, 200),
        })

        # Initialize environment
        await strategy._initialize_environment(dummy_df)

        # Generate signals
        signals = await strategy.generate_signals(dummy_df)

        print(f"\nGenerated {len(signals)} signals:")
        for sig in signals:
            print(f"  {sig.signal_type.value} @ ${sig.price:.2f} "
                  f"(conf={sig.confidence:.2f}): {sig.reason}")

    asyncio.run(test_sniper_v12())
