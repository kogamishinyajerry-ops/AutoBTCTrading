"""
V13 Environment - Enhanced Multi-Timeframe Features
===================================================

Extends V12 with:
- Multi-timeframe trend alignment (5m, 15m, 1h)
- Order flow imbalance signals
- Advanced volatility regime detection
- VWAP deviation features

Observation Space: 30 * (15 base + 16 advanced) + 12 sentiment + 2 = 30 * 31 + 14 = 944
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import os
import sys
from collections import deque

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.core.analysis_engine import AnalysisBrain
from backend.core.features.multi_timeframe import AdvancedFeatureGenerator

class AutoBTCTradingEnvV13(gym.Env):
    """
    v13.0 "Multi-Alpha" Environment.

    Features:
    - All V12 features (trailing stop, time decay, CVaR)
    - Multi-timeframe trend alignment (5m, 15m, 1h)
    - Order flow imbalance signals
    - ATR percentile regime detection
    - VWAP deviation features

    Signal Matrix: 31 dimensions (15 base + 16 advanced)
    """

    metadata = {'render_modes': ['human']}

    def __init__(self, df: pd.DataFrame, initial_balance=100000.0, seq_len=30,
                 commission=0.0004, max_leverage=10.0, sentiment_features=None,
                 use_advanced_features=True):
        super(AutoBTCTradingEnvV13, self).__init__()

        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.seq_len = seq_len
        self.commission = commission
        self.max_leverage = max_leverage
        self.use_advanced_features = use_advanced_features

        self.brain = AnalysisBrain()
        self.advanced_features = AdvancedFeatureGenerator() if use_advanced_features else None

        # Signal dimensions
        self.n_base_signals = 15  # From AnalysisBrain
        self.n_advanced_signals = 16  # From AdvancedFeatureGenerator
        self.n_signals = self.n_base_signals + (self.n_advanced_signals if use_advanced_features else 0)
        self.n_sentiment = 12

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.sentiment_features = sentiment_features if sentiment_features is not None else np.zeros(12, dtype=np.float32)

        self.signal_buffer = deque(maxlen=self.seq_len)

        # Observation shape: (seq_len * n_signals) + n_sentiment + 2
        obs_shape = (self.seq_len * self.n_signals + self.n_sentiment + 2, )
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32)

        self.current_step = 0
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance

        self.position = 0.0
        self.prev_action = 0.0
        self.steps_since_last_trade = 0
        self.min_hold_steps = 1

        # Trailing Stop State
        self.entry_price = 0.0
        self.max_unrealized_roi = 0.0
        self.trailing_stop_threshold = 0.015  # 1.5% trailing stop

        self.pnl_history = deque(maxlen=100)

        # ATR tracking for volatility regime
        self.atr_values = deque(maxlen=100)
        self.current_atr = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        self.position = 0.0
        self.prev_action = 0.0
        self.steps_since_last_trade = 99
        self.entry_price = 0.0
        self.max_unrealized_roi = 0.0
        self.signal_buffer.clear()
        self.pnl_history.clear()
        self.atr_values.clear()
        self.current_atr = 0.0

        # Reset feature generators
        self.brain = AnalysisBrain()
        if self.advanced_features:
            self.advanced_features.reset()

        max_start = len(self.df) - 100
        warmup_needed = 60 + self.seq_len
        if max_start <= warmup_needed:
            self.current_step = warmup_needed
        else:
            self.current_step = self.np_random.integers(warmup_needed, max_start)

        # Warmup
        for i in range(self.current_step - warmup_needed, self.current_step):
            row = self.df.iloc[i].to_dict()
            mock_ob = {'bids': [[row['low'], 1.0]], 'asks': [[row['high'], 1.0]]}

            # Base signals
            sigs, _, _ = self.brain.generate_composite_score(row, mock_ob, [])

            # Advanced features
            if self.use_advanced_features and self.advanced_features:
                advanced = self._compute_advanced_features(row, i)
                sigs = np.concatenate([sigs, advanced])

            if i >= self.current_step - self.seq_len:
                self.signal_buffer.append(sigs)

        return self._next_observation(), {}

    def _compute_advanced_features(self, row: dict, step: int) -> np.ndarray:
        """Compute advanced feature vector."""
        if not self.advanced_features:
            return np.zeros(self.n_advanced_signals, dtype=np.float32)

        # Get price data
        close = float(row.get('close', 0))
        high = float(row.get('high', close))
        low = float(row.get('low', close))
        volume = float(row.get('volume', 0))

        # Calculate ATR
        if step > 0:
            prev_row = self.df.iloc[step - 1].to_dict()
            prev_close = float(prev_row.get('close', close))
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            self.current_atr = 0.9 * self.current_atr + 0.1 * tr if self.current_atr > 0 else tr
            self.atr_values.append(self.current_atr)
        else:
            self.current_atr = high - low

        # Mock order book (use high/low as bid/ask)
        bids = [[low, volume * 0.5]]  # Mock bid
        asks = [[high, volume * 0.5]]  # Mock ask

        # Generate advanced features
        features = self.advanced_features.generate(
            price_1m=close,
            high=high,
            low=low,
            close=close,
            volume=volume,
            atr=self.current_atr,
            bids=bids,
            asks=asks,
            # Higher timeframe prices (use same for now, will be updated by data feeder)
            price_5m=close,
            price_15m=close,
            price_1h=close,
        )

        return features.astype(np.float32)

    def _next_observation(self):
        current_row = self.df.iloc[self.current_step].to_dict()
        mock_ob = {'bids': [[current_row['low'], 1.0]], 'asks': [[current_row['high'], 1.0]]}

        # Base signals
        base_signals, _, _ = self.brain.generate_composite_score(current_row, mock_ob, [])

        # Advanced features
        if self.use_advanced_features and self.advanced_features:
            advanced = self._compute_advanced_features(current_row, self.current_step)
            signals = np.concatenate([base_signals, advanced])
        else:
            signals = base_signals

        self.signal_buffer.append(signals)
        seq_obs = np.array(self.signal_buffer, dtype=np.float32).flatten()

        senti_obs = self.sentiment_features.astype(np.float32)
        normalized_leverage = self.position / self.max_leverage
        account_obs = np.array([normalized_leverage, (self.net_worth / self.initial_balance) - 1.0], dtype=np.float32)

        return np.concatenate([seq_obs, senti_obs, account_obs])

    def step(self, action):
        # Action Smoothing
        smooth_action = 0.4 * self.prev_action + 0.6 * float(action[0])
        self.prev_action = smooth_action

        target_leverage = smooth_action * self.max_leverage
        current_price = self.df['close'].iloc[self.current_step]

        position_change_leverage = target_leverage - self.position

        # Min hold constraint
        if abs(position_change_leverage) > 0.1 and self.steps_since_last_trade < self.min_hold_steps:
            target_leverage = self.position
            position_change_leverage = 0.0

        # Transaction costs
        notional_volume_traded = abs(position_change_leverage) * self.net_worth
        fee = notional_volume_traded * self.commission
        slippage = notional_volume_traded * 0.0002
        self.net_worth -= (fee + slippage)

        # Track entry price for trailing stop
        if abs(position_change_leverage) > 0.5 and (self.position * target_leverage <= 0 or abs(self.position) < 0.1):
            self.entry_price = current_price
            self.max_unrealized_roi = 0.0

        self.position = target_leverage
        if abs(position_change_leverage) > 0.1:
            self.steps_since_last_trade = 0
        else:
            self.steps_since_last_trade += 1

        self.current_step += 1
        next_price = self.df['close'].iloc[self.current_step]

        price_change_pct = (next_price - current_price) / current_price
        holding_cost = abs(self.position) * self.net_worth * 0.0000002

        step_pnl = self.position * self.net_worth * price_change_pct - holding_cost
        self.net_worth += step_pnl
        self.max_net_worth = max(self.max_net_worth, self.net_worth)

        self.pnl_history.append(step_pnl / self.net_worth)

        # Calculate trailing stop metrics
        unrealized_roi = 0.0
        if abs(self.position) > 0.1 and self.entry_price > 0:
            direction = 1.0 if self.position > 0 else -1.0
            unrealized_pct = (next_price - self.entry_price) / self.entry_price
            unrealized_roi = direction * abs(self.position) * unrealized_pct
            self.max_unrealized_roi = max(self.max_unrealized_roi, unrealized_roi)

        # ========================================
        # Reward Shaping (Enhanced V13)
        # ========================================

        # 1. Base PnL Reward
        pnl_reward = (step_pnl / self.initial_balance) * 250.0

        # 2. Drawdown Penalty
        drawdown_penalty = -((self.max_net_worth - self.net_worth) / self.max_net_worth) * 25.0

        # 3. CVaR (Tail Risk Penalty)
        cvar_reward = 0
        if len(self.pnl_history) >= 20:
            tail_losses = sorted(list(self.pnl_history))[:5]
            avg_tail_loss = np.mean(tail_losses)
            if avg_tail_loss < -0.005:
                cvar_reward = avg_tail_loss * 200.0

        # 4. Sniper Reward: Trailing Stop & Time Decay
        sniper_reward = 0.0

        # Time decay penalty
        if abs(self.position) > 0.1:
            sniper_reward -= 0.001 * self.steps_since_last_trade

        # Trailing Stop mechanism
        if self.max_unrealized_roi >= self.trailing_stop_threshold:
            if unrealized_roi < 0.005:
                sniper_reward -= 5.0
                self.max_unrealized_roi = 0.0
            elif abs(self.position) < 0.1:
                sniper_reward += 10.0
                self.entry_price = 0.0
                self.max_unrealized_roi = 0.0

        # 5. Multi-Timeframe Alignment Bonus (NEW in V13)
        mtf_bonus = 0.0
        if self.use_advanced_features and self.advanced_features:
            # Get alignment score from last computed features
            mtf_state = self.advanced_features.mtf
            alignment = getattr(mtf_state, '_last_alignment', 0.0)

            # Reward trading with the trend
            if abs(self.position) > 0.1:
                if np.sign(self.position) == np.sign(alignment) and abs(alignment) > 0.3:
                    mtf_bonus = alignment * self.position * 0.5

        # 6. Volatility Regime Adjustment (NEW in V13)
        vol_adjustment = 0.0
        if len(self.atr_values) >= 20:
            atr_percentile = sum(1 for a in self.atr_values if a <= self.current_atr) / len(self.atr_values)

            # Reduce position size in high volatility
            if atr_percentile > 0.8 and abs(self.position) > 5.0:
                vol_adjustment = -0.01  # Small penalty for overtrading in high vol

        step_reward = pnl_reward + drawdown_penalty + cvar_reward + sniper_reward + mtf_bonus + vol_adjustment

        # Liquidation check
        notional_size = abs(self.position) * self.net_worth
        maintenance_margin_required = notional_size * 0.005

        terminated = False
        if self.net_worth <= maintenance_margin_required or self.net_worth <= self.initial_balance * 0.1:
            terminated = True
            step_reward -= 2000.0

        truncated = self.current_step >= len(self.df) - 1

        return self._next_observation(), step_reward, terminated, truncated, {
            'net_worth': self.net_worth,
            'leverage': self.position,
            'atr_percentile': sum(1 for a in self.atr_values if a <= self.current_atr) / len(self.atr_values) if self.atr_values else 0.5,
        }


if __name__ == "__main__":
    # Quick test
    print("Testing V13 Environment...")

    # Generate synthetic data
    np.random.seed(42)
    n = 1000
    timestamps = pd.date_range("2026-01-01", periods=n, freq="1min")
    returns = np.random.normal(0.00001, 0.001, n)
    prices = 85000 * np.exp(np.cumsum(returns))

    df = pd.DataFrame({
        'timestamp': timestamps,
        'open': prices * (1 + np.random.normal(0, 0.0001, n)),
        'high': prices * (1 + np.abs(np.random.normal(0, 0.0002, n))),
        'low': prices * (1 - np.abs(np.random.normal(0, 0.0002, n))),
        'close': prices,
        'volume': np.random.lognormal(5, 1, n),
    })

    env = AutoBTCTradingEnvV13(df, use_advanced_features=True)
    obs, _ = env.reset()

    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")
    print(f"Signal dimensions: {env.n_signals}")

    # Take a few steps
    for i in range(10):
        action = np.array([0.5])  # Long position
        obs, reward, done, truncated, info = env.step(action)
        if done or truncated:
            break

    print(f"\nFinal equity: ${env.net_worth:,.2f}")
    print(f"Total steps: {env.current_step}")
    print("V13 Environment test passed!")
