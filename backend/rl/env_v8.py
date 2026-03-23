import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.core.analysis_engine import AnalysisBrain

class AutoBTCTradingEnvV8(gym.Env):
    """
    v8.0 "Alpha Expansion" Environment for AutoBTCTrading.
    Optimized for high-speed RL training with the 11-dimensional Alpha Matrix.
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, df: pd.DataFrame, initial_balance=100000.0, lookback_window_size=30, commission=0.00015, sentiment_features=None):
        super(AutoBTCTradingEnvV8, self).__init__()

        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.lookback_window_size = lookback_window_size
        self.commission = commission
        
        # Initialize the predictive brain
        self.brain = AnalysisBrain()

        # Features
        self.features = ['open', 'high', 'low', 'close', 'volume']
        self.n_features = len(self.features)
        self.n_signals = 11 # [Trend, RSI, OIB, CVD, BB, VWAP, Senti, MicroPrice, Liq, Funding, Whale]
        self.n_sentiment = 12
        
        # Action space: Target position [-1.0, 1.0]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self.sentiment_features = sentiment_features if sentiment_features is not None else np.zeros(12, dtype=np.float32)
        
        # Observation space shape:
        # (Lookback * OHLCV) + 11 Alpha Signals + 12 Macro Sentiment + 2 Account Vars
        # 30 * 5 = 150 + 11 + 12 + 2 = 175
        obs_shape = (self.lookback_window_size * self.n_features + self.n_signals + self.n_sentiment + 2, )
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32)

        self.current_step = 0
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        self.position = 0.0
        self.returns_history = []
        self.steps_since_last_trade = 0
        self.min_hold_steps = 3
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        self.position = 0.0
        self.returns_history = []
        self.steps_since_last_trade = 99
        
        # Random start point
        max_start = len(self.df) - 100
        if max_start <= self.lookback_window_size + 60:
            self.current_step = self.lookback_window_size + 60
        else:
            self.current_step = self.np_random.integers(self.lookback_window_size + 60, max_start)
        
        # Reset Brain and Warm up
        self.brain = AnalysisBrain()
        # Warm up brain state with the 60 steps prior to current_step
        for i in range(self.current_step - 60, self.current_step):
            row = self.df.iloc[i].to_dict()
            self.brain.ingest_3s_candle(row)
        
        return self._next_observation(), {}

    def _next_observation(self):
        # 1. Raw OHLCV Window (already normalized in v7 style)
        frame = self.df.loc[self.current_step - self.lookback_window_size + 1: self.current_step]
        base_price = frame['close'].iloc[0]
        norm_frame = frame[self.features].copy()
        for col in ['open', 'high', 'low', 'close']:
            norm_frame[col] = (norm_frame[col] - base_price) / (base_price + 1e-8)
        
        vol_mean = norm_frame['volume'].mean()
        if vol_mean > 0:
            norm_frame['volume'] = norm_frame['volume'] / vol_mean
        
        ohlcv_obs = norm_frame.values.flatten().astype(np.float32)
        
        # 2. Get 11-dim Alpha Signals from pre-warmed brain
        # We need mock orderbook/trades because we are in historical 1m mode without L2 data
        current_row = self.df.iloc[self.current_step].to_dict()
        mock_ob = {'bids': [[current_row['close'], 1.0]], 'asks': [[current_row['close']*1.0001, 1.0]]}
        
        # Extract individual alpha components
        signals = [
            self.brain.calc_trend_velocity(),
            self.brain.calc_rsi(),
            self.brain.calc_order_imbalance(mock_ob),
            0.0, # CVD Proxy
            self.brain.calc_bollinger_bands(),
            self.brain.calc_vwap(),
            self.brain.get_ai_sentiment(),
            self.brain.calc_microprice(mock_ob),
            self.brain.calc_liquidation_pressure(),
            self.brain.calc_funding_delta(),
            self.brain.calc_whale_concentration()
        ]
        signal_obs = np.array(signals, dtype=np.float32)
        
        # 3. Macro Sentiment & Account
        senti_obs = self.sentiment_features.astype(np.float32)
        account_obs = np.array([self.position, (self.net_worth / self.initial_balance) - 1.0], dtype=np.float32)
        
        return np.concatenate([ohlcv_obs, signal_obs, senti_obs, account_obs])

    def step(self, action):
        target_position = float(action[0])
        current_price = self.df['close'].iloc[self.current_step]
        
        # Minimum hold time enforcement
        position_change = target_position - self.position
        if abs(position_change) > 0.05 and self.steps_since_last_trade < self.min_hold_steps:
            target_position = self.position
            position_change = 0.0
            
        # V8 Industrial Cost Model: Fee + Dynamic Slippage (simulated)
        fee = abs(position_change) * self.net_worth * self.commission
        slippage = abs(position_change) * self.net_worth * 0.0003 # 3bps slippage
        self.net_worth -= (fee + slippage)
        
        self.position = target_position
        if abs(position_change) > 0.05:
            self.steps_since_last_trade = 0
        else:
            self.steps_since_last_trade += 1
            
        self.current_step += 1
        next_price = self.df['close'].iloc[self.current_step]
        
        # PnL Calculation
        price_change_pct = (next_price - current_price) / current_price
        step_pnl = self.position * self.net_worth * price_change_pct
        self.net_worth += step_pnl
        self.max_net_worth = max(self.max_net_worth, self.net_worth)
        
        # Ingest current step into brain for next observation
        self.brain.ingest_3s_candle(self.df.iloc[self.current_step].to_dict())
        
        # Reward Function V8: Alpha-Alignment
        pnl_reward = step_pnl / self.initial_balance * 100.0
        drawdown_penalty = -((self.max_net_worth - self.net_worth) / self.max_net_worth) * 20.0
        turnover_penalty = -abs(position_change) * 2.0
        
        step_reward = pnl_reward + drawdown_penalty + turnover_penalty
        
        terminated = self.net_worth <= self.initial_balance * 0.2
        truncated = self.current_step >= len(self.df) - 1
        
        return self._next_observation(), step_reward, terminated, truncated, {'net_worth': self.net_worth}

    def render(self):
        print(f"V8 Step: {self.current_step} | NW: ${self.net_worth:.2f} | Pos: {self.position:+.2f}")
