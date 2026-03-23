import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import os
import sys
from collections import deque

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.core.analysis_engine import AnalysisBrain

class AutoBTCTradingEnvV10(gym.Env):
    """
    v10.0 "Temporal Intelligence" Environment for AutoBTCTrading (Futures Edition).
    Provides a sliding window of Alpha Matrices for Transformer/Attention processing.
    Supports Shorting, Leveraged Notional Sizing, Funding Costs, and Liquidation.
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, df: pd.DataFrame, initial_balance=100000.0, seq_len=30, commission=0.0004, max_leverage=10.0, sentiment_features=None):
        super(AutoBTCTradingEnvV10, self).__init__()

        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.seq_len = seq_len
        self.commission = commission # Taker fee (0.04% default for USDT-M)
        self.max_leverage = max_leverage
        
        self.brain = AnalysisBrain()
        self.n_signals = 11
        self.n_sentiment = 12
        
        # Action space is still [-1, 1], but will be mapped to [-max_leverage, max_leverage]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.sentiment_features = sentiment_features if sentiment_features is not None else np.zeros(12, dtype=np.float32)
        
        # We need a buffer to hold the last 'seq_len' states of the 11-dim signal
        self.signal_buffer = deque(maxlen=self.seq_len)
        
        # Observation space shape:
        # (Sequence Length * 11 Alpha Signals) + 12 Macro Sentiment + 2 Account Vars
        # e.g., 30 * 11 = 330 + 12 + 2 = 344
        obs_shape = (self.seq_len * self.n_signals + self.n_sentiment + 2, )
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32)

        self.current_step = 0
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        
        # self.position now represents leverage (e.g. -5.0 = 5x Short, 2.0 = 2x Long)
        self.position = 0.0
        self.steps_since_last_trade = 0
        self.min_hold_steps = 3
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        self.position = 0.0
        self.steps_since_last_trade = 99
        self.signal_buffer.clear()
        
        max_start = len(self.df) - 100
        warmup_needed = 60 + self.seq_len
        if max_start <= warmup_needed:
            self.current_step = warmup_needed
        else:
            self.current_step = self.np_random.integers(warmup_needed, max_start)
        
        self.brain = AnalysisBrain()
        
        # Warm up the brain and the sequence buffer
        for i in range(self.current_step - warmup_needed, self.current_step):
            row = self.df.iloc[i].to_dict()
            self.brain.ingest_3s_candle(row)
            
            # Fill the signal buffer for the last 'seq_len' steps
            if i >= self.current_step - self.seq_len:
                mock_ob = {'bids': [[row['close'], 1.0]], 'asks': [[row['close']*1.0001, 1.0]]}
                sig = [
                    self.brain.calc_trend_velocity(),
                    self.brain.calc_rsi(),
                    self.brain.calc_order_imbalance(mock_ob),
                    0.0, # CVD
                    self.brain.calc_bollinger_bands(),
                    self.brain.calc_vwap(),
                    self.brain.get_ai_sentiment(),
                    self.brain.calc_microprice(mock_ob),
                    self.brain.calc_liquidation_pressure(),
                    self.brain.calc_funding_delta(),
                    self.brain.calc_whale_concentration()
                ]
                self.signal_buffer.append(sig)
                
        return self._next_observation(), {}

    def _next_observation(self):
        # 1. Get current alpha signals
        current_row = self.df.iloc[self.current_step].to_dict()
        mock_ob = {'bids': [[current_row['close'], 1.0]], 'asks': [[current_row['close']*1.0001, 1.0]]}
        
        current_signals = [
            self.brain.calc_trend_velocity(),
            self.brain.calc_rsi(),
            self.brain.calc_order_imbalance(mock_ob),
            0.0,
            self.brain.calc_bollinger_bands(),
            self.brain.calc_vwap(),
            self.brain.get_ai_sentiment(),
            self.brain.calc_microprice(mock_ob),
            self.brain.calc_liquidation_pressure(),
            self.brain.calc_funding_delta(),
            self.brain.calc_whale_concentration()
        ]
        self.signal_buffer.append(current_signals)
        
        # Flatten the sequence window: [seq_len, 11] -> [seq_len * 11]
        seq_obs = np.array(self.signal_buffer, dtype=np.float32).flatten()
        
        # 2. Macro Sentiment & Account
        senti_obs = self.sentiment_features.astype(np.float32)
        # Pass the normalized leverage ratio instead of raw position
        normalized_leverage = self.position / self.max_leverage
        account_obs = np.array([normalized_leverage, (self.net_worth / self.initial_balance) - 1.0], dtype=np.float32)
        
        return np.concatenate([seq_obs, senti_obs, account_obs])

    def step(self, action):
        # Neural net output -1.0 to 1.0 -> map to -max_leverage to +max_leverage
        target_leverage = float(action[0]) * self.max_leverage
        current_price = self.df['close'].iloc[self.current_step]
        
        position_change_leverage = target_leverage - self.position
        
        # Friction filter: If leverage change is tiny, don't execute (avoid fee bleed)
        if abs(position_change_leverage) > 0.1 and self.steps_since_last_trade < self.min_hold_steps:
            target_leverage = self.position
            position_change_leverage = 0.0
            
        # Trade costs: Calculate based on Notional Volume (Leveraged capital) traded
        notional_volume_traded = abs(position_change_leverage) * self.net_worth
        fee = notional_volume_traded * self.commission
        slippage = notional_volume_traded * 0.0002 # 2 bps slippage assumption for futures
        self.net_worth -= (fee + slippage)
        
        self.position = target_leverage
        if abs(position_change_leverage) > 0.1:
            self.steps_since_last_trade = 0
        else:
            self.steps_since_last_trade += 1
            
        self.current_step += 1
        next_price = self.df['close'].iloc[self.current_step]
        
        # Leveraged PnL Calculation
        # Long PnL is positive when price rises. Short PnL is positive when price falls.
        price_change_pct = (next_price - current_price) / current_price
        
        # Continuous Funding Rate proxy penalty (to discourage extreme prolonged leverage holding without alpha)
        # Approximate average 0.01% every 8 hours -> per minute cost is roughly `abs(lev) * capital * (0.0001 / 480)`
        holding_cost = abs(self.position) * self.net_worth * 0.0000002
        
        step_pnl = self.position * self.net_worth * price_change_pct - holding_cost
        self.net_worth += step_pnl
        self.max_net_worth = max(self.max_net_worth, self.net_worth)
        
        self.brain.ingest_3s_candle(self.df.iloc[self.current_step].to_dict())
        
        # Multi-objective custom reward shaping
        pnl_reward = step_pnl / self.initial_balance * 100.0
        drawdown_penalty = -((self.max_net_worth - self.net_worth) / self.max_net_worth) * 20.0
        turnover_penalty = -(notional_volume_traded / self.initial_balance) * 0.5 
        step_reward = pnl_reward + drawdown_penalty + turnover_penalty
        
        # Liquidation Event Logic (Maintenance Margin usually ~0.5% for BTC)
        notional_size = abs(self.position) * self.net_worth
        maintenance_margin_required = notional_size * 0.005
        
        terminated = False
        if self.net_worth <= maintenance_margin_required or self.net_worth <= self.initial_balance * 0.1:
            terminated = True
            step_reward -= 1000.0 # Extreme death penalty for liquidation
            
        truncated = self.current_step >= len(self.df) - 1
        
        return self._next_observation(), step_reward, terminated, truncated, {'net_worth': self.net_worth, 'leverage': self.position}

