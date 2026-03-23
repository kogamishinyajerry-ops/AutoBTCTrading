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

class AutoBTCTradingEnvV12(gym.Env):
    """
    v12.0 "Sniper" Environment.
    - Trailing Stop-Loss Rewards.
    - Time-Decay Penalties.
    - CVaR (Tail Risk) Reward Shaping.
    - 15-dimensional signal matrix (11 base + 4 genetic).
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, df: pd.DataFrame, initial_balance=100000.0, seq_len=30, commission=0.0004, max_leverage=10.0, sentiment_features=None):
        super(AutoBTCTradingEnvV12, self).__init__()

        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.seq_len = seq_len
        self.commission = commission 
        self.max_leverage = max_leverage
        
        self.brain = AnalysisBrain()
        self.n_signals = 15 # Upgraded from 11
        self.n_sentiment = 12
        
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.sentiment_features = sentiment_features if sentiment_features is not None else np.zeros(12, dtype=np.float32)
        
        self.signal_buffer = deque(maxlen=self.seq_len)
        
        # Obs shape: (30 * 15) + 12 + 2 = 450 + 14 = 464
        obs_shape = (self.seq_len * self.n_signals + self.n_sentiment + 2, )
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32)

        self.current_step = 0
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        
        self.position = 0.0
        self.prev_action = 0.0
        self.steps_since_last_trade = 0
        self.min_hold_steps = 1 # Reduced from 3 to allow faster reaction
        
        # Sniper Trailing Stop State
        self.entry_price = 0.0
        self.max_unrealized_roi = 0.0
        
        self.pnl_history = deque(maxlen=100) # For CVaR calculation
    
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
        
        max_start = len(self.df) - 100
        warmup_needed = 60 + self.seq_len
        if max_start <= warmup_needed:
            self.current_step = warmup_needed
        else:
            self.current_step = self.np_random.integers(warmup_needed, max_start)
        
        self.brain = AnalysisBrain()
        
        for i in range(self.current_step - warmup_needed, self.current_step):
            row = self.df.iloc[i].to_dict()
            mock_ob = {'bids': [[row['low'], 1.0]], 'asks': [[row['high'], 1.0]]}
            # Updated to return 15 signals
            sigs, _, _ = self.brain.generate_composite_score(row, mock_ob, [])
            if i >= self.current_step - self.seq_len:
                self.signal_buffer.append(sigs)
                
        return self._next_observation(), {}

    def _next_observation(self):
        current_row = self.df.iloc[self.current_step].to_dict()
        mock_ob = {'bids': [[current_row['low'], 1.0]], 'asks': [[current_row['high'], 1.0]]}
        current_signals, _, _ = self.brain.generate_composite_score(current_row, mock_ob, [])
        
        self.signal_buffer.append(current_signals)
        seq_obs = np.array(self.signal_buffer, dtype=np.float32).flatten()
        
        senti_obs = self.sentiment_features.astype(np.float32)
        normalized_leverage = self.position / self.max_leverage
        account_obs = np.array([normalized_leverage, (self.net_worth / self.initial_balance) - 1.0], dtype=np.float32)
        
        return np.concatenate([seq_obs, senti_obs, account_obs])

    def step(self, action):
        # 1. Action Smoothing (Prevent Jitter)
        smooth_action = 0.4 * self.prev_action + 0.6 * float(action[0])
        self.prev_action = smooth_action
        
        target_leverage = smooth_action * self.max_leverage
        current_price = self.df['close'].iloc[self.current_step]
        
        position_change_leverage = target_leverage - self.position
        
        if abs(position_change_leverage) > 0.1 and self.steps_since_last_trade < self.min_hold_steps:
            target_leverage = self.position
            position_change_leverage = 0.0
            
        notional_volume_traded = abs(position_change_leverage) * self.net_worth
        fee = notional_volume_traded * self.commission
        slippage = notional_volume_traded * 0.0002 
        self.net_worth -= (fee + slippage)
        
        # Sniper: Track entry price and max unrealized ROI
        if abs(position_change_leverage) > 0.5 and (self.position * target_leverage <= 0 or abs(self.position) < 0.1):
            # Only reset entry price if we're opening a new position or flipping direction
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
        
        # Calculate trailing stop metrics *before* reward
        unrealized_roi = 0.0
        if abs(self.position) > 0.1 and self.entry_price > 0:
            direction = 1.0 if self.position > 0 else -1.0
            unrealized_pct = (next_price - self.entry_price) / self.entry_price
            unrealized_roi = direction * abs(self.position) * unrealized_pct
            self.max_unrealized_roi = max(self.max_unrealized_roi, unrealized_roi)
            
        # 2. Reward Shaping
        # Base PnL Reward
        pnl_reward = (step_pnl / self.initial_balance) * 250.0 
        drawdown_penalty = -((self.max_net_worth - self.net_worth) / self.max_net_worth) * 25.0
        
        # CVaR (Tail Risk Penalty)
        cvar_reward = 0
        if len(self.pnl_history) >= 20:
            tail_losses = sorted(list(self.pnl_history))[:5] 
            avg_tail_loss = np.mean(tail_losses)
            if avg_tail_loss < -0.005: 
                cvar_reward = avg_tail_loss * 200.0 
                
        # Sniper Reward: Trailing Stop & Time Decay
        sniper_reward = 0.0
        # Time decay to prevent standing still in noise (-0.001 per step held)
        if abs(self.position) > 0.1:
            sniper_reward -= 0.001 * self.steps_since_last_trade
            
        # Trailing Stop mechanism
        if self.max_unrealized_roi >= 0.015: # Pushed past 1.5% profit
            if unrealized_roi < 0.005: 
                # Profit gave back to below 0.5% - Severe penalty for not closing
                sniper_reward -= 5.0
                self.max_unrealized_roi = 0.0 # Reset to stop penalizing forever
            elif abs(self.position) < 0.1:
                # Closed position while > 1.5% peak and > 0.5% retained - Massive lock-in reward
                sniper_reward += 10.0
                self.entry_price = 0.0
                self.max_unrealized_roi = 0.0
                
        if abs(self.position) < 0.1:
             self.entry_price = 0.0
             self.max_unrealized_roi = 0.0

        step_reward = pnl_reward + drawdown_penalty + cvar_reward + sniper_reward
        
        # 3. Liquidation Event
        notional_size = abs(self.position) * self.net_worth
        maintenance_margin_required = notional_size * 0.005
        
        terminated = False
        if self.net_worth <= maintenance_margin_required or self.net_worth <= self.initial_balance * 0.1:
            terminated = True
            step_reward -= 2000.0 
            
        truncated = self.current_step >= len(self.df) - 1
        
        return self._next_observation(), step_reward, terminated, truncated, {'net_worth': self.net_worth, 'leverage': self.position}
