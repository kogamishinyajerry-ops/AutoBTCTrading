import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class AutoBTCTradingEnv(gym.Env):
    """
    v2.0 Deep Reinforcement Learning Environment for AutoBTCTrading.
    Compliant with the Gymnasium interface, allowing integration with SB3 (PPO/SAC).
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, df: pd.DataFrame, initial_balance=100000.0, lookback_window_size=30, commission=0.00015, sentiment_features=None):
        super(AutoBTCTradingEnv, self).__init__()

        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.lookback_window_size = lookback_window_size
        self.commission = commission # Base exchange fee (e.g. 1.5 bps for VIP)

        # Precompute microstructure features from OHLCV
        self._precompute_microstructure()

        # Raw + derived features
        self.features = ['open', 'high', 'low', 'close', 'volume']
        self.micro_features = ['ob_imbalance', 'spread_proxy', 'momentum', 'vwap_dev']
        self.n_features = len(self.features)
        self.n_micro = len(self.micro_features)
        
        # Action space: Target position vector [-1.0 (Full Short) to 1.0 (Full Long)]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # V6: Sentiment features (12-dim vector from sentiment.py V2)
        self.n_sentiment = 12
        self.sentiment_features = sentiment_features if sentiment_features is not None else np.zeros(12, dtype=np.float32)
        
        # Observation space: 
        # (Lookback * OHLCV) + (Lookback * Microstructure) + 12 sentiment + 2 account vars
        obs_shape = (self.lookback_window_size * (self.n_features + self.n_micro) + 12 + 2, )
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32)

        self.current_step = 0
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        self.position = 0.0
        self.returns_history = []
        self.steps_since_last_trade = 0  # V4: Hold-time enforcement
        self.min_hold_steps = 3          # V4: Must hold ≥3 minutes before changing
    
    def _precompute_microstructure(self):
        """Derive L2-proxy features from OHLCV candles."""
        df = self.df
        
        # 1. Orderbook Imbalance Proxy: candle body direction & magnitude
        #    Positive = buyers in control, Negative = sellers in control
        body = (df['close'] - df['open'])
        wick_range = (df['high'] - df['low']).replace(0, 1e-8)
        df['ob_imbalance'] = body / wick_range  # [-1, +1]
        
        # 2. Spread Proxy: normalized high-low range (tighter = less volatility)
        df['spread_proxy'] = wick_range / df['close']
        
        # 3. Momentum: close-to-close returns
        df['momentum'] = df['close'].pct_change().fillna(0)
        
        # 4. VWAP Deviation: how far price is from volume-weighted average
        df['vwap'] = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum().replace(0, 1)
        df['vwap_dev'] = (df['close'] - df['vwap']) / df['vwap'].replace(0, 1)
        df['vwap_dev'] = df['vwap_dev'].fillna(0).clip(-0.1, 0.1)
        
        self.df = df
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        self.position = 0.0
        self.returns_history = []
        self.steps_since_last_trade = 99  # Allow immediate first trade
        
        # Random start point for robust non-overfitting training
        # We ensure there's enough room for a lookback window and future steps
        max_start = len(self.df) - 50
        if max_start <= self.lookback_window_size:
            max_start = self.lookback_window_size + 1
        self.current_step = self.np_random.integers(self.lookback_window_size, max_start)
        
        return self._next_observation(), {}

    def _next_observation(self):
        # 1. Slice the temporal window
        frame = self.df.loc[self.current_step - self.lookback_window_size + 1: self.current_step]
        
        # 2. Normalize prices by the window's starting price
        base_price = frame['close'].iloc[0]
        norm_frame = frame[self.features].copy()
        
        for col in ['open', 'high', 'low', 'close']:
            norm_frame[col] = (norm_frame[col] - base_price) / base_price
            
        vol_mean = norm_frame['volume'].mean()
        if vol_mean > 0:
            norm_frame['volume'] = norm_frame['volume'] / vol_mean
            
        ohlcv_obs = norm_frame.values.flatten()
        
        # 3. Extract microstructure features (already precomputed & normalized)
        micro_frame = frame[self.micro_features].copy().fillna(0)
        micro_obs = micro_frame.values.flatten()
        
        # 4. Sentiment features (V5: 6-dim macro awareness)
        senti_obs = self.sentiment_features.astype(np.float32)
        
        # 5. Account status
        account_info = np.array([
            self.position,
            (self.net_worth / self.initial_balance) - 1.0
        ], dtype=np.float32)
        
        obs = np.concatenate([ohlcv_obs, micro_obs, senti_obs, account_info])
        return obs.astype(np.float32)

    def step(self, action):
        target_position = float(action[0])
        
        current_price = self.df['close'].iloc[self.current_step]
        
        # V4: Enforce minimum hold time - suppress position changes if too soon
        position_change = target_position - self.position
        if abs(position_change) > 0.05 and self.steps_since_last_trade < self.min_hold_steps:
            # Force HOLD: override the neural network's desire to trade
            target_position = self.position
            position_change = 0.0
        
        # V7: Industrial Dynamic Slippage Model
        # Transaction cost: penalize unnecessary churning based on market conditions
        # Fee = Exchange Base Commission + (Spread Penalty if demanding liquidity) + (Market Impact)
        
        base_fee = abs(position_change) * self.net_worth * self.commission
        
        # We estimate real slippage by looking at the spread proxy we calculated
        # Tighter spread = cheaper execution. Wider spread = punishing execution.
        current_spread = self.df['spread_proxy'].iloc[self.current_step]
        # Spread is normalized wick range / close. E.g. 0.001 (0.1%). We assume eating half the spread.
        spread_penalty = abs(position_change) * self.net_worth * (current_spread * 0.5)
        
        # Market Impact: heavily penalize slamming sizes (simulated by square of position_change)
        market_impact = (position_change ** 2) * self.net_worth * 0.0005 

        trading_cost = base_fee + spread_penalty + market_impact
        
        self.net_worth -= trading_cost
        
        if abs(position_change) > 0.05:
            self.steps_since_last_trade = 0  # Reset hold timer
        else:
            self.steps_since_last_trade += 1
        
        self.position = target_position
        
        self.current_step += 1
        next_price = self.df['close'].iloc[self.current_step]
        
        # Calculate organic PnL from market drift
        price_change_pct = (next_price - current_price) / current_price
        step_pnl = self.position * self.net_worth * price_change_pct
        
        self.net_worth += step_pnl
        self.max_net_worth = max(self.max_net_worth, self.net_worth)
        
        # Track step return for rolling Sharpe
        step_return = step_pnl / self.initial_balance
        self.returns_history.append(step_return)
        
        # ============================================================
        # REWARD FUNCTION V4: Anti-Overtrading Surgery
        # ============================================================
        
        # Component 1: Scaled PnL (core objective)
        pnl_reward = step_pnl / self.initial_balance * 100.0
        
        # Component 2: Drawdown Penalty (punish losing streaks)
        drawdown = (self.max_net_worth - self.net_worth) / self.max_net_worth
        drawdown_penalty = -drawdown * 50.0 if drawdown > 0.02 else 0.0
        
        # Component 3: Rolling Sharpe Bonus (reward consistency over time)
        sharpe_bonus = 0.0
        if len(self.returns_history) >= 20:
            recent = np.array(self.returns_history[-20:])
            mean_r = recent.mean()
            std_r = recent.std()
            if std_r > 1e-8:
                sharpe_bonus = (mean_r / std_r) * 0.5
        
        # Component 4: HEAVY turnover penalty (50x increase from V2)
        turnover_penalty = -abs(position_change) * 5.0
        
        # Component 5: Patience bonus (reward holding steady)
        patience_bonus = 0.0
        if self.steps_since_last_trade >= 3:
            patience_bonus = 0.1  # Small constant reward for NOT trading
        
        step_reward = pnl_reward + drawdown_penalty + sharpe_bonus + turnover_penalty + patience_bonus
        
        # Liquidation: instant death
        terminated = False
        if self.net_worth <= self.initial_balance * 0.2:
            step_reward -= 5000
            terminated = True
            
        truncated = False
        if self.current_step >= len(self.df) - 1:
            truncated = True

        info = {
            'net_worth': self.net_worth,
            'position': self.position,
            'step_pnl': step_pnl
        }
        
        return self._next_observation(), step_reward, terminated, truncated, info

    def render(self):
        print(f"[{self.current_step}] NetWorth: ${self.net_worth:.2f} | Pos: {self.position:+.2f}")
