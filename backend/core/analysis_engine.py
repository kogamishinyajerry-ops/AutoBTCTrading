import pandas as pd
import numpy as np
import os
import logging
from collections import deque
try:
    from backend.core.sentiment_analyzer import SentimentAgent
    from backend.core.regime_detector import MarketRegimeDetector
except ImportError:
    from core.sentiment_analyzer import SentimentAgent
    from core.regime_detector import MarketRegimeDetector

logger = logging.getLogger("AnalysisBrain")

class AnalysisBrain:
    def __init__(self):
        """
        Initialize Nexus-BTC Core Analysis Engine.
        Maintains state for EMA, RSI, ATR calculations.
        """
        self.max_history = 100

        # Time series storage (OHLCV)
        self.closes = deque(maxlen=self.max_history)
        self.highs = deque(maxlen=self.max_history)
        self.lows = deque(maxlen=self.max_history)

        self._prev_ema20 = None
        self._prev_ema60 = None
        self._prev_avg_gain = None
        self._prev_avg_loss = None

        # Phase 1.3 Market Regime Detector
        self.regime_detector = MarketRegimeDetector(history_size=1000)

        # Phase 6: Alt-Data Storage
        self.funding_df = None
        self._load_alt_data()

        # Time tracking for delta calculations
        self.last_step_time = 0
        self.price_history_long = deque(maxlen=60)

    def ingest_3s_candle(self, ohlcv: dict):
        """Receive 3s data from DataStreamManager."""
        self.closes.append(ohlcv['close'])
        self.highs.append(ohlcv['high'])
        self.lows.append(ohlcv['low'])
        if not hasattr(self, 'volumes'):
            self.volumes = deque(maxlen=self.max_history)
        self.volumes.append(ohlcv.get('volume', 1.0))

        # Feed to Regime Detector for GMM clustering
        self.regime_detector.add_price(ohlcv['close'])

    # ================= 1. Technical Signals =================

    def calc_trend_velocity(self) -> float:
        """
        Unified Trend Velocity Factor.
        Combines EMA deviation and acceleration.
        """
        if len(self.closes) < 60:
            return 0.0

        current_close = self.closes[-1]

        k20 = 2 / (20 + 1)
        k60 = 2 / (60 + 1)

        if self._prev_ema20 is None:
            self._prev_ema20 = np.mean(list(self.closes)[-20:])
            self._prev_ema60 = np.mean(list(self.closes)[-60:])

        ema20 = (current_close - self._prev_ema20) * k20 + self._prev_ema20
        ema60 = (current_close - self._prev_ema60) * k60 + self._prev_ema60

        self._prev_ema20 = ema20
        self._prev_ema60 = ema60

        # Momentum deviation: MA20 relative to MA60
        momentum = (ema20 - ema60) / ema60

        return float(np.clip(momentum * 1000, -1.0, 1.0))

    def calc_rsi(self, period: int = 14) -> float:
        """
        RSI (Relative Strength Index).
        Returns: -1.0 to 1.0 (<0 oversold, >0 overbought)
        """
        if len(self.closes) <= period:
            return 0.0

        closes = np.array(self.closes)[-period-1:]
        deltas = np.diff(closes)

        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)

        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)

        if avg_loss == 0:
            rsi = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi = 100.0 - (100.0 / (1.0 + rs))

        return float((rsi - 50) / 50.0)

    def calc_atr(self, period: int = 14) -> float:
        """
        ATR (Average True Range).
        """
        if len(self.closes) <= period:
            return 0.0

        lows = np.array(self.lows)[-period:]
        highs = np.array(self.highs)[-period:]
        prev_closes = np.array(self.closes)[-period-1:-1]

        matrix = np.vstack([
            highs - lows,
            np.abs(highs - prev_closes),
            np.abs(lows - prev_closes)
        ])

        true_ranges = np.max(matrix, axis=0)

        return float(np.mean(true_ranges))

    def calc_bollinger_bands(self, period: int = 20) -> float:
        """
        Bollinger Bands position.
        Returns: deviation from SMA normalized by 2*std [-1.0 to 1.0]
        """
        if len(self.closes) < period:
            return 0.0
        closes = np.array(self.closes)[-period:]
        sma = np.mean(closes)
        std = np.std(closes)
        if std == 0: return 0.0

        current = closes[-1]

        return np.clip((current - sma) / (2 * std), -1.0, 1.0)

    def calc_vwap(self) -> float:
        """
        VWAP (Volume Weighted Average Price) deviation.
        """
        if not hasattr(self, 'volumes') or len(self.closes) < 10:
            return 0.0
        closes = np.array(self.closes)
        volumes = np.array(self.volumes)
        vwap = np.sum(closes * volumes) / np.sum(volumes)
        current = closes[-1]

        divergence = (current - vwap) / vwap * 10000
        return np.clip(-divergence / 20.0, -1.0, 1.0)

    # ================= 2. Order Flow Analysis =================

    @staticmethod
    def calc_order_imbalance(orderbook: dict) -> float:
        """
        Order Imbalance (OIB).
        Returns: -1.0 (full sell pressure) to 1.0 (full buy pressure)
        """
        bids, asks = orderbook.get('bids', []), orderbook.get('asks', [])
        if not bids or not asks:
            return 0.0

        bid_vol = sum(tick[1] for tick in bids[:10])
        ask_vol = sum(tick[1] for tick in asks[:10])

        if (bid_vol + ask_vol) == 0:
            return 0.0
        return (bid_vol - ask_vol) / (bid_vol + ask_vol)

    @staticmethod
    def calc_trade_delta(trades: list) -> float:
        """
        Cumulative Volume Delta (CVD).
        Returns: net aggressive buying volume
        """
        if not trades:
            return 0.0

        buy_vol = sum(t['amount'] for t in trades if t['side'] == 'buy')
        sell_vol = sum(t['amount'] for t in trades if t['side'] == 'sell')
        return buy_vol - sell_vol

    def calc_microprice(self, orderbook: dict) -> float:
        """
        Microprice deviation from midprice.
        """
        bids, asks = orderbook.get('bids', []), orderbook.get('asks', [])
        if not bids or not asks:
            return 0.0
        best_bid, best_bid_vol = bids[0][0], bids[0][1]
        best_ask, best_ask_vol = asks[0][0], asks[0][1]
        if best_bid_vol + best_ask_vol == 0:
            return 0.0

        microprice = (best_bid * best_ask_vol + best_ask * best_bid_vol) / (best_bid_vol + best_ask_vol)
        midprice = (best_bid + best_ask) / 2.0

        divergence = (microprice - midprice) / midprice * 10000
        return float(np.clip(divergence / 10.0, -1.0, 1.0))

    # ================= 3. Sentiment & Funding =================

    def _load_alt_data(self):
        """Load local persisted alternative data."""
        path = "d:/ydj/AutoBTCTrading/data/historical_funding_rates.parquet"
        if os.path.exists(path):
            try:
                self.funding_df = pd.read_parquet(path)
                logger.info(f"Loaded {len(self.funding_df)} funding rate records.")
            except Exception as e:
                logger.error(f"Failed to load funding data: {e}")

    def calc_liquidation_pressure(self) -> float:
        """
        Liquidation Pressure.
        """
        if len(self.closes) < 60:
            return 0.0

        price_change = (self.closes[-1] - self.closes[0]) / self.closes[0]
        return float(np.clip(-price_change * 10.0, -1.0, 1.0))

    def calc_funding_delta(self) -> float:
        """
        Funding Rate Delta.
        """
        if self.funding_df is None:
            return 0.0
        latest_fr = self.funding_df['funding_rate'].iloc[-1]
        return float(np.clip(-latest_fr * 1000, -1.0, 1.0))

    def calc_whale_concentration(self) -> float:
        """
        Whale Concentration indicator.
        """
        if len(self.closes) < 10:
            return 0.0

        recent_v = np.array(list(self.volumes)[-10:])
        recent_h = np.array(list(self.highs)[-10:])
        recent_l = np.array(list(self.lows)[-10:])

        v_mean = np.mean(recent_v)
        price_ranges = recent_h - recent_l
        r_mean = np.mean(price_ranges)

        if r_mean < 1e-8: return 0.0

        concentration = v_mean / r_mean
        return float(np.clip(concentration / 100, 0.0, 1.0))

    def calc_mtf_alignment(self) -> float:
        """
        Multi-Timeframe Trend Alignment (3s/1m/5m).
        """
        if len(self.closes) < 60:
            return 0.0

        closes = np.array(list(self.closes))

        def ema_align(series: np.ndarray, period: int) -> float:
            if len(series) < period + 1:
                return 0.0
            k = 2 / (period + 1)
            ema = series[0]
            for price in series[1:]:
                ema = (price - ema) * k + ema
            return float(np.clip((series[-1] - ema) / (ema + 1e-8) * 100, -1.0, 1.0))

        tf_3s = ema_align(closes[-20:], 5)
        tf_1m = ema_align(closes[-60:], 15) if len(closes) >= 60 else 0.0
        tf_5m = ema_align(closes[-100:], 30) if len(closes) >= 100 else 0.0

        alignment = tf_3s * 0.2 + tf_1m * 0.3 + tf_5m * 0.5

        product = tf_3s * tf_1m * tf_5m
        if product < -0.01:
            alignment *= 0.3

        return float(np.clip(alignment, -1.0, 1.0))

    def calc_volatility_regime_signal(self) -> float:
        """
        Volatility-Adaptive Market Regime Signal.
        """
        if len(self.closes) < 20:
            return 0.0

        atr = self.calc_atr(period=14)
        current_price = self.closes[-1]
        if current_price < 1e-8:
            return 0.0

        atr_pct = atr / current_price

        closes_arr = np.array(list(self.closes)[-100:]) if len(self.closes) >= 100 else np.array(list(self.closes))
        if len(closes_arr) < 20:
            return 0.0
        atr_arr = np.abs(np.diff(closes_arr) / closes_arr[:-1])
        if len(atr_arr) < 14:
            return 0.0

        rolling_atr = [np.mean(atr_arr[i:i+14]) for i in range(len(atr_arr) - 14)]
        if not rolling_atr:
            return 0.0
        current_atr_rank = sum(1 for x in rolling_atr if atr_pct <= x) / len(rolling_atr)

        trend_sig = self.calc_trend_velocity()

        self.regime_detector.detect_regime()
        regime_idx = self.regime_detector.get_current_regime_index()
        is_trending = regime_idx == 1

        if current_atr_rank < 0.3:
            vol_scalar = 1.0
        elif current_atr_rank < 0.7:
            vol_scalar = 0.8 if is_trending else 0.6
        else:
            vol_scalar = 0.5

        raw_signal = trend_sig * vol_scalar
        return float(np.clip(raw_signal, -1.0, 1.0))

    def get_ai_sentiment(self) -> float:
        """
        AI Sentiment Score from SentimentAgent.
        """
        if not hasattr(self, 'sentiment_agent'):
            return 0.0

        return self.sentiment_agent.get_latest_sentiment()

    def check_divergence_warning(self, current_price: float, current_oi: float, prev_price: float, prev_oi: float) -> float:
        """
        OI-Price Divergence Detection.
        """
        oi_change = (current_oi - prev_oi) / prev_oi if prev_oi else 0
        price_change = (current_price - prev_price) / prev_price if prev_price else 0

        if abs(price_change) < 0.001 and oi_change > 0.03:
            logger.warning("OI surge while price stagnant - large position buildup detected")
            return -0.8
        return 0.0

    # ================= 4. Signal Fusion =================

    def generate_composite_score(self, ohlcv: dict, orderbook: dict, trades: list) -> tuple:
        """
        Composite Score Matrix Fusion.
        Returns: (signals, explanation, rationale)
        """
        self.ingest_3s_candle(ohlcv)

        # --- Extract Strategy Scalars ---
        trend_velocity = self.calc_trend_velocity()
        rsi_overheat = self.calc_rsi(period=14)
        order_imbalance = self.calc_order_imbalance(orderbook)
        t_delta = self.calc_trade_delta(trades)
        delta_sig = np.clip(t_delta / 5.0, -1.0, 1.0)
        bollinger = self.calc_bollinger_bands()
        vwap_div = self.calc_vwap()
        ai_sentiment = self.get_ai_sentiment()
        micro_price_sig = self.calc_microprice(orderbook)

        # --- Phase 6 Alt-Data Signals ---
        liq_pressure = self.calc_liquidation_pressure()
        funding_delta = self.calc_funding_delta()
        whale_conc = self.calc_whale_concentration()

        # --- Dynamic Weight Adjustment ---
        self.regime_detector.detect_regime()
        weights = self.regime_detector.get_dynamic_weights()

        # V11: 15-Dimensional Factor Matrix (Base + Genetic)
        genetic_alphas = self.calc_genetic_alphas()
        signals = [
            trend_velocity, rsi_overheat, order_imbalance, delta_sig,
            bollinger, vwap_div, ai_sentiment, micro_price_sig,
            liq_pressure, funding_delta, whale_conc
        ] + genetic_alphas

        composite_score = float(np.clip(sum(w * s for w, s in zip(weights, signals[:11])), -1.0, 1.0))

        # --- Explanation Generation ---
        explanation = (
            f"**Execution Thesis (V11 Genetic-Attention Model)**\n\n"
            f"Base Signals (11-dim): trend={trend_velocity:.2f}, rsi={rsi_overheat:.2f}, oib={order_imbalance:.2f}\n\n"
            f"Genetic Alpha 1-4: {genetic_alphas[0]:.2f}, {genetic_alphas[1]:.2f}, {genetic_alphas[2]:.2f}, {genetic_alphas[3]:.2f}\n\n"
            f"Composite Score: {composite_score:.2f}"
        )

        # --- Natural Language Rationale ---
        ai_rationale = ""
        action = "BUY" if composite_score > 0.5 else "SELL" if composite_score < -0.5 else "NEUTRAL"

        reasons = []
        if order_imbalance > 0.4:
            reasons.append("Strong buy-side orderbook pressure")
        elif order_imbalance < -0.4:
            reasons.append("Heavy sell-side orderbook pressure")

        if trend_velocity > 0.5:
            reasons.append("Strong upward momentum")
        elif trend_velocity < -0.5:
            reasons.append("Strong downward momentum")

        if delta_sig > 0.3:
            reasons.append("Aggressive buying detected")
        elif delta_sig < -0.3:
            reasons.append("Aggressive selling detected")

        if rsi_overheat > 0.6:
            reasons.append("RSI overbought - caution advised")
        elif rsi_overheat < -0.6:
            reasons.append("RSI oversold - potential bounce")

        if ai_sentiment > 0.4:
            reasons.append("Positive market sentiment")
        elif ai_sentiment < -0.4:
            reasons.append("Negative market sentiment")

        if not reasons:
            ai_rationale = f"[{action}] Market in consolidation - wait for clearer signals"
        else:
            ai_rationale = f"[{action}] " + ", ".join(reasons)

        logger.debug(f"Sigma Matrix -> Trend:{trend_velocity:.2f} | RSI:{rsi_overheat:.2f} | "
                     f"OIB:{order_imbalance:.2f} | BB:{bollinger:.2f} | "
                     f"Score => {composite_score:.2f}")

        return signals, explanation, ai_rationale

    def calc_genetic_alphas(self) -> list:
        """
        Evolved Genetic Alphas (Phase 18).
        Non-linear formulas discovered by GP engine.
        """
        if len(self.closes) < 30:
            return [0.0] * 4

        ret_1 = (self.closes[-1] - self.closes[-2]) / self.closes[-2] if len(self.closes) > 1 else 0.0
        ret_5 = (self.closes[-1] - self.closes[-6]) / self.closes[-6] if len(self.closes) > 6 else 0.0
        ret_15 = (self.closes[-1] - self.closes[-16]) / self.closes[-16] if len(self.closes) > 16 else 0.0

        vol_5 = self.calc_atr(period=5) / self.closes[-1]
        vol_15 = self.calc_atr(period=15) / self.closes[-1]

        rsi_14 = (self.calc_rsi(period=14) + 1.0) * 50.0
        macd_hist = self.calc_trend_velocity()
        vwap_div = self.calc_vwap()

        def safe_div(a, b): return a / (b if abs(b) > 1e-6 else 1e-6)

        g1 = macd_hist - safe_div(vol_15, vol_5)
        g2 = macd_hist - ((rsi_14 - macd_hist) * (ret_1 - ret_5))
        g3 = ((macd_hist - rsi_14) - (vol_15 - rsi_14)) + (ret_15 * (ret_1 + rsi_14))
        g4 = ((rsi_14 - vol_5) * ret_15) + macd_hist

        return [
            float(np.clip(g1, -1, 1)),
            float(np.clip(g2, -1, 1)),
            float(np.clip(g3, -1, 1)),
            float(np.clip(g4, -1, 1))
        ]


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    brain = AnalysisBrain()

    for i in range(65):
        brain.ingest_3s_candle({'close': 60000 + i, 'high': 60010 + i, 'low': 59990 + i})

    fake_ob = {'bids': [[59000, 10], [58900, 20]], 'asks': [[61000, 2]]}
    fake_trades = [{'side': 'buy', 'amount': 1.5}, {'side': 'buy', 'amount': 0.5}]

    score, explain, rationale = brain.generate_composite_score(
        ohlcv={'close': 60100, 'high': 60200, 'low': 60000, 'volume': 20.5},
        orderbook=fake_ob,
        trades=fake_trades
    )
    print(f"Final AI Decision Signal: {score:.3f} [-1 to +1]\n{rationale}\n{explain}")
