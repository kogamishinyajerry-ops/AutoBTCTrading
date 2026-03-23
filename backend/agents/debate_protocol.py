"""
AutoBTCTrading - Multi-Agent Swarm Debate System (Phase 11)
Three specialist trading agents with different risk profiles engage in
quantitative debate to produce a consensus trading signal.

Agents:
  1. Macro Analyst   - Reads 1H/4H trends, sentiment, cross-asset (conservative)
  2. Risk Manager    - Portfolio risk guardian, drawdown limiter (ultra-conservative)
  3. Micro Sniper    - 1m scalp aggressor, momentum chaser (aggressive)

Debate Protocol:
  - Each agent produces a conviction score [-1.0, +1.0] and confidence [0-1]
  - Weighted fusion based on confidence and track record (dynamic weighting)
  - Unanimous agreement triggers high-leverage mode
  - Risk Manager has veto power on extreme positions
"""
import numpy as np
import pandas as pd
from datetime import datetime

class BaseAgent:
    """Base class for debate agents."""
    def __init__(self, name, base_weight=1.0):
        self.name = name
        self.base_weight = base_weight
        self.track_record = []  # Recent accuracy history
        self.dynamic_weight = base_weight
    
    def analyze(self, market_state: dict) -> dict:
        raise NotImplementedError
    
    def update_track_record(self, was_correct: bool):
        self.track_record.append(1.0 if was_correct else 0.0)
        if len(self.track_record) > 50:
            self.track_record = self.track_record[-50:]
        # Dynamic weight: base * rolling accuracy
        accuracy = np.mean(self.track_record) if self.track_record else 0.5
        self.dynamic_weight = self.base_weight * (0.5 + accuracy)

class MacroAnalyst(BaseAgent):
    """
    1H/4H trend-following agent. Conservative, looks at big picture.
    Uses sentiment, cross-asset signals, and multi-timeframe momentum.
    """
    def __init__(self):
        super().__init__("MacroAnalyst", base_weight=1.2)
    
    def analyze(self, market_state: dict) -> dict:
        df = market_state.get('ohlcv_1m', pd.DataFrame())
        sentiment = market_state.get('sentiment', np.zeros(12))
        
        conviction = 0.0
        reasons = []
        
        if len(df) >= 60:
            # 1H trend: compare current price to 60-candle MA
            ma_60 = df['close'].iloc[-60:].mean()
            current = df['close'].iloc[-1]
            trend_1h = (current - ma_60) / ma_60
            
            if trend_1h > 0.005:
                conviction += 0.3
                reasons.append(f"1H uptrend ({trend_1h*100:+.2f}%)")
            elif trend_1h < -0.005:
                conviction -= 0.3
                reasons.append(f"1H downtrend ({trend_1h*100:+.2f}%)")
        
        if len(df) >= 30:
            # 30-min momentum
            ma_30 = df['close'].iloc[-30:].mean()
            current = df['close'].iloc[-1]
            mom_30 = (current - ma_30) / ma_30
            conviction += np.clip(mom_30 * 10, -0.3, 0.3)
        
        # Sentiment influence
        if len(sentiment) >= 12:
            fear_greed = sentiment[0]  # 0-1
            if fear_greed < 0.2:
                conviction -= 0.2  # Extreme fear → cautious
                reasons.append(f"Extreme Fear (F&G={fear_greed*100:.0f})")
            elif fear_greed > 0.7:
                conviction += 0.1  # Greed → slightly bullish
                reasons.append(f"Greed (F&G={fear_greed*100:.0f})")
            
            # Cross-asset lead signal
            eth_lead = sentiment[10]
            sol_lead = sentiment[11]
            lead_avg = (eth_lead + sol_lead) / 2
            if abs(lead_avg) > 0.1:
                conviction += lead_avg * 0.2
                reasons.append(f"Cross-asset lead signal: {lead_avg:+.3f}")
        
        conviction = np.clip(conviction, -1.0, 1.0)
        confidence = min(abs(conviction) * 1.5, 1.0)
        
        return {
            'agent': self.name,
            'conviction': float(conviction),
            'confidence': float(confidence),
            'signal': 'LONG' if conviction > 0.1 else ('SHORT' if conviction < -0.1 else 'NEUTRAL'),
            'reasons': reasons
        }

class RiskManager(BaseAgent):
    """
    Ultra-conservative risk guardian. Has VETO power.
    Monitors drawdown, volatility, exposure limits.
    """
    def __init__(self, max_drawdown=0.05, max_position=0.8):
        super().__init__("RiskManager", base_weight=1.5)  # Higher weight = more influence
        self.max_drawdown = max_drawdown
        self.max_position = max_position
    
    def analyze(self, market_state: dict) -> dict:
        df = market_state.get('ohlcv_1m', pd.DataFrame())
        current_roi = market_state.get('roi', 0.0)
        current_pos = market_state.get('position', 0.0)
        
        conviction = 0.0
        reasons = []
        veto = False
        
        # Drawdown protection
        if current_roi < -self.max_drawdown * 100:
            conviction = -0.5 * np.sign(current_pos) if current_pos != 0 else 0
            reasons.append(f"DRAWDOWN ALERT: ROI={current_roi:+.2f}% > limit")
            if abs(current_pos) > 0.5:
                veto = True
                reasons.append("VETO: Reduce exposure immediately")
        
        # Volatility check
        if len(df) >= 20:
            returns = df['close'].pct_change().dropna().iloc[-20:]
            vol = returns.std() * np.sqrt(1440)  # Annualized 1m vol
            
            if vol > 0.8:  # Very high volatility
                conviction -= 0.3
                reasons.append(f"HIGH VOL: {vol:.2f} annualized")
                if abs(current_pos) > 0.5:
                    veto = True
                    reasons.append("VETO: Cut position in high vol")
            elif vol < 0.3:
                reasons.append(f"Low vol: {vol:.2f} (safe to hold)")
        
        # Position size limit
        if abs(current_pos) > self.max_position:
            conviction = -0.3 * np.sign(current_pos)
            reasons.append(f"OVERSIZED: pos={current_pos*100:.1f}% > limit {self.max_position*100:.0f}%")
        
        conviction = np.clip(conviction, -1.0, 1.0)
        confidence = 0.8 if veto else min(abs(conviction) * 1.2, 1.0)
        
        return {
            'agent': self.name,
            'conviction': float(conviction),
            'confidence': float(confidence),
            'signal': 'REDUCE' if veto else ('HOLD' if abs(conviction) < 0.1 else 'ADJUST'),
            'veto': veto,
            'reasons': reasons
        }

class MicroSniper(BaseAgent):
    """
    Aggressive 1-minute scalp agent. Chases momentum, high conviction.
    Uses microstructure features and short-term patterns.
    """
    def __init__(self):
        super().__init__("MicroSniper", base_weight=0.8)  # Lower weight = less influence
    
    def analyze(self, market_state: dict) -> dict:
        df = market_state.get('ohlcv_1m', pd.DataFrame())
        
        conviction = 0.0
        reasons = []
        
        if len(df) < 10:
            return {'agent': self.name, 'conviction': 0, 'confidence': 0,
                    'signal': 'NEUTRAL', 'reasons': ['Insufficient data']}
        
        # 5-candle momentum burst
        recent = df.iloc[-5:]
        mom_5 = (recent['close'].iloc[-1] - recent['close'].iloc[0]) / recent['close'].iloc[0]
        
        if mom_5 > 0.002:  # >0.2% in 5 minutes = strong momentum
            conviction += 0.5
            reasons.append(f"5m momentum burst: {mom_5*100:+.3f}%")
        elif mom_5 < -0.002:
            conviction -= 0.5
            reasons.append(f"5m momentum crash: {mom_5*100:+.3f}%")
        
        # Volume spike detection
        vol_recent = recent['volume'].mean()
        vol_baseline = df['volume'].iloc[-30:].mean() if len(df) >= 30 else vol_recent
        vol_ratio = vol_recent / vol_baseline if vol_baseline > 0 else 1
        
        if vol_ratio > 2.0:
            conviction *= 1.5  # Amplify signal on volume spike
            reasons.append(f"VOLUME SPIKE: {vol_ratio:.1f}x normal")
        
        # Candle pattern: engulfing
        if len(df) >= 2:
            prev = df.iloc[-2]
            curr = df.iloc[-1]
            if curr['close'] > curr['open'] and prev['close'] < prev['open']:
                if curr['close'] > prev['open'] and curr['open'] < prev['close']:
                    conviction += 0.3
                    reasons.append("Bullish engulfing pattern")
            elif curr['close'] < curr['open'] and prev['close'] > prev['open']:
                if curr['close'] < prev['open'] and curr['open'] > prev['close']:
                    conviction -= 0.3
                    reasons.append("Bearish engulfing pattern")
        
        conviction = np.clip(conviction, -1.0, 1.0)
        confidence = min(abs(conviction) * 1.3, 1.0)
        
        return {
            'agent': self.name,
            'conviction': float(conviction),
            'confidence': float(confidence),
            'signal': 'LONG' if conviction > 0.15 else ('SHORT' if conviction < -0.15 else 'NEUTRAL'),
            'reasons': reasons
        }

class DebateProtocol:
    """
    Fuses multiple agent opinions into a single consensus signal.
    Uses confidence-weighted averaging with risk manager veto power.
    """
    def __init__(self):
        self.macro = MacroAnalyst()
        self.risk = RiskManager()
        self.sniper = MicroSniper()
        self.agents = [self.macro, self.risk, self.sniper]
        self.debate_log = []
    
    def run_debate(self, market_state: dict) -> dict:
        """
        Run a full debate round among all agents.
        Returns consensus signal and individual opinions.
        """
        opinions = {}
        for agent in self.agents:
            try:
                opinion = agent.analyze(market_state)
                opinions[agent.name] = opinion
            except Exception as e:
                opinions[agent.name] = {
                    'agent': agent.name, 'conviction': 0, 'confidence': 0,
                    'signal': 'ERROR', 'reasons': [str(e)]
                }
        
        # Check for Risk Manager veto
        risk_opinion = opinions.get('RiskManager', {})
        veto = risk_opinion.get('veto', False)
        
        if veto:
            # Risk manager overrides everything
            consensus_conviction = risk_opinion['conviction']
            consensus_confidence = 0.9
            consensus_signal = 'EMERGENCY_REDUCE'
        else:
            # Weighted average of all agents
            total_weight = 0
            weighted_conviction = 0
            
            for agent in self.agents:
                op = opinions[agent.name]
                w = agent.dynamic_weight * op['confidence']
                weighted_conviction += op['conviction'] * w
                total_weight += w
            
            if total_weight > 0:
                consensus_conviction = weighted_conviction / total_weight
            else:
                consensus_conviction = 0
            
            # Check for unanimous agreement (high consensus)
            convictions = [opinions[a.name]['conviction'] for a in self.agents]
            all_same_sign = all(c > 0 for c in convictions) or all(c < 0 for c in convictions)
            
            if all_same_sign and all(abs(c) > 0.2 for c in convictions):
                consensus_confidence = 0.95  # Unanimous = very high confidence
                consensus_conviction *= 1.3  # Amplify
                consensus_signal = 'STRONG_LONG' if consensus_conviction > 0 else 'STRONG_SHORT'
            else:
                consensus_confidence = np.mean([opinions[a.name]['confidence'] for a in self.agents])
                if abs(consensus_conviction) > 0.3:
                    consensus_signal = 'LONG' if consensus_conviction > 0 else 'SHORT'
                else:
                    consensus_signal = 'NEUTRAL'
        
        consensus_conviction = float(np.clip(consensus_conviction, -1.0, 1.0))
        
        result = {
            'consensus_conviction': consensus_conviction,
            'consensus_confidence': float(consensus_confidence),
            'consensus_signal': consensus_signal,
            'veto_active': veto,
            'opinions': opinions,
            'timestamp': datetime.now().isoformat()
        }
        
        self.debate_log.append(result)
        return result
    
    def format_debate_summary(self, result: dict) -> str:
        """Format debate result for log output."""
        lines = []
        for name, op in result['opinions'].items():
            emoji = {'MacroAnalyst': '🌍', 'RiskManager': '🛡️', 'MicroSniper': '🎯'}.get(name, '?')
            signal = op.get('signal', '?')
            conv = op['conviction']
            bar = int(abs(conv) * 10)
            ch = '+' if conv >= 0 else '-'
            lines.append(f"  {emoji} {name:14s}: {signal:8s} [{ch*bar}{'.'*(10-bar)}] {conv:+.3f}")
            if op.get('reasons'):
                for r in op['reasons'][:2]:
                    lines.append(f"     └─ {r}")
        
        veto_str = " 🚨 VETO" if result['veto_active'] else ""
        lines.append(f"  ═══ CONSENSUS: {result['consensus_signal']} "
                     f"[{result['consensus_conviction']:+.3f}] "
                     f"conf={result['consensus_confidence']:.2f}{veto_str}")
        return "\n".join(lines)

if __name__ == '__main__':
    import ccxt
    print("Testing Multi-Agent Debate Protocol...")
    
    exchange = ccxt.kraken({'enableRateLimit': True})
    klines = exchange.fetch_ohlcv('BTC/USDT', '1m', limit=100)
    df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    
    from backend.rl.sentiment import SentimentFetcher
    sentiment = SentimentFetcher().fetch_all()
    
    market_state = {
        'ohlcv_1m': df,
        'sentiment': sentiment,
        'roi': -0.5,
        'position': 0.3,
    }
    
    debate = DebateProtocol()
    result = debate.run_debate(market_state)
    
    print(f"\n{'='*55}")
    print(f"  MULTI-AGENT DEBATE")
    print(f"{'='*55}")
    print(debate.format_debate_summary(result))
