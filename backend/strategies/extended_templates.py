"""
扩展策略模板库 - 更多交易策略
"""
from backend.agents.strategy import StrategyAgent


def register_extended_strategies(agent: StrategyAgent) -> None:
    """注册扩展策略模板"""

    # MACD 策略
    agent.strategy_registry["macd_v1"] = {
        "strategy_id": "macd_v1",
        "strategy_name": "MACD Crossover",
        "strategy_type": "momentum",
        "description": "基于 MACD 金叉死叉的动量策略",
        "params": {
            "fast_period": 12,
            "slow_period": 26,
            "signal_period": 9,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    # 双均线策略
    agent.strategy_registry["sma_crossover_v1"] = {
        "strategy_id": "sma_crossover_v1",
        "strategy_name": "SMA Crossover",
        "strategy_type": "trend",
        "description": "基于双均线交叉的趋势跟踪策略",
        "params": {
            "fast_period": 20,
            "slow_period": 50,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    # EMA 策略
    agent.strategy_registry["ema_crossover_v1"] = {
        "strategy_id": "ema_crossover_v1",
        "strategy_name": "EMA Crossover",
        "strategy_type": "trend",
        "description": "基于双 EMA 交叉的趋势跟踪策略",
        "params": {
            "fast_period": 12,
            "slow_period": 26,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    # Bollinger Bands 突破策略
    agent.strategy_registry["bollinger_breakout_v1"] = {
        "strategy_id": "bollinger_breakout_v1",
        "strategy_name": "Bollinger Bands Breakout",
        "strategy_type": "breakout",
        "description": "基于布林带突破的策略",
        "params": {
            "period": 20,
            "std_dev": 2.0,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    # Williams %R 策略
    agent.strategy_registry["williams_r_v1"] = {
        "strategy_id": "williams_r_v1",
        "strategy_name": "Williams %R",
        "strategy_type": "momentum",
        "description": "基于 Williams %R 的动量策略",
        "params": {
            "period": 14,
            "overbought": -20,
            "oversold": -80,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    # Stochastic 策略
    agent.strategy_registry["stochastic_v1"] = {
        "strategy_id": "stochastic_v1",
        "strategy_name": "Stochastic Oscillator",
        "strategy_type": "momentum",
        "description": "基于随机指标的趋势策略",
        "params": {
            "k_period": 14,
            "d_period": 3,
            "overbought": 80,
            "oversold": 20,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    # ATR 策略（波动性）
    agent.strategy_registry["atr_trailing_stop_v1"] = {
        "strategy_id": "atr_trailing_stop_v1",
        "strategy_name": "ATR Trailing Stop",
        "strategy_type": "volatility",
        "description": "基于 ATR 的动态止损策略",
        "params": {
            "atr_period": 14,
            "atr_multiplier": 2.0,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    # Ichimoku 策略
    agent.strategy_registry["ichimoku_v1"] = {
        "strategy_id": "ichimoku_v1",
        "strategy_name": "Ichimoku Cloud",
        "strategy_type": "trend",
        "description": "基于一目均衡表的趋势策略",
        "params": {
            "tenkan_period": 9,
            "kijun_period": 26,
            "senkou_span_b_period": 52,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    # Parabolic SAR 策略
    agent.strategy_registry["parabolic_sar_v1"] = {
        "strategy_id": "parabolic_sar_v1",
        "strategy_name": "Parabolic SAR",
        "strategy_type": "trend",
        "description": "基于抛物线 SAR 的趋势跟踪策略",
        "params": {
            "af": 0.02,
            "max_af": 0.2,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    # 均值回归 + 动量混合策略
    agent.strategy_registry["hybrid_momentum_reversion_v1"] = {
        "strategy_id": "hybrid_momentum_reversion_v1",
        "strategy_name": "Hybrid Momentum Reversion",
        "strategy_type": "hybrid",
        "description": "均值回归与动量的混合策略",
        "params": {
            "reversion_period": 20,
            "reversion_std": 2.0,
            "momentum_period": 14,
            "momentum_threshold": 50,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    # 三角套利策略
    agent.strategy_registry["triangular_arbitrage_v1"] = {
        "strategy_id": "triangular_arbitrage_v1",
        "strategy_name": "Triangular Arbitrage",
        "strategy_type": "arbitrage",
        "description": "三角套利策略（需要多交易所支持）",
        "params": {
            "min_profit_pct": 0.5,
            "max_slippage_pct": 0.1,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    # 统计套利策略
    agent.strategy_registry["statistical_arb_v1"] = {
        "strategy_id": "statistical_arb_v1",
        "strategy_name": "Statistical Arbitrage",
        "strategy_type": "arbitrage",
        "description": "统计套利策略（配对交易）",
        "params": {
            "lookback_period": 30,
            "entry_zscore": 2.0,
            "exit_zscore": 0.0,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    # 跨交易所套利策略
    agent.strategy_registry["cross_exchange_arbitrage_v1"] = {
        "strategy_id": "cross_exchange_arbitrage_v1",
        "strategy_name": "Cross Exchange Arbitrage",
        "strategy_type": "arbitrage",
        "description": "跨交易所套利策略",
        "params": {
            "min_profit_pct": 0.3,
            "max_slippage_pct": 0.1,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }


def get_strategy_templates() -> dict:
    """获取所有策略模板"""
    templates = {}

    # 原始模板（4个）
    templates["mean_reversion_v1"] = {
        "strategy_id": "mean_reversion_v1",
        "strategy_name": "Bollinger Bands Mean Reversion",
        "strategy_type": "mean_reversion",
        "description": "基于布林带的均值回归策略",
        "params": {
            "period": 20,
            "std_dev": 2.0,
            "entry_threshold": 0.1,
            "exit_threshold": 0.5,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    templates["momentum_v1"] = {
        "strategy_id": "momentum_v1",
        "strategy_name": "RSI Momentum",
        "strategy_type": "momentum",
        "description": "基于RSI的动量策略",
        "params": {
            "rsi_period": 14,
            "overbought": 70,
            "oversold": 30,
            "entry_threshold": 5,
            "exit_threshold": 5,
            "position_size": 0.1,
            "leverage": 1.0,
        },
        "status": "template",
    }

    templates["grid_v1"] = {
        "strategy_id": "grid_v1",
        "strategy_name": "Static Grid Trading",
        "strategy_type": "grid_trading",
        "description": "静态网格交易策略",
        "params": {
            "grid_count": 10,
            "upper_price": 60000,
            "lower_price": 40000,
            "grid_spacing": 2000,
            "grid_amount": 0.001,
            "leverage": 1.0,
        },
        "status": "template",
    }

    templates["breakout_v1"] = {
        "strategy_id": "breakout_v1",
        "strategy_name": "Price Breakout",
        "strategy_type": "breakout",
        "description": "价格突破策略",
        "params": {
            "lookback_period": 20,
            "threshold": 0.02,
            "stop_loss": 0.02,
            "take_profit": 0.05,
            "position_size": 0.1,
            "leverage": 2.0,
        },
        "status": "template",
    }

    # 扩展模板（12个）
    agent = StrategyAgent("temp", {})
    register_extended_strategies(agent)

    for key, template in agent.strategy_registry.items():
        if template.get("status") == "template":
            templates[key] = template

    return templates


if __name__ == "__main__":
    import json

    templates = get_strategy_templates()
    print(f"Total Strategy Templates: {len(templates)}")
    print("\nStrategy Templates:")
    for key, template in templates.items():
        print(f"  - {key}: {template['strategy_name']} ({template['strategy_type']})")

    # 保存到文件
    with open("D:/ydj/AutoBTCTrading/strategy_templates.json", "w") as f:
        json.dump(templates, f, indent=2)
    print(f"\nTemplates saved to strategy_templates.json")
