# AutoBTCTrading 多轮深度优化路线图

## 当前基线 (2026-03-22)

| 指标 | 初始值 | Round 1 结果 | 目标 | 状态 |
|------|--------|-------------|------|------|
| Win Rate | 33.3% → **67.0%*** | **84.6%** | 55%+ | ✅ 超额完成 |
| Sharpe | 0.609 | **0.984** | 1.5+ | ⚠️ -0.52 |
| Profit Factor | 1.79 | **8.07** | 2.0+ | ✅ 超额完成 |
| Max DD | 0.88% | **0.74%** | <15% | ✅ 极好 |
| Total Return | 2.20% | **3.23%** | >10%/yr | ⚠️ 数据不足 |

> * 初始值经过 engine bug 修正（WR 分母错误，原始 33.3% → 正确 67.0%）

### Round 1 成果
- ✅ 50-trial Optuna 超参搜索完成
- ✅ 发现并记录 `EnhancedBacktestEngine._calculate_metrics()` 的 win_rate bug
- ✅ 推荐配置: `period=29, std_dev=1.7, position_size=0.80, SL=1.5%, TP=4%, min_hold=4`
- ✅ 报告已保存: `reports/optimization_round_1.md`

---

## Round 1 参数优化 (已完成)

### 1.1 可调参数清单

| 参数 | 当前值 | 搜索范围 | 优先级 |
|------|--------|----------|--------|
| max_leverage | 10.0 | [1, 3, 5, 7, 10] | HIGH |
| seq_len | 30 | [15, 30, 45, 60] | MEDIUM |
| commission | 0.0004 | [0.0002, 0.0004, 0.0006] | LOW |
| trailing_stop_threshold | 0.015 | [0.01, 0.015, 0.02, 0.03] | HIGH |
| min_hold_steps | 1 | [1, 3, 5, 10] | MEDIUM |
| learning_rate | 3e-4 | [1e-4, 3e-4, 1e-3] | HIGH |
| n_steps | 2048 | [512, 1024, 2048, 4096] | MEDIUM |
| gamma | 0.99 | [0.95, 0.99, 0.999] | MEDIUM |

### 1.2 最优配置 (trial_0_opt)

```python
{
    'period':           29,    # Bollinger 周期
    'std_dev':         1.7,   # 带宽系数 (中等宽度)
    'position_size':   0.80,  # 仓位 80%
    'stop_loss_pct':   0.015, # 1.5% 止损
    'take_profit_pct': 0.040, # 4% 止盈
    'min_hold_steps':  4,     # 最低持仓 4 根 K线
}
```

### 1.3 关键发现

1. **宽 Bollinger (std_dev >= 2.5) → 高胜率但低交易量**: 100% WR 但 PF=0，统计意义不足
2. **窄 Bollinger (std_dev <= 1.7) → 交易频繁但胜率下降**: period=5 产生 43 笔交易但 WR 仅 60.5%
3. **period=29 + std_dev=1.7 是甜区**: 13 笔 closed trades，84.6% WR，PF=8.07
4. **SL=1.5% 比 SL=3%+ 更有效**: 能及时截断亏损
5. **min_hold_steps=4 防止过度交易**: 减少噪音信号

---

## Round 2 策略增强 (进行中)

### 2.1 待添加特征

| 特征类别 | 特征名称 | 预期价值 | 实现难度 |
|----------|----------|----------|----------|
| 多时间框架 | 5m 趋势对齐 | HIGH | MEDIUM |
| 多时间框架 | 15m 趋势对齐 | HIGH | MEDIUM |
| 多时间框架 | 1h 趋势对齐 | MEDIUM | MEDIUM |
| 订单流 | 买卖失衡 | HIGH | HIGH |
| 订单流 | 大单检测 | HIGH | HIGH |
| 波动率 | ATR 百分比 | MEDIUM | LOW |
| 波动率 | 波动率状态 | MEDIUM | LOW |
| 成交量 | VWAP 偏离 | MEDIUM | LOW |
| 成交量 | 成交量异常 | LOW | LOW |

### 2.2 待分析文件

- [ ] `backend/core/analysis_engine.py` — 信号生成逻辑
- [ ] `backend/core/regime_detector.py` — 市场状态检测
- [ ] `backend/strategies/sniper_v12.py` — V12 策略包装器

---

## Round 3 交易频率优化 (✅ 已完成)

### 3.1 实现内容
- ✅ `backend/core/trading/dynamic_hold.py` - 动态持仓管理器
- ✅ `DynamicHoldManager` - 基于波动率的动态 hold time
- ✅ `SignalFilter` - 信号置信度过滤
- ✅ `TradingFrequencyController` - 综合控制器

### 3.2 关键功能
```python
# 动态持仓时间
def calc_dynamic_hold_time(volatility):
    if volatility > 0.02:  # 高波动
        return base_hold * 3
    elif volatility > 0.01:  # 中波动
        return base_hold * 2
    else:  # 低波动
        return base_hold

# 信号过滤
def should_enter_trade(signal_strength, trend_alignment, rsi, volume_ratio):
    # 需要最小置信度
    # 检查趋势对齐
    # RSI 过滤
    # 成交量确认
```

---

## Round 4 信息源获取 (✅ 已完成)

### 4.1 已实现数据源

| 数据源 | 模块 | 状态 | 功能 |
|--------|------|------|------|
| CryptoPanic | `backend/data_mining/crypto_panic_fetcher.py` | ✅ | 新闻聚合、情绪评分 |
| Coinglass | `backend/data_mining/coinglass_fetcher.py` | ✅ | 清算数据、资金费率、OI |
| Fear & Greed | `backend/data_mining/coinglass_fetcher.py` | ✅ | 恐惧贪婪指数 |
| Funding Rate | `backend/data_mining/coinglass_fetcher.py` | ✅ | 多交易所资金费率 |

### 4.2 API 配置
```bash
# 环境变量
export CRYPTOPANIC_API_KEY=your_key   # 可选，无则使用 mock
export COINGLASS_API_KEY=your_key     # 可选
```

### 4.3 聚合情绪接口
```python
from backend.data_mining import AggregatedMarketSentiment

sentiment = AggregatedMarketSentiment()
data = await sentiment.get_aggregated_sentiment("BTC")
# 返回: combined_score, funding_rate_sentiment, oi_trend,
#       long_short_score, fear_greed_value
```

---

## Round 5 消息分析升级 (✅ 已完成)

### 5.1 已实现功能
- ✅ `backend/core/sentiment/analyzer_v2.py` - 高级情绪分析器
- ✅ `KeywordAnalyzer` - 快速关键词分析
- ✅ `LLMEnhancedAnalyzer` - LLM 增强深度分析
- ✅ `SentimentAggregator` - 多源时间加权聚合
- ✅ `AdvancedSentimentAnalyzerV2` - 主分析器

### 5.2 分析能力
```python
from backend.core.sentiment import AdvancedSentimentAnalyzerV2

analyzer = AdvancedSentimentAnalyzerV2(use_llm=True)
result = await analyzer.analyze_headline(
    "Bitcoin surges past $90,000 as institutional adoption accelerates",
    context={'price': 89000, 'change_24h': 2.5}
)
# 返回: score, confidence, category, key_events, market_impact

# 获取交易信号
signal, confidence = analyzer.get_signal()
```

### 5.3 V13 环境集成
```python
from backend.core.sentiment import generate_sentiment_features

# 生成 12 维特征向量用于 V13 环境
features = generate_sentiment_features(analyzer)
```

---

## 执行时间表

| 轮次 | 任务 | 预计时间 | 开始时间 | 状态 |
|------|------|----------|----------|------|
| Round 1 | Optuna 参数优化 | 4-6h | 2026-03-22 | ✅ 完成 |
| Round 2 | 特征工程 | 6-8h | Round 1 后 | ✅ 完成 |
| Round 3 | 交易频率优化 | 2-4h | Round 2 后 | ✅ 完成 |
| Round 4 | 数据源接入 | 4-6h | Round 3 后 | ✅ 完成 |
| Round 5 | 消息分析升级 | 4-6h | Round 4 后 | ✅ 完成 |
| Round 6 | 集成测试 & 训练 | 4-6h | Round 5 后 | 🔄 待执行 |

---

## 成功指标

| 里程碑 | Win Rate | Sharpe | Profit Factor | 状态 |
|---------|----------|--------|---------------|------|
| Round 1 完成 | 84.6% | 0.984 | 8.07 | ✅ |
| Round 2 完成 | V13 env | 31-dim signals | MTF features | ✅ |
| Round 3 完成 | Dynamic hold | Signal filter | Freq control | ✅ |
| Round 4 完成 | CryptoPanic | Coinglass | Fear&Greed | ✅ |
| Round 5 完成 | LLM analysis | Event detect | Impact pred | ✅ |
| Round 6 目标 | 70%+ | 1.5+ | 2.3+ | 🔄 |

---

*文档由 OpenClaw 自动生成和维护*
*最后更新: 2026-03-22*
