# AutoBTCTrading V2: Multi-Agent Architecture
## 深度规划 - 从 MVP 到盈利

---

## 📊 架构总览

```
┌─────────────────────────────────────────────────────────────────┐
│                      COORDINATOR AGENT                          │
│                 (Temporal Workflow Engine)                       │
│  - 任务分发与调度                                                 │
│  - Agent 生命周期管理                                             │
│  - 失败重试与恢复                                                 │
│  - 性能监控与告警                                                 │
└─────────────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
   ┌────▼─────┐        ┌───▼──────┐      ┌────▼─────┐
   │ Strategy │        │  Research │      │   Risk   │
   │  Agent   │        │   Agent   │      │  Agent   │
   └────┬─────┘        └───┬──────┘      └────┬─────┘
        │                  │                   │
   ┌────▼─────┐      ┌─────▼─────────┐  ┌─────▼──────────┐
   │Backtest  │      │   Data Mining │  │   Execution    │
   │  Agent   │      │     Agent     │  │    Agent       │
   └──────────┘      └───────────────┘  └────────────────┘
                                            │
                                     ┌──────▼──────┐
                                     │ Monitoring  │
                                     │   Agent     │
                                     └─────────────┘
```

---

## 🎯 Agent 角色定义

### 1️⃣ Coordinator Agent（协调器）

**职责**:
- 整体任务编排与调度
- Agent 间通信协调
- 系统状态监控
- 异常处理与恢复

**能力**:
```python
class CoordinatorAgent:
    """V2 核心协调器，基于 Temporal"""

    # 任务调度
    def schedule_task(self, task: Task) -> str:
        """调度任务到合适的工作流"""

    def distribute_workload(self, agents: List[Agent]) -> Dict:
        """根据负载均衡原则分发任务"""

    # 生命周期管理
    def spawn_agent(self, agent_type: AgentType, config: Config) -> Agent:
        """动态创建 Agent 实例"""

    def terminate_agent(self, agent_id: str, reason: str) -> bool:
        """优雅终止 Agent"""

    # 监控与告警
    def monitor_system_health(self) -> HealthStatus:
        """监控所有 Agent 状态"""

    def trigger_emergency_halt(self) -> None:
        """触发全局紧急停止"""

    # 失败恢复
    def retry_failed_task(self, task: Task, max_retries: int) -> bool:
        """失败任务重试"""

    def restore_state(self, checkpoint: str) -> bool:
        """从检查点恢复系统状态"""
```

**触发场景**:
- 定时任务（每日数据更新、模型训练）
- 用户请求（启动新策略、暂停交易）
- 异常事件（市场异常、系统故障）
- Agent 间协作（策略研发需要回测）

---

### 2️⃣ Strategy Agent（策略专家）

**职责**:
- 策略研发与创新
- 策略参数优化
- 策略组合配置
- 策略性能评估

**能力**:
```python
class StrategyAgent:
    """策略研发专家"""

    # 策略研发
    def create_strategy(self, template: StrategyTemplate, params: Dict) -> Strategy:
        """从模板创建新策略"""

    def evolve_strategy(self, strategy: Strategy, mutation_rate: float) -> Strategy:
        """使用遗传算法进化策略"""

    def hybridize_strategies(self, strategies: List[Strategy]) -> Strategy:
        """策略杂交"""

    # 参数优化
    def optimize_parameters(self, strategy: Strategy, opt_method: str = "bayesian") -> Dict:
        """超参数优化（Bayesian / Grid / Random / Optuna）"""

    def walk_forward_optimization(self, strategy: Strategy, window_size: int) -> List[Dict]:
        """滚动窗口优化"""

    # 策略组合
    def create_portfolio(self, strategies: List[Strategy], weights: np.ndarray) -> Portfolio:
        """创建策略组合"""

    def optimize_portfolio_weights(self, portfolio: Portfolio, risk_free_rate: float) -> np.ndarray:
        """优化组合权重（Mean-Variance / Risk Parity）"""

    # 性能评估
    def backtest_strategy(self, strategy: Strategy, data: pd.DataFrame) -> BacktestResult:
        """回测单个策略"""

    def evaluate_metrics(self, result: BacktestResult) -> Metrics:
        """计算性能指标（Sharpe, Sortino, MaxDD, WinRate, etc.）"""

    def compare_strategies(self, results: List[BacktestResult]) -> ComparisonReport:
        """多策略对比分析"""
```

**支持的策略类型**:
```
Strategy Pool:
├── MeanReversion (均值回归)
│   ├── BollingerBands
│   ├── RSI_Reversion
│   └── StatisticalArb
├── Momentum (动量)
│   ├── Breakout
│   ├── TrendFollowing
│   └── MACD_Momentum
├── Arbitrage (套利)
│   ├── CrossExchangeArbitrage
│   ├── FundingRateArbitrage
│   └── TriangularArbitrage
├── GridTrading (网格)
│   ├── StaticGrid
│   ├── DynamicGrid
│   └── InfinityGrid
├── AI_Predictive (AI预测)
│   ├── LSTM_Predictor
│   ├── Transformer_Predictor
│   └── ReinforcementLearning (PPO/A2C/SAC)
└── Hybrid (混合)
    ├── Trend_Reversion
    ├── Momentum_Grid
    └── AI_Classic_Hybrid
```

---

### 3️⃣ Backtest Agent（回测专家）

**职责**:
- 高性能回测引擎
- 多维度结果分析
- 滑点与手续费模拟
- 回测报告生成

**能力**:
```python
class BacktestAgent:
    """专业回测引擎"""

    # 回测执行
    def backtest(self, strategy: Strategy, config: BacktestConfig) -> BacktestResult:
        """执行回测"""

    def parallel_backtest(self, strategies: List[Strategy]) -> List[BacktestResult]:
        """并行回测多个策略"""

    def monte_carlo_simulation(self, strategy: Strategy, n_simulations: int) -> MonteCarloResult:
        """蒙特卡洛模拟"""

    # 数据模拟
    def simulate_slippage(self, orders: List[Order], slippage_model: str) -> List[Order]:
        """滑点模拟（Constant / Linear / Volume-Dependent）"""

    def simulate_fees(self, trades: List[Trade], fee_structure: Dict) -> List[Trade]:
        """手续费计算"""

    # 结果分析
    def generate_equity_curve(self, result: BacktestResult) -> pd.DataFrame:
        """生成权益曲线"""

    def analyze_drawdowns(self, result: BacktestResult) -> DrawdownAnalysis:
        """回撤分析"""

    def calculate_tail_risk(self, returns: pd.Series) -> TailRiskMetrics:
        """尾部风险（VaR, CVaR）"""

    # 报告生成
    def generate_report(self, result: BacktestResult, format: str = "html") -> str:
        """生成回测报告"""

    def export_trades(self, result: BacktestResult, format: str = "csv") -> str:
        """导出交易记录"""
```

**回测优化技术**:
```python
# 向量化回测（10x-100x 加速）
class VectorizedBacktestEngine:
    """使用 NumPy 向量化操作加速回测"""

# 并行回测（多核利用）
class ParallelBacktestEngine:
    """使用 ProcessPoolExecutor 并行执行"""

# GPU 加速回测
class GPUBacktestEngine:
    """使用 CuPy / Numba 加速"""
```

---

### 4️⃣ Research Agent（研究专家）

**职责**:
- 市场数据分析
- 新闻/社交媒体情绪分析
- 因子挖掘与验证
- 研究报告生成

**能力**:
```python
class ResearchAgent:
    """市场研究专家"""

    # 数据挖掘
    def collect_market_data(self, symbols: List[str], timeframe: str) -> pd.DataFrame:
        """收集市场数据"""

    def analyze_order_flow(self, data: pd.DataFrame) -> OrderFlowAnalysis:
        """订单流分析"""

    def analyze_funding_rates(self, exchange: str) -> FundingRateAnalysis:
        """资金费率分析"""

    # 因子挖掘
    def discover_factors(self, data: pd.DataFrame, method: str = "autoencoder") -> List[Factor]:
        """因子发现（PCA / Autoencoder / Genetic）"""

    def validate_factor(self, factor: Factor, data: pd.DataFrame) -> FactorValidation:
        """因子有效性验证"""

    # 情绪分析
    def analyze_sentiment(self, news: List[str]) -> SentimentScore:
        """新闻/社交媒体情绪分析"""

    def detect_regime(self, data: pd.DataFrame) -> MarketRegime:
        """市场状态识别（Trending / Ranging / Volatile）"""

    # 报告生成
    def generate_daily_report(self) -> DailyReport:
        """生成每日市场报告"""

    def generate_factor_report(self, factors: List[Factor]) -> FactorReport:
        """生成因子研究报告"""
```

**支持的数据源**:
```
Data Sources:
├── Exchange APIs (Binance, Bybit, OKX, Bitget)
├── Order Book Data (Level 2 / Level 3)
├── News APIs (Twitter, Reddit, NewsSites)
├── On-chain Data (CryptoQuant, Glassnode)
├── Macro Data (FRED, Trading Economics)
└── Alternative Data (Google Trends, Options Flow)
```

---

### 5️⃣ Risk Agent（风险专家）

**职责**:
- 实时风险监控
- 止损/止盈执行
- 仓位管理
- 风险报告生成

**能力**:
```python
class RiskAgent:
    """风险控制专家"""

    # 风险监控
    def monitor_risk(self, positions: List[Position]) -> RiskStatus:
        """实时监控风险指标"""

    def calculate_var(self, portfolio: Portfolio, confidence: float) -> float:
        """计算 VaR（Value at Risk）"""

    def calculate_cvar(self, portfolio: Portfolio, confidence: float) -> float:
        """计算 CVaR（Conditional VaR）"""

    # 风险限制
    def check_position_limit(self, symbol: str, size: float) -> bool:
        """检查单币种仓位限制"""

    def check_leverage_limit(self, leverage: float) -> bool:
        """检查杠杆限制"""

    def check_daily_loss_limit(self, pnl: float) -> bool:
        """检查日亏损限制"""

    # 风险控制
    def execute_stop_loss(self, position: Position, price: float) -> Order:
        """执行止损"""

    def execute_take_profit(self, position: Position, price: float) -> Order:
        """执行止盈"""

    def adjust_position_size(self, signal: Signal, risk_pct: float) -> float:
        """根据风险百分比调整仓位"""

    # 风险报告
    def generate_risk_report(self) -> RiskReport:
        """生成风险报告"""

    def stress_test(self, portfolio: Portfolio, scenarios: List[Scenario]) -> StressTestResult:
        """压力测试"""
```

**风险指标**:
```
Risk Metrics:
├── VaR (Value at Risk)
├── CVaR (Conditional VaR)
├── Max Drawdown
├── Sharpe Ratio
├── Sortino Ratio
├── Win Rate
├── Profit Factor
├── Expected Shortfall
└── Kelly Criterion
```

---

### 6️⃣ Execution Agent（执行专家）

**职责**:
- 订单执行
- 滑点优化
- 多交易所套利
- 执行报告生成

**能力**:
```python
class ExecutionAgent:
    """交易执行专家"""

    # 订单执行
    def execute_market_order(self, signal: Signal) -> ExecutionResult:
        """执行市价单"""

    def execute_limit_order(self, signal: Signal, price: float) -> ExecutionResult:
        """执行限价单"""

    def execute_iceberg_order(self, signal: Signal, slices: int) -> List[ExecutionResult]:
        """执行冰山单（大单拆分）"""

    # 套利执行
    def execute_cross_exchange_arbitrage(self, opportunity: ArbitrageOpportunity) -> List[ExecutionResult]:
        """执行跨交易所套利"""

    def execute_funding_arbitrage(self, opportunity: FundingArbitrage) -> ExecutionResult:
        """执行资金费率套利"""

    # 滑点优化
    def optimize_execution_price(self, order: Order, market_depth: OrderBook) -> float:
        """根据市场深度优化成交价格"""

    def smart_routing(self, order: Order, exchanges: List[Exchange]) -> ExecutionResult:
        """智能路由到最优交易所"""

    # 报告生成
    def generate_execution_report(self) -> ExecutionReport:
        """生成执行报告"""
```

**执行模式**:
```
Execution Modes:
├── Paper Trading (模拟交易)
├── Shadow Trading (影子交易 - 记录但不执行)
├── Live Trading (实盘交易)
└── A/B Testing (A/B 测试)
```

---

### 7️⃣ Monitoring Agent（监控专家）

**职责**:
- 系统性能监控
- 异常检测与告警
- 日志管理
- 性能报告生成

**能力**:
```python
class MonitoringAgent:
    """系统监控专家"""

    # 性能监控
    def monitor_latency(self) -> LatencyMetrics:
        """监控系统延迟"""

    def monitor_throughput(self) -> ThroughputMetrics:
        """监控系统吞吐量"""

    def monitor_agent_health(self, agents: List[Agent]) -> HealthStatus:
        """监控所有 Agent 状态"""

    # 异常检测
    def detect_anomalies(self, metrics: TimeSeries) -> List[Anomaly]:
        """异常检测（Isolation Forest / LSTM-AE）"""

    def detect_market_anomaly(self, data: pd.DataFrame) -> MarketAnomaly:
        """市场异常检测"""

    # 告警管理
    def send_alert(self, alert: Alert, channel: str = "telegram") -> bool:
        """发送告警（Telegram / Email / Webhook）"""

    def alert_history(self, time_range: Tuple[datetime, datetime]) -> List[Alert]:
        """查询告警历史"""

    # 日志管理
    def collect_logs(self, level: str, time_range: Tuple[datetime, datetime]) -> List[LogEntry]:
        """收集日志"""

    def analyze_logs(self, logs: List[LogEntry]) -> LogAnalysis:
        """日志分析"""

    # 报告生成
    def generate_performance_report(self) -> PerformanceReport:
        """生成性能报告"""

    def generate_uptime_report(self) -> UptimeReport:
        """生成可用性报告"""
```

**监控指标**:
```
Monitoring Metrics:
├── System: CPU, Memory, Disk, Network
├── Application: Latency, Throughput, Error Rate
├── Trading: PnL, Win Rate, Drawdown, Sharpe
├── Model: Prediction Accuracy, Reward, Loss
└── Market: Volatility, Volume, Spread
```

---

## 🔄 Agent 协作模式

### 1. 策略研发流程

```mermaid
graph TD
    A[Research Agent] -->|市场分析| B[Strategy Agent]
    B -->|创建策略| C[Backtest Agent]
    C -->|回测结果| B
    B -->|参数优化| C
    C -->|优化结果| B
    B -->|最终策略| D[Risk Agent]
    D -->|风险评估| E[Coordinator Agent]
    E -->|批准策略| F[Execution Agent]
```

### 2. 日常交易流程

```mermaid
graph TD
    A[Monitoring Agent] -->|启动交易| E[Execution Agent]
    B[Research Agent] -->|市场信号| E
    C[Strategy Agent] -->|交易信号| E
    E -->|订单执行| D[Risk Agent]
    D -->|风险检查| E
    E -->|执行结果| A
    A -->|性能报告| F[Coordinator Agent]
```

### 3. 异常处理流程

```mermaid
graph TD
    A[Monitoring Agent] -->|检测到异常| B[Coordinator Agent]
    B -->|评估风险| C[Risk Agent]
    C -->|决策| B
    B -->|触发止损| E[Execution Agent]
    B -->|暂停交易| D[All Agents]
    B -->|发送告警| A
```

---

## 📅 长任务执行计划

### Phase 1: 基础设施搭建 (2-3 个月)

**目标**: 建立 Agent 协作框架

**任务**:
1. **Week 1-2**: 设计 Agent 接口与通信协议
   - 定义 `Agent` 基类
   - 设计消息格式（JSON Schema）
   - 实现 Redis Pub/Sub 通信层

2. **Week 3-4**: 实现 Coordinator Agent
   - 基于 Temporal 的工作流引擎
   - Agent 注册与发现机制
   - 任务调度器

3. **Week 5-8**: 实现核心 Agents (Strategy, Backtest, Execution)
   - Strategy Agent: 策略模板系统
   - Backtest Agent: 向量化回测引擎
   - Execution Agent: 订单执行框架

4. **Week 9-12**: 集成与测试
   - Agent 协作测试
   - 性能基准测试
   - 文档编写

**交付物**:
```
backend/agents/
├── __init__.py
├── base.py              # Agent 基类
├── coordinator.py       # Coordinator Agent
├── strategy.py          # Strategy Agent
├── backtest.py          # Backtest Agent
└── execution.py         # Execution Agent

backend/protocol/
├── __init__.py
├── messages.py          # 消息定义
├── schemas.py           # JSON Schema 验证
└── redis_bus.py         # Redis 通信层

workflows/
├── strategy_research.yaml      # 策略研发工作流
├── daily_trading.yaml          # 每日交易工作流
└── risk_management.yaml        # 风险管理工作流
```

---

### Phase 2: 策略研发系统 (2-3 个月)

**目标**: 自动化策略研发流程

**任务**:
1. **Week 1-4**: 完善 Strategy Agent
   - 策略模板库（10+ 策略）
   - 遗传算法优化
   - 贝叶斯超参数优化

2. **Week 5-8**: 完善 Backtest Agent
   - 向量化回测引擎
   - 并行回测框架
   - 蒙特卡洛模拟

3. **Week 9-12**: 集成 Research Agent
   - 市场数据采集
   - 因子挖掘
   - 市场状态识别

**交付物**:
```
backend/strategies/
├── __init__.py
├── templates/           # 策略模板
│   ├── mean_reversion.py
│   ├── momentum.py
│   ├── arbitrage.py
│   └── grid_trading.py
└── registry.py          # 策略注册表

backend/backtest/
├── __init__.py
├── engine.py            # 回测引擎
├── vectorized.py        # 向量化优化
└── monte_carlo.py       # 蒙特卡洛模拟

backend/research/
├── __init__.py
├── data_collector.py    # 数据采集
├── factor_mining.py     # 因子挖掘
└── regime_detection.py  # 市场状态识别
```

---

### Phase 3: 实盘交易系统 (2-3 个月)

**目标**: 实现全自动实盘交易

**任务**:
1. **Week 1-4**: 完善 Risk Agent
   - 实时风险监控
   - 动态止损/止盈
   - 仓位管理

2. **Week 5-8**: 完善 Execution Agent
   - 多交易所支持
   - 套利执行
   - 滑点优化

3. **Week 9-12**: 完善 Monitoring Agent
   - 系统监控
   - 异常检测
   - 告警系统

**交付物**:
```
backend/risk/
├── __init__.py
├── monitor.py           # 风险监控
├── limits.py            # 风险限制
└── controls.py          # 风险控制

backend/execution/
├── __init__.py
├── order_router.py      # 订单路由
├── arbitrage.py         # 套利执行
└── slippage_optimizer.py # 滑点优化

backend/monitoring/
├── __init__.py
├── metrics.py           # 指标采集
├── anomaly_detector.py  # 异常检测
└── alerts.py            # 告警系统
```

---

### Phase 4: 优化与盈利 (2-3 个月)

**目标**: 持续优化，实现稳定盈利

**任务**:
1. **Week 1-4**: 性能优化
   - 回测性能优化（GPU 加速）
   - 实时交易延迟优化
   - 数据库优化

2. **Week 5-8**: 策略组合优化
   - 多策略组合
   - 动态权重调整
   - 风险平价模型

3. **Week 9-12**: 生产部署
   - Docker 容器化
   - Kubernetes 编排
   - 监控与日志

**交付物**:
```
docker/
├── Dockerfile.agent
├── docker-compose.yml
└── k8s/
    ├── deployment.yaml
    └── service.yaml

docs/
├── DEPLOYMENT.md
├── OPERATIONS.md
└── TROUBLESHOOTING.md
```

---

## 🎯 盈利目标与 KPI

### KPI 体系

```
Financial KPIs:
├── Daily Return: > 0.3%
├── Monthly Return: > 8%
├── Annualized Sharpe: > 3.0
├── Max Drawdown: < 15%
├── Win Rate: > 55%
└── Profit Factor: > 1.8

Operational KPIs:
├── System Uptime: > 99.9%
├── Latency (Signal → Order): < 100ms
├── Backtest Speed: > 10,000 ticks/s
└── Alert Response Time: < 60s
```

### 盈利路径

**Month 1-3**: 研发期
- 目标: 完成基础设施，不追求盈利
- 资金: Paper Trading

**Month 4-6**: 测试期
- 目标: 验证策略有效性，微调参数
- 资金: $1,000 - $5,000
- 目标收益: 月化 3-5%

**Month 7-9**: 扩张期
- 目标: 扩大资金规模，优化策略组合
- 资金: $10,000 - $50,000
- 目标收益: 月化 5-8%

**Month 10-12**: 稳定期
- 目标: 实现稳定盈利，自动化运营
- 资金: $100,000+
- 目标收益: 月化 8-12%

---

## 🔐 风险控制

### 风险层级

```
Risk Controls:
├── Level 1: 单笔交易风险
│   ├── Max Position Size: 10% of capital
│   ├── Max Leverage: 5x
│   └── Stop Loss: -5%
├── Level 2: 日交易风险
│   ├── Max Daily Loss: 3% of capital
│   ├── Max Daily Trades: 100
│   └── Cooldown After Loss: 1 hour
├── Level 3: 周交易风险
│   ├── Max Weekly Loss: 10% of capital
│   └── Strategy Rotation: Weekly
└── Level 4: 月交易风险
    ├── Max Monthly Loss: 15% of capital
    └── Portfolio Rebalancing: Monthly
```

### 紧急停止机制

```python
class EmergencyHalt:
    """紧急停止机制"""

    def trigger_halt(self, reason: str) -> None:
        """触发紧急停止"""
        1. 立即停止所有开仓订单
        2. 平仓所有持仓
        3. 发送告警通知
        4. 记录日志与审计

    def halt_conditions(self) -> List[Condition]:
        """紧急停止条件"""
        return [
            Condition("max_daily_loss_reached"),
            Condition("max_monthly_loss_reached"),
            Condition("system_failure"),
            Condition("exchange_unreachable"),
            Condition("market_anomaly_detected"),
        ]
```

---

## 📊 技术栈

### 核心技术

```
Backend:
├── Python 3.12+
├── Temporal (Workflow Engine)
├── Redis (Message Bus)
├── PostgreSQL/TimescaleDB (Time-Series Data)
├── Vector DB (ChromaDB / Pinecone) - for embeddings

Machine Learning:
├── Stable-Baselines3 (RL)
├── PyTorch / TensorFlow
├── Scikit-learn
├── Optuna (Hyperparameter Optimization)
├── Ray (Distributed Computing)

Exchange APIs:
├── CCXT Pro (Unified Exchange API)
├── WebSocket (Real-time Data)
└── REST API (Trading)

Monitoring:
├── Prometheus (Metrics)
├── Grafana (Visualization)
├── ELK Stack (Logs)
└── Sentry (Error Tracking)
```

### Docker Compose 服务

```yaml
services:
  coordinator:
    image: nexus-coordinator:latest
    ports: ["8080:8080"]
    depends_on: [redis, postgres]

  strategy-agent:
    image: nexus-strategy:latest
    depends_on: [coordinator]

  backtest-agent:
    image: nexus-backtest:latest
    depends_on: [coordinator]

  research-agent:
    image: nexus-research:latest
    depends_on: [coordinator]

  risk-agent:
    image: nexus-risk:latest
    depends_on: [coordinator]

  execution-agent:
    image: nexus-execution:latest
    depends_on: [coordinator]

  monitoring-agent:
    image: nexus-monitoring:latest
    depends_on: [coordinator]

  redis:
    image: redis:7-alpine
    ports: ["6379:6379"]

  postgres:
    image: timescale/timescaledb:latest-pg15
    ports: ["5432:5432"]
    environment:
      POSTGRES_PASSWORD: ${DB_PASS}

  vector-db:
    image: chromadb/chroma:latest
    ports: ["8000:8000"]
```

---

## 🚀 下一步行动

### 立即开始（本周）

1. **创建 Agent 基础框架**
   ```bash
   cd D:\ydj\AutoBTCTrading
   mkdir -p backend/agents backend/protocol workflows
   ```

2. **定义 Agent 接口**
   ```python
   # backend/agents/base.py
   from abc import ABC, abstractmethod
   from typing import Any, Dict

   class Agent(ABC):
       @abstractmethod
       async def initialize(self) -> None:
           """初始化 Agent"""

       @abstractmethod
       async def process_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
           """处理消息"""

       @abstractmethod
       async def shutdown(self) -> None:
           """优雅关闭"""
   ```

3. **启动 Temporal Worker**
   ```bash
   # 安装 Temporal
   pip install temporalio

   # 启动 Temporal Server
   temporal server start-dev

   # 启动 Worker
   python -m temporalio worker --task-queue nexus-trading
   ```

---

_本文档是 AutoBTCTrading V2 的完整架构蓝图。每个 Phase 都有明确的任务列表和交付物。_

_下一步：选择一个 Phase，我开始帮你实现。_

