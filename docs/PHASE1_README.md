# AutoBTCTrading V2 - Phase 1: Multi-Agent Infrastructure

## 📋 项目状态

✅ **Phase 1 完成** - 多 Agent 基础设施搭建完成

---

## 🎯 Phase 1 目标

建立多 Agent 协作系统的基础设施，实现：

- ✅ Agent 基类与接口定义
- ✅ 消息协议与通信机制
- ✅ 核心 Agents 实现（Coordinator, Strategy, Backtest, Execution, Risk）
- ✅ Agent 协作工作流
- ✅ 测试套件与验证

---

## 📁 项目结构

```
D:\ydj\AutoBTCTrading\
├── backend/
│   ├── agents/              # Agents 实现
│   │   ├── __init__.py
│   │   ├── base.py          # Agent 基类
│   │   ├── coordinator.py   # 协调器 Agent
│   │   ├── strategy.py      # 策略 Agent
│   │   ├── backtest.py      # 回测 Agent
│   │   ├── execution.py     # 执行 Agent
│   │   └── risk.py          # 风险 Agent
│   ├── protocol/            # 通信协议
│   │   ├── __init__.py
│   │   ├── messages.py      # 消息定义
│   │   └── redis_bus.py     # Redis 消息总线
│   └── tests/               # 测试
│       ├── __init__.py
│       └── test_agents.py   # Agent 测试
├── workflows/               # Temporal 工作流
│   ├── __init__.py
│   └── coordinator.py       # 工作流定义
├── scripts/                 # 脚本
│   └── start_agents.py      # 启动脚本
├── docs/                    # 文档
│   ├── V2_MULTI_AGENT_ARCHITECTURE.md
│   ├── V2_EXECUTION_ROADMAP.md
│   └── PHASE1_README.md
└── requirements_agent.txt   # 依赖
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
cd D:\ydj\AutoBTCTrading
pip install -r requirements_agent.txt
```

### 2. 运行测试

```bash
# 运行所有 Agent 测试
pytest backend/tests/test_agents.py -v -s
```

### 3. 启动 Agents（模拟模式）

```bash
python scripts/start_agents.py
```

### 4. 启动 Agents（Redis 模式）

```bash
# 首先启动 Redis
docker run -d -p 6379:6379 redis:7-alpine

# 然后启动 Agents
python scripts/start_agents.py --redis
```

---

## 🤖 Agents 详解

### Coordinator Agent（协调器）

**职责**:
- 任务分发与调度
- Agent 生命周期管理
- 失败重试与恢复
- 系统状态监控

**关键方法**:
- `assign_task()` - 分配任务
- `get_agent_status()` - 获取 Agent 状态
- `get_task_status()` - 获取任务状态

---

### Strategy Agent（策略专家）

**职责**:
- 策略创建与管理
- 参数优化
- 策略回测请求

**支持的策略类型**:
- `mean_reversion` - 均值回归（布林带）
- `momentum` - 动量（RSI）
- `grid_trading` - 网格交易
- `breakout` - 突破

**关键方法**:
- `_create_strategy()` - 创建策略
- `_optimize_strategy()` - 优化参数
- `list_strategies()` - 列出策略

---

### Backtest Agent（回测专家）

**职责**:
- 策略回测
- 性能指标计算
- 回测报告生成

**性能指标**:
- Total Return（总收益）
- Sharpe Ratio（夏普比率）
- Max Drawdown（最大回撤）
- Win Rate（胜率）

**关键方法**:
- `_backtest()` - 执行回测
- `get_backtest_result()` - 获取结果

---

### Execution Agent（执行专家）

**职责**:
- 订单执行
- Paper Trading 模拟
- 实盘交易（可选）

**执行模式**:
- `paper` - Paper Trading（默认）
- `live` - 实盘交易

**关键方法**:
- `_execute_order()` - 执行订单
- `_simulate_order()` - 模拟订单
- `get_paper_balance()` - 获取 Paper 余额

---

### Risk Agent（风险专家）

**职责**:
- 实时风险监控
- 订单风险检查
- 风险限制管理

**风险限制**（默认）:
- `max_position_size`: 0.01 (10%)
- `max_leverage`: 5
- `max_daily_loss`: 0.03 (3%)
- `max_daily_trades`: 100

**关键方法**:
- `_check_risk()` - 检查风险
- `get_risk_limits()` - 获取限制
- `set_risk_limit()` - 设置限制

---

## 📊 消息协议

### 消息类型

```python
class MessageType(Enum):
    # Coordinator → Agents
    TASK_ASSIGN = "task_assign"
    AGENT_START = "agent_start"
    AGENT_STOP = "agent_stop"
    EMERGENCY_HALT = "emergency_halt"

    # Strategy Agent
    STRATEGY_CREATE = "strategy_create"
    STRATEGY_OPTIMIZE = "strategy_optimize"
    STRATEGY_BACKTEST = "strategy_backtest"

    # Backtest Agent
    BACKTEST_REQUEST = "backtest_request"
    BACKTEST_RESULT = "backtest_result"

    # Execution Agent
    EXECUTE_ORDER = "execute_order"
    ORDER_FILLED = "order_filled"

    # Risk Agent
    RISK_CHECK = "risk_check"
    RISK_ALERT = "risk_alert"

    # Generic
    ACK = "ack"
    ERROR = "error"
    HEARTBEAT = "heartbeat"
```

---

## 🔄 Agent 协作工作流

### 策略研发工作流

```
1. Strategy Agent 创建策略
   ↓
2. Backtest Agent 回测策略
   ↓
3. Risk Agent 评估风险
   ↓
4. 返回完整报告
```

### 交易执行工作流

```
1. Research Agent 分析市场
   ↓
2. Strategy Agent 生成信号
   ↓
3. Risk Agent 检查风险
   ↓
4. Execution Agent 执行订单
```

---

## 🧪 测试

### 运行所有测试

```bash
pytest backend/tests/test_agents.py -v -s
```

### 测试覆盖

- ✅ Agent 生命周期
- ✅ 消息协议
- ✅ Strategy Agent
- ✅ Backtest Agent
- ✅ Execution Agent（Paper Trading）
- ✅ Risk Agent
- ✅ Agent 协作

---

## 📝 下一步（Phase 2）

Phase 2 将实现：

1. **策略系统增强**
   - 更多策略模板（10+）
   - 遗传算法优化
   - 贝叶斯超参数优化

2. **Research Agent**
   - 市场数据采集
   - 因子挖掘
   - 市场状态识别

3. **数据集成**
   - CCXT Pro 交易所 API
   - 实时数据流
   - 历史数据存储

4. **Monitoring Agent**
   - 系统监控
   - 异常检测
   - 告警系统

---

## 🔧 配置

### 环境变量

创建 `.env` 文件：

```env
# Redis
REDIS_URL=redis://localhost:6379/0

# Exchange API（可选，用于实盘交易）
EXCHANGE=binance
API_KEY=your_api_key
SECRET=your_secret

# Execution Mode
EXECUTION_MODE=paper

# Risk Limits
MAX_POSITION_SIZE=0.01
MAX_LEVERAGE=5
MAX_DAILY_LOSS=0.03
```

---

## 📚 文档

- **架构文档**: `docs/V2_MULTI_AGENT_ARCHITECTURE.md`
- **执行路线图**: `docs/V2_EXECUTION_ROADMAP.md`
- **本文件**: `docs/PHASE1_README.md`

---

## 🎉 Phase 1 完成总结

### ✅ 已完成

- [x] Agent 基类与接口
- [x] 消息协议与通信机制
- [x] Coordinator Agent
- [x] Strategy Agent
- [x] Backtest Agent
- [x] Execution Agent
- [x] Risk Agent
- [x] Temporal 工作流框架
- [x] Mock 消息总线
- [x] Redis 消息总线
- [x] 测试套件
- [x] 启动脚本
- [x] 文档

### 📊 代码统计

- **Agent 实现**: 5 个
- **代码行数**: ~4,000+ 行
- **测试用例**: 7+ 个
- **策略模板**: 4 个

### 🚀 性能

- 回测速度: > 10,000 ticks/s（目标）
- 消息延迟: < 100ms（目标）
- Agent 启动: < 1s

---

_🤖 AutoBTCTrading V2 - 由 Jerex 构建_
_📅 完成时间: 2026-03-17_
