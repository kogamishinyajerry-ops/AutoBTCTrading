"""
Execution Agent - 交易执行专家
"""
import asyncio
import logging
import time
from typing import Dict, Any, List, Optional
import ccxt.pro as ccxt

from .base import Agent
from ..protocol.messages import MessageType, Message, create_ack


class ExecutionAgent(Agent):
    """交易执行 Agent - 负责订单执行与风险管理"""

    def __init__(self, agent_id: str = "execution_agent", config: Dict[str, Any] = None):
        super().__init__(agent_id, config or {})
        self.message_bus = config.get("message_bus")
        self.execution_mode = config.get("execution_mode", "paper")  # paper | live
        self.open_orders: Dict[str, Dict] = {}
        self.trade_history: List[Dict] = []
        self.exchange = None
        self.paper_balance = 100000.0
        self.paper_position = 0.0
        self.paper_entry_price = 0.0

    async def initialize(self) -> None:
        """初始化执行 Agent"""
        self.logger.info(f"⚡ Initializing Execution Agent (mode: {self.execution_mode})...")

        # 如果是实盘模式，初始化交易所连接
        if self.execution_mode == "live":
            await self._init_exchange()

        # 如果有消息总线，订阅频道
        if self.message_bus:
            await self.message_bus.subscribe(f"agent_{self.agent_id}", self._handle_message)

        self.logger.info(f"✅ Execution Agent initialized")

    async def _init_exchange(self) -> None:
        """初始化交易所连接"""
        exchange_name = self.get_config("exchange", "binance")

        if exchange_name == "binance":
            self.exchange = ccxt.binance({
                "apiKey": self.get_config("api_key"),
                "secret": self.get_config("secret"),
                "enableRateLimit": True,
            })

        self.logger.info(f"🔗 Connected to exchange: {exchange_name}")

    async def process_message(self, message: Message) -> Dict[str, Any]:
        """处理消息"""
        self.logger.info(f"📥 Processing message: {message.message_type.value}")

        try:
            if message.message_type == MessageType.EXECUTE_ORDER:
                return await self._execute_order(message.payload)

            elif message.message_type == MessageType.TASK_ASSIGN:
                return await self._handle_task(message.payload)

            elif message.message_type == MessageType.HEARTBEAT:
                return {"status": "alive", "message": "Execution agent is alive"}

            elif message.message_type == MessageType.EMERGENCY_HALT:
                return await self._handle_emergency_halt()

            else:
                self.logger.warning(f"⚠️ Unknown message type: {message.message_type.value}")
                return {"status": "error", "message": "Unknown message type"}

        except Exception as e:
            self.logger.error(f"❌ Error processing message: {e}")
            return {"status": "error", "error": str(e)}

    async def _execute_order(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """执行订单"""
        order_type = payload.get("order_type", "market")
        symbol = payload.get("symbol", "BTC/USDT")
        side = payload.get("side", "buy")
        amount = payload.get("amount", 0.001)
        price = payload.get("price", None)

        self.logger.info(f"⚡ Executing {order_type} {side} order: {symbol} @ {amount}")

        # 检查风险
        risk_check = await self._check_risk(payload)
        if not risk_check["approved"]:
            self.logger.warning(f"⚠️ Order rejected by risk check: {risk_check['reason']}")
            return {
                "status": "rejected",
                "reason": risk_check["reason"],
            }

        # 根据模式执行
        if self.execution_mode == "paper":
            result = await self._simulate_order(payload)
        else:
            result = await self._execute_live_order(payload)

        # 记录交易历史
        if result.get("status") == "filled":
            self.trade_history.append(result)

        return result

    async def _simulate_order(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """模拟订单（Paper Trading）"""
        order_id = f"ord_{int(time.time() * 1000)}"
        symbol = payload.get("symbol", "BTC/USDT")
        side = payload.get("side", "buy")
        amount = payload.get("amount", 0.001)
        price = payload.get("price", 50000.0) or 50000.0

        # 模拟成交价格（添加少量滑点）
        slippage = 0.0001 if side == "buy" else -0.0001
        filled_price = price * (1 + slippage)

        # 更新 Paper Trading 状态
        if side == "buy":
            cost = amount * filled_price
            if cost > self.paper_balance:
                return {
                    "status": "rejected",
                    "reason": "Insufficient balance",
                }
            self.paper_balance -= cost
            self.paper_position += amount
            if self.paper_position == amount:  # First entry
                self.paper_entry_price = filled_price
        else:  # sell
            if amount > self.paper_position:
                return {
                    "status": "rejected",
                    "reason": "Insufficient position",
                }
            self.paper_balance += amount * filled_price
            self.paper_position -= amount

        result = {
            "order_id": order_id,
            "symbol": symbol,
            "side": side,
            "order_type": payload.get("order_type", "market"),
            "amount": amount,
            "price": filled_price,
            "status": "filled",
            "filled_at": time.time(),
            "execution_mode": "paper",
        }

        self.logger.info(f"✅ Paper order executed: {order_id}")

        return result

    async def _execute_live_order(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """执行实盘订单"""
        if not self.exchange:
            return {
                "status": "error",
                "reason": "Exchange not initialized",
            }

        self.logger.warning("⚠️ Live trading mode - actual order will be executed!")

        try:
            order = await self.exchange.create_order(
                symbol=payload.get("symbol", "BTC/USDT"),
                type=payload.get("order_type", "market"),
                side=payload.get("side", "buy"),
                amount=payload.get("amount", 0.001),
                price=payload.get("price"),
            )

            return {
                "status": "filled",
                "order_id": order.get("id"),
                "symbol": order.get("symbol"),
                "side": order.get("side"),
                "amount": order.get("filled"),
                "price": order.get("average") or order.get("price"),
                "filled_at": time.time(),
                "execution_mode": "live",
            }

        except Exception as e:
            self.logger.error(f"❌ Live order failed: {e}")
            return {
                "status": "error",
                "reason": str(e),
            }

    async def _check_risk(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """检查风险"""
        amount = payload.get("amount", 0)
        symbol = payload.get("symbol", "BTC/USDT")
        side = payload.get("side", "buy")

        # 检查最大仓位
        max_position = self.get_config("max_position_size", 0.1)
        if amount > max_position:
            return {
                "approved": False,
                "reason": f"Position size {amount} exceeds limit {max_position}",
            }

        # Paper Trading 模式检查
        if self.execution_mode == "paper":
            if side == "buy":
                price = payload.get("price", 50000.0)
                cost = amount * price
                if cost > self.paper_balance:
                    return {
                        "approved": False,
                        "reason": f"Insufficient balance: {self.paper_balance:.2f} < {cost:.2f}",
                    }
            else:
                if amount > self.paper_position:
                    return {
                        "approved": False,
                        "reason": f"Insufficient position: {self.paper_position} < {amount}",
                    }

        return {"approved": True}

    async def _handle_task(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """处理任务"""
        task_type = payload.get("task_type")

        if task_type == "execute_order":
            return await self._execute_order(payload.get("payload", {}))

        else:
            return {
                "status": "error",
                "message": f"Unknown task type: {task_type}",
            }

    async def _handle_emergency_halt(self) -> Dict[str, Any]:
        """处理紧急停止"""
        self.logger.error("🚨 Emergency halt received!")

        # 取消所有未成交订单
        if self.exchange and self.execution_mode == "live":
            self.logger.warning("⚠️ Cancelling all open orders...")
            # TODO: 实现取消订单逻辑

        return {"status": "success", "message": "Emergency halt acknowledged"}

    async def _handle_message(self, message: Message) -> None:
        """处理接收到的消息"""
        result = await self.process_message(message)

        # 如果需要，发送 ACK
        if message.message_type == MessageType.TASK_ASSIGN:
            if self.message_bus:
                ack = create_ack(self.agent_id, message.sender_id, message, result)
                await self.message_bus.publish(f"agent_{message.sender_id}", ack)

    # 公共 API
    def get_paper_balance(self) -> float:
        """获取 Paper Trading 余额"""
        return self.paper_balance

    def get_paper_position(self) -> float:
        """获取 Paper Trading 仓位"""
        return self.paper_position

    def get_trade_history(self, limit: int = 100) -> List[Dict]:
        """获取交易历史"""
        return self.trade_history[-limit:]

    def get_open_orders(self) -> Dict[str, Dict]:
        """获取未成交订单"""
        return self.open_orders.copy()

    async def shutdown(self) -> None:
        """关闭执行 Agent"""
        self.logger.info("⏹️ Shutting down Execution Agent...")
        self.logger.info(f"📊 Total trades: {len(self.trade_history)}")
