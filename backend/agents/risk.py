"""
Risk Agent - 风险控制专家
实时风险监控与告警
"""
import asyncio
import logging
from typing import Dict, Any
from datetime import datetime, timedelta

from .base import Agent
from ..protocol.messages import MessageType, Message, create_ack


class RiskAgent(Agent):
    """风险控制 Agent - 负责实时风险监控与风险控制"""

    def __init__(self, agent_id: str = "risk_agent", config: Dict[str, Any] = None):
        super().__init__(agent_id, config or {})
        self.message_bus = config.get("message_bus")
        self.risk_limits = config.get("risk_limits", {})
        self.risk_alerts: list = []
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.risk_checks_today = 0

    async def initialize(self) -> None:
        """初始化风险 Agent"""
        self.logger.info("🛡️ Initializing Risk Agent...")

        # 设置默认风险限制
        self._set_default_risk_limits()

        # 如果有消息总线，订阅频道
        if self.message_bus:
            await self.message_bus.subscribe(f"agent_{self.agent_id}", self._handle_message)

        # 启动每日重置任务
        await self.create_background_task(self._daily_reset_loop())

        self.logger.info(f"✅ Risk Agent initialized")

    def _set_default_risk_limits(self) -> None:
        """设置默认风险限制"""
        default_limits = {
            "max_position_size": 0.01,  # 10% of capital
            "max_leverage": 5,
            "max_daily_loss": 0.03,  # 3% daily loss
            "max_daily_trades": 100,
            "max_open_orders": 10,
            "stop_loss_pct": 0.05,  # 5% stop loss
            "take_profit_pct": 0.10,  # 10% take profit
        }

        # 合并用户配置
        self.risk_limits = {**default_limits, **self.risk_limits}

        self.logger.info(f"📊 Risk limits: {self.risk_limits}")

    async def process_message(self, message: Message) -> Dict[str, Any]:
        """处理消息"""
        self.logger.info(f"📥 Processing message: {message.message_type.value}")

        try:
            if message.message_type == MessageType.RISK_CHECK:
                return await self._check_risk(message.payload)

            elif message.message_type == MessageType.EXECUTE_ORDER:
                # 检查订单风险
                return await self._check_order_risk(message.payload)

            elif message.message_type == MessageType.TASK_ASSIGN:
                return await self._handle_task(message.payload)

            elif message.message_type == MessageType.HEARTBEAT:
                return {"status": "alive", "message": "Risk agent is alive"}

            elif message.message_type == MessageType.EMERGENCY_HALT:
                return await self._handle_emergency_halt()

            else:
                self.logger.warning(f"⚠️ Unknown message type: {message.message_type.value}")
                return {"status": "error", "message": "Unknown message type"}

        except Exception as e:
            self.logger.error(f"❌ Error processing message: {e}")
            return {"status": "error", "error": str(e)}

    async def _check_risk(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """检查风险"""
        check_type = payload.get("check_type", "position")

        if check_type == "position":
            return await self._check_position_risk(payload)
        elif check_type == "order":
            return await self._check_order_risk(payload)
        elif check_type == "portfolio":
            return await self._check_portfolio_risk(payload)
        else:
            return {
                "approved": True,
                "reason": "Unknown check type, approved by default",
            }

    async def _check_position_risk(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """检查仓位风险"""
        symbol = payload.get("symbol", "BTC/USDT")
        size = payload.get("size", 0)
        leverage = payload.get("leverage", 1)

        self.logger.info(f"🔍 Checking position risk: {symbol} size={size} leverage={leverage}")

        approved = True
        reasons = []

        # 检查单笔交易仓位限制
        max_position = self.risk_limits.get("max_position_size", 0.01)
        if size > max_position:
            approved = False
            reasons.append(f"Position size {size} exceeds limit {max_position}")

        # 检查杠杆限制
        max_leverage = self.risk_limits.get("max_leverage", 5)
        if leverage > max_leverage:
            approved = False
            reasons.append(f"Leverage {leverage} exceeds limit {max_leverage}")

        # 检查日亏损限制
        if self.daily_pnl < -self.risk_limits.get("max_daily_loss", 0.03):
            approved = False
            reasons.append(f"Daily loss {self.daily_pnl:.2%} exceeds limit")

        # 检查日交易次数
        if self.daily_trades >= self.risk_limits.get("max_daily_trades", 100):
            approved = False
            reasons.append(f"Daily trades {self.daily_trades} exceeds limit")

        self.logger.info(f"🔍 Risk check result: {'✅ APPROVED' if approved else '❌ REJECTED'}")

        if reasons:
            self.logger.warning(f"⚠️ Risk check reasons: {'; '.join(reasons)}")

        return {
            "approved": approved,
            "reasons": reasons,
            "risk_score": self._calculate_risk_score(payload),
        }

    async def _check_order_risk(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """检查订单风险"""
        side = payload.get("side", "buy")
        amount = payload.get("amount", 0)
        price = payload.get("price", 0)

        # 转换为仓位风险检查
        position_payload = {
            "symbol": payload.get("symbol", "BTC/USDT"),
            "size": amount,
            "leverage": payload.get("leverage", 1),
        }

        return await self._check_position_risk(position_payload)

    async def _check_portfolio_risk(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """检查组合风险"""
        self.logger.info("🔍 Checking portfolio risk...")

        # 计算组合 VaR（简化版）
        # TODO: 实现更复杂的 VaR 计算
        var_95 = 0.02  # 假设 95% VaR 为 2%
        max_var_limit = 0.05  # 最大 VaR 限制 5%

        approved = var_95 < max_var_limit

        return {
            "approved": approved,
            "var_95": var_95,
            "max_var_limit": max_var_limit,
            "risk_level": "low" if approved else "high",
        }

    def _calculate_risk_score(self, payload: Dict[str, Any]) -> float:
        """计算风险评分（0-1，越高越危险）"""
        score = 0.0

        # 仓位评分
        size = payload.get("size", 0)
        max_position = self.risk_limits.get("max_position_size", 0.01)
        score += min(size / max_position, 1.0) * 0.4

        # 杠杆评分
        leverage = payload.get("leverage", 1)
        max_leverage = self.risk_limits.get("max_leverage", 5)
        score += min(leverage / max_leverage, 1.0) * 0.3

        # 日亏损评分
        if self.daily_pnl < 0:
            max_daily_loss = self.risk_limits.get("max_daily_loss", 0.03)
            score += min(abs(self.daily_pnl) / max_daily_loss, 1.0) * 0.3

        return min(score, 1.0)

    async def _handle_task(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """处理任务"""
        task_type = payload.get("task_type")

        if task_type == "risk_check":
            return await self._check_risk(payload.get("payload", {}))

        else:
            return {
                "status": "error",
                "message": f"Unknown task type: {task_type}",
            }

    async def _handle_emergency_halt(self) -> Dict[str, Any]:
        """处理紧急停止"""
        self.logger.error("🚨 Emergency halt received!")
        return {"status": "success", "message": "Emergency halt acknowledged"}

    async def _handle_message(self, message: Message) -> None:
        """处理接收到的消息"""
        result = await self.process_message(message)

        # 如果需要，发送 ACK
        if message.message_type == MessageType.TASK_ASSIGN:
            if self.message_bus:
                ack = create_ack(self.agent_id, message.sender_id, message, result)
                await self.message_bus.publish(f"agent_{message.sender_id}", ack)

    async def _daily_reset_loop(self) -> None:
        """每日重置循环"""
        self.logger.info("🔄 Starting daily reset loop")

        while self._running:
            try:
                # 检查是否需要重置（每天 00:00 UTC）
                now = datetime.utcnow()
                if now.hour == 0 and now.minute == 0 and now.second == 0:
                    await self._daily_reset()
                    await asyncio.sleep(1)  # 避免多次重置

                await asyncio.sleep(60)  # 每分钟检查一次

            except asyncio.CancelledError:
                self.logger.info("⏹️ Daily reset loop stopped")
                break
            except Exception as e:
                self.logger.error(f"❌ Error in daily reset loop: {e}")

    async def _daily_reset(self) -> None:
        """每日重置"""
        self.logger.info("🔄 Daily reset...")

        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.risk_checks_today = 0

        self.logger.info("✅ Daily reset completed")

    async def record_trade(self, trade: Dict[str, Any]) -> None:
        """记录交易"""
        self.daily_trades += 1
        # TODO: 计算 PnL

    async def update_daily_pnl(self, pnl: float) -> None:
        """更新每日盈亏"""
        self.daily_pnl = pnl

        # 检查是否达到止损
        if abs(self.daily_pnl) > self.risk_limits.get("max_daily_loss", 0.03):
            self.logger.error(f"🚨 Daily loss limit reached: {self.daily_pnl:.2%}")
            # 触发紧急停止
            # TODO: 通知 Coordinator

    # 公共 API
    def get_risk_limits(self) -> Dict[str, Any]:
        """获取风险限制"""
        return self.risk_limits.copy()

    def set_risk_limit(self, key: str, value: Any) -> None:
        """设置风险限制"""
        self.risk_limits[key] = value
        self.logger.info(f"📊 Risk limit updated: {key} = {value}")

    def get_daily_pnl(self) -> float:
        """获取每日盈亏"""
        return self.daily_pnl

    def get_daily_trades(self) -> int:
        """获取每日交易次数"""
        return self.daily_trades

    def get_risk_alerts(self) -> list:
        """获取风险告警"""
        return self.risk_alerts.copy()

    async def shutdown(self) -> None:
        """关闭风险 Agent"""
        self.logger.info("⏹️ Shutting down Risk Agent...")
        self.logger.info(f"📊 Final daily PnL: {self.daily_pnl:.2%}")
        self.logger.info(f"📊 Total trades today: {self.daily_trades}")
