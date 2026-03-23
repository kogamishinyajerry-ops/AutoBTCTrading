"""
Agent 间通信消息协议
"""
from enum import Enum
from typing import Any, Dict, Optional
from dataclasses import dataclass, asdict
import json
import time


class MessageType(Enum):
    """消息类型枚举"""

    # Coordinator → Agents
    TASK_ASSIGN = "task_assign"
    AGENT_START = "agent_start"
    AGENT_STOP = "agent_stop"
    EMERGENCY_HALT = "emergency_halt"
    SYSTEM_CHECK = "system_check"

    # Strategy Agent
    STRATEGY_CREATE = "strategy_create"
    STRATEGY_OPTIMIZE = "strategy_optimize"
    STRATEGY_BACKTEST = "strategy_backtest"
    STRATEGY_READY = "strategy_ready"
    STRATEGY_UPDATED = "strategy_updated"

    # Backtest Agent
    BACKTEST_REQUEST = "backtest_request"
    BACKTEST_RESULT = "backtest_result"
    BACKTEST_ERROR = "backtest_error"
    BACKTEST_PROGRESS = "backtest_progress"

    # Execution Agent
    EXECUTE_ORDER = "execute_order"
    ORDER_FILLED = "order_filled"
    ORDER_REJECTED = "order_rejected"
    ORDER_PARTIAL_FILL = "order_partial_fill"
    EXECUTION_REPORT = "execution_report"

    # Risk Agent
    RISK_CHECK = "risk_check"
    RISK_ALERT = "risk_alert"
    RISK_APPROVED = "risk_approved"
    RISK_REJECTED = "risk_rejected"
    RISK_REPORT = "risk_report"

    # Research Agent
    MARKET_ANALYSIS = "market_analysis"
    FACTOR_DISCOVERED = "factor_discovered"
    REGIME_DETECTED = "regime_detected"
    DATA_UPDATED = "data_updated"

    # Monitoring Agent
    HEALTH_CHECK = "health_check"
    ALERT = "alert"
    METRICS_REPORT = "metrics_report"
    ANOMALY_DETECTED = "anomaly_detected"

    # Generic
    ACK = "ack"
    ERROR = "error"
    HEARTBEAT = "heartbeat"


@dataclass
class Message:
    """标准消息格式"""

    message_type: MessageType
    sender_id: str
    recipient_id: Optional[str]  # None = broadcast
    payload: Dict[str, Any]
    timestamp: float  # Unix timestamp
    correlation_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "message_type": self.message_type.value,
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "correlation_id": self.correlation_id,
        }

    def to_json(self) -> str:
        """转换为 JSON"""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """从字典创建"""
        return cls(
            message_type=MessageType(data["message_type"]),
            sender_id=data["sender_id"],
            recipient_id=data.get("recipient_id"),
            payload=data.get("payload", {}),
            timestamp=data.get("timestamp", time.time()),
            correlation_id=data.get("correlation_id"),
        )

    @classmethod
    def from_json(cls, json_str: str) -> "Message":
        """从 JSON 创建"""
        data = json.loads(json_str)
        return cls.from_dict(data)


def create_message(
    message_type: MessageType,
    sender_id: str,
    recipient_id: Optional[str],
    payload: Dict[str, Any],
    correlation_id: Optional[str] = None,
) -> Message:
    """便捷创建消息"""
    return Message(
        message_type=message_type,
        sender_id=sender_id,
        recipient_id=recipient_id,
        payload=payload,
        timestamp=time.time(),
        correlation_id=correlation_id,
    )


def create_ack(
    sender_id: str,
    recipient_id: str,
    original_message: Message,
    payload: Optional[Dict[str, Any]] = None,
) -> Message:
    """创建 ACK 消息"""
    return Message(
        message_type=MessageType.ACK,
        sender_id=sender_id,
        recipient_id=recipient_id,
        payload=payload or {},
        timestamp=time.time(),
        correlation_id=original_message.correlation_id,
    )


def create_error(
    sender_id: str,
    recipient_id: str,
    error_message: str,
    correlation_id: Optional[str] = None,
) -> Message:
    """创建错误消息"""
    return Message(
        message_type=MessageType.ERROR,
        sender_id=sender_id,
        recipient_id=recipient_id,
        payload={"error": error_message},
        timestamp=time.time(),
        correlation_id=correlation_id,
    )
