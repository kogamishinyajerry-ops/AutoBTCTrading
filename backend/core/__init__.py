"""
Core modules for the AutoBTCTrading system.

This package contains the foundational components:
- event_engine: vnpy-style event-driven architecture
- gateway_base: Gateway abstraction for exchanges
- redis_event_bridge: Adapter between Redis PubSub and EventEngine
"""

from .event_engine import (
    Event,
    EventEngine,
    EventType,
    EventHandler,
    EventLogger,
    get_event_engine,
    init_event_engine,
    on_event,
)

from .gateway_base import (
    BaseGateway,
    GatewayStatus,
    OrderDirection,
    OrderType,
    OrderStatus,
    TickData,
    OrderBookData,
    OrderRequest,
    OrderData,
    TradeData,
    MockGateway,
    register_gateway,
    create_gateway,
)

from .redis_event_bridge import (
    RedisEventBridge,
    BridgeConfig,
    create_redis_bridge,
    integrate_with_event_engine,
    REDIS_CHANNEL_TO_EVENT_TYPE,
    EVENT_TYPE_TO_REDIS_CHANNEL,
)

__all__ = [
    # Event Engine
    "Event",
    "EventEngine",
    "EventType",
    "EventHandler",
    "EventLogger",
    "get_event_engine",
    "init_event_engine",
    "on_event",
    # Gateway Base
    "BaseGateway",
    "GatewayStatus",
    "OrderDirection",
    "OrderType",
    "OrderStatus",
    "TickData",
    "OrderBookData",
    "OrderRequest",
    "OrderData",
    "TradeData",
    "MockGateway",
    "register_gateway",
    "create_gateway",
    # Redis Bridge
    "RedisEventBridge",
    "BridgeConfig",
    "create_redis_bridge",
    "integrate_with_event_engine",
    "REDIS_CHANNEL_TO_EVENT_TYPE",
    "EVENT_TYPE_TO_REDIS_CHANNEL",
]
