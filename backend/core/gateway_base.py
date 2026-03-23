"""
Gateway Base - vnpy-style Gateway Abstract Layer

This module defines the abstract base class for all trading gateways.
Gateways handle both data ingestion (market data) and order execution.

Based on vnpy.gateway (simplified for our use case):
https://github.com/vnpy/vnpy/tree/master/vnpy/gateway
"""

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from .event_engine import Event, EventType, EventEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | GATEWAY | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("GatewayBase")


# ============================================================================
# Gateway Constants
# ============================================================================

class GatewayStatus(str, Enum):
    """Gateway status states"""
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    AUTHENTICATED = "AUTHENTICATED"
    ERROR = "ERROR"


class OrderDirection(str, Enum):
    """Order direction"""
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    """Order types"""
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP_LIMIT = "STOP_LIMIT"
    POST_ONLY = "POST_ONLY"


class OrderStatus(str, Enum):
    """Order status states"""
    DRAFT = "DRAFT"
    SUBMITTED = "SUBMITTED"
    PARTIAL_FILLED = "PARTIAL_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


# ============================================================================
# Gateway Data Classes
# ============================================================================

@dataclass
class TickData:
    """
    Tick data from market data stream.

    Attributes:
        symbol: Trading symbol (e.g., "BTC/USDT")
        exchange: Exchange name (e.g., "BINANCE")
        datetime: Tick timestamp
        last_price: Last traded price
        volume: Last traded volume
        bid_price_1: Best bid price
        bid_volume_1: Best bid volume
        ask_price_1: Best ask price
        ask_volume_1: Best ask volume
    """
    symbol: str
    exchange: str = "BINANCE"
    datetime: Optional[datetime] = None
    last_price: float = 0.0
    volume: float = 0.0
    bid_price_1: float = 0.0
    bid_volume_1: float = 0.0
    ask_price_1: float = 0.0
    ask_volume_1: float = 0.0

    def __post_init__(self):
        if self.datetime is None:
            self.datetime = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "symbol": self.symbol,
            "exchange": self.exchange,
            "datetime": self.datetime.isoformat() if self.datetime else None,
            "last_price": self.last_price,
            "volume": self.volume,
            "bid_price_1": self.bid_price_1,
            "bid_volume_1": self.bid_volume_1,
            "ask_price_1": self.ask_price_1,
            "ask_volume_1": self.ask_volume_1,
        }


@dataclass
class OrderBookData:
    """
    Order book snapshot.

    Attributes:
        symbol: Trading symbol
        exchange: Exchange name
        datetime: Order book timestamp
        bids: List of [price, volume] tuples for bids
        asks: List of [price, volume] tuples for asks
    """
    symbol: str
    exchange: str = "BINANCE"
    datetime: Optional[datetime] = None
    bids: List[List[float]] = None
    asks: List[List[float]] = None

    def __post_init__(self):
        if self.bids is None:
            self.bids = []
        if self.asks is None:
            self.asks = []
        if self.datetime is None:
            self.datetime = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "symbol": self.symbol,
            "exchange": self.exchange,
            "datetime": self.datetime.isoformat() if self.datetime else None,
            "bids": self.bids[:10],  # Top 10 levels
            "asks": self.asks[:10],
        }


@dataclass
class OrderRequest:
    """
    Order request for submission.

    Attributes:
        symbol: Trading symbol
        exchange: Exchange name
        direction: Order direction (BUY/SELL)
        order_type: Order type
        volume: Order volume
        price: Limit price (required for LIMIT orders)
        time_in_force: Time in force (GTC, IOC, FOK)
        client_order_id: Client-specified order ID
    """
    symbol: str
    exchange: str = "BINANCE"
    direction: OrderDirection = OrderDirection.BUY
    order_type: OrderType = OrderType.LIMIT
    volume: float = 0.0
    price: float = 0.0
    time_in_force: str = "GTC"
    client_order_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "symbol": self.symbol,
            "exchange": self.exchange,
            "direction": self.direction.value,
            "order_type": self.order_type.value,
            "volume": self.volume,
            "price": self.price,
            "time_in_force": self.time_in_force,
            "client_order_id": self.client_order_id,
        }


@dataclass
class OrderData:
    """
    Order data returned from exchange.

    Attributes:
        order_id: Exchange order ID
        symbol: Trading symbol
        exchange: Exchange name
        direction: Order direction
        order_type: Order type
        status: Order status
        volume: Original order volume
        traded: Traded volume
        price: Order price
        avg_price: Average filled price
        datetime: Order timestamp
        client_order_id: Client-specified order ID
    """
    order_id: str
    symbol: str
    exchange: str = "BINANCE"
    direction: OrderDirection = OrderDirection.BUY
    order_type: OrderType = OrderType.LIMIT
    status: OrderStatus = OrderStatus.DRAFT
    volume: float = 0.0
    traded: float = 0.0
    price: float = 0.0
    avg_price: float = 0.0
    datetime: Optional[datetime] = None
    client_order_id: Optional[str] = None

    def __post_init__(self):
        if self.datetime is None:
            self.datetime = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "exchange": self.exchange,
            "direction": self.direction.value,
            "order_type": self.order_type.value,
            "status": self.status.value,
            "volume": self.volume,
            "traded": self.traded,
            "price": self.price,
            "avg_price": self.avg_price,
            "datetime": self.datetime.isoformat() if self.datetime else None,
            "client_order_id": self.client_order_id,
        }


@dataclass
class TradeData:
    """
    Trade data from exchange.

    Attributes:
        trade_id: Exchange trade ID
        order_id: Associated order ID
        symbol: Trading symbol
        exchange: Exchange name
        direction: Trade direction
        order_type: Order type
        volume: Trade volume
        price: Trade price
        datetime: Trade timestamp
    """
    trade_id: str
    order_id: str
    symbol: str
    exchange: str = "BINANCE"
    direction: OrderDirection = OrderDirection.BUY
    order_type: OrderType = OrderType.LIMIT
    volume: float = 0.0
    price: float = 0.0
    datetime: Optional[datetime] = None

    def __post_init__(self):
        if self.datetime is None:
            self.datetime = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "trade_id": self.trade_id,
            "order_id": self.order_id,
            "symbol": self.symbol,
            "exchange": self.exchange,
            "direction": self.direction.value,
            "order_type": self.order_type.value,
            "volume": self.volume,
            "price": self.price,
            "datetime": self.datetime.isoformat() if self.datetime else None,
        }


# ============================================================================
# Base Gateway Class
# ============================================================================

class BaseGateway(ABC):
    """
    Abstract base class for all trading gateways.

    Gateways provide a unified interface for:
    1. Market data ingestion (subscribe to tick/orderbook)
    2. Order execution (send order, cancel order, query order)
    3. Position/account queries

    Implementations:
    - BinanceGateway: Connects to Binance API
    - MockGateway: For testing without real exchange
    - PaperGateway: Simulated trading environment
    """

    def __init__(self, gateway_name: str, event_engine: Optional[EventEngine] = None):
        """
        Initialize the gateway.

        Args:
            gateway_name: Human-readable name for the gateway
            event_engine: Optional event engine (defaults to global)
        """
        self.gateway_name = gateway_name
        self.event_engine = event_engine

        # Gateway state
        self._status = GatewayStatus.DISCONNECTED
        self._connected = False
        self._authenticated = False

        # Callbacks
        self._on_tick_callbacks: List[Callable] = []
        self._on_orderbook_callbacks: List[Callable] = []
        self._on_order_callbacks: List[Callable] = []
        self._on_trade_callbacks: List[Callable] = []

        logger.info(f"Gateway '{gateway_name}' initialized")

    # ========================================================================
    # Abstract Methods (must be implemented by subclasses)
    # ========================================================================

    @abstractmethod
    async def connect(self) -> bool:
        """
        Connect to the exchange gateway.

        Returns:
            True if connected successfully, False otherwise
        """
        pass

    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from the exchange gateway."""
        pass

    @abstractmethod
    async def send_order(self, req: OrderRequest) -> Optional[str]:
        """
        Send an order to the exchange.

        Args:
            req: Order request

        Returns:
            Order ID if successful, None otherwise
        """
        pass

    @abstractmethod
    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """
        Cancel an order.

        Args:
            order_id: Order ID to cancel
            symbol: Trading symbol

        Returns:
            True if cancelled successfully, False otherwise
        """
        pass

    @abstractmethod
    async def query_order(self, order_id: str, symbol: str) -> Optional[OrderData]:
        """
        Query order status.

        Args:
            order_id: Order ID to query
            symbol: Trading symbol

        Returns:
            Order data if found, None otherwise
        """
        pass

    # ========================================================================
    # Optional Abstract Methods (default implementations provided)
    # ========================================================================

    async def subscribe_tick_data(self, symbol: str) -> None:
        """
        Subscribe to tick data for a symbol.

        Args:
            symbol: Trading symbol
        """
        logger.warning(f"subscribe_tick_data not implemented for {self.gateway_name}")

    async def subscribe_orderbook(self, symbol: str) -> None:
        """
        Subscribe to orderbook data for a symbol.

        Args:
            symbol: Trading symbol
        """
        logger.warning(f"subscribe_orderbook not implemented for {self.gateway_name}")

    async def query_position(self, symbol: str) -> Dict[str, Any]:
        """
        Query current position for a symbol.

        Args:
            symbol: Trading symbol

        Returns:
            Position data dictionary
        """
        logger.warning(f"query_position not implemented for {self.gateway_name}")
        return {}

    async def query_account(self) -> Dict[str, Any]:
        """
        Query account information.

        Returns:
            Account data dictionary
        """
        logger.warning(f"query_account not implemented for {self.gateway_name}")
        return {}

    # ========================================================================
    # Event Publishing
    # ========================================================================

    def on_tick(self, callback: Callable) -> None:
        """Register callback for tick events."""
        self._on_tick_callbacks.append(callback)

    def on_orderbook(self, callback: Callable) -> None:
        """Register callback for orderbook events."""
        self._on_orderbook_callbacks.append(callback)

    def on_order(self, callback: Callable) -> None:
        """Register callback for order events."""
        self._on_order_callbacks.append(callback)

    def on_trade(self, callback: Callable) -> None:
        """Register callback for trade events."""
        self._on_trade_callbacks.append(callback)

    async def _emit_tick(self, tick: TickData) -> None:
        """Emit tick event to callbacks and event engine."""
        for callback in self._on_tick_callbacks:
            callback(tick)

        if self.event_engine:
            event = Event(
                type=EventType.EVENT_TICK,
                data=tick.to_dict(),
                source=self.gateway_name
            )
            await self.event_engine.put(event)

    async def _emit_orderbook(self, orderbook: OrderBookData) -> None:
        """Emit orderbook event to callbacks and event engine."""
        for callback in self._on_orderbook_callbacks:
            callback(orderbook)

        if self.event_engine:
            event = Event(
                type=EventType.EVENT_ORDERBOOK,
                data=orderbook.to_dict(),
                source=self.gateway_name
            )
            await self.event_engine.put(event)

    async def _emit_order(self, order: OrderData) -> None:
        """Emit order event to callbacks and event engine."""
        for callback in self._on_order_callbacks:
            callback(order)

        if self.event_engine:
            event = Event(
                type=EventType.EVENT_ORDER,
                data=order.to_dict(),
                source=self.gateway_name
            )
            await self.event_engine.put(event)

    async def _emit_trade(self, trade: TradeData) -> None:
        """Emit trade event to callbacks and event engine."""
        for callback in self._on_trade_callbacks:
            callback(trade)

        if self.event_engine:
            event = Event(
                type=EventType.EVENT_TRADE,
                data=trade.to_dict(),
                source=self.gateway_name
            )
            await self.event_engine.put(event)

    # ========================================================================
    # Utility Methods
    # ========================================================================

    @property
    def status(self) -> GatewayStatus:
        """Get gateway status."""
        return self._status

    @property
    def is_connected(self) -> bool:
        """Check if gateway is connected."""
        return self._connected

    @property
    def is_authenticated(self) -> bool:
        """Check if gateway is authenticated."""
        return self._authenticated

    def _set_status(self, status: GatewayStatus) -> None:
        """Set gateway status."""
        old_status = self._status
        self._status = status

        if old_status != status:
            logger.info(f"Gateway '{self.gateway_name}' status: {old_status} -> {status}")

            if status == GatewayStatus.CONNECTED:
                self._connected = True
            elif status == GatewayStatus.AUTHENTICATED:
                self._connected = True
                self._authenticated = True
            elif status == GatewayStatus.DISCONNECTED:
                self._connected = False
                self._authenticated = False


# ============================================================================
# Mock Gateway for Testing
# ============================================================================

class MockGateway(BaseGateway):
    """
    Mock gateway for testing without real exchange connection.

    This gateway simulates market data and order execution for testing purposes.
    """

    def __init__(self, event_engine: Optional[EventEngine] = None):
        super().__init__("MockGateway", event_engine)
        self._orders: Dict[str, OrderData] = {}
        self._current_price = 50000.0
        self._running = False

    async def connect(self) -> bool:
        """Mock connection."""
        self._set_status(GatewayStatus.CONNECTING)
        await asyncio.sleep(0.1)  # Simulate connection delay
        self._set_status(GatewayStatus.CONNECTED)
        self._running = True

        # Start mock data stream
        asyncio.create_task(self._mock_data_stream())
        logger.info("MockGateway connected")
        return True

    async def disconnect(self) -> None:
        """Mock disconnect."""
        self._running = False
        self._set_status(GatewayStatus.DISCONNECTED)
        logger.info("MockGateway disconnected")

    async def send_order(self, req: OrderRequest) -> Optional[str]:
        """Mock order submission."""
        order_id = f"mock_{req.symbol}_{id(req)}"

        order = OrderData(
            order_id=order_id,
            symbol=req.symbol,
            exchange=req.exchange,
            direction=req.direction,
            order_type=req.order_type,
            status=OrderStatus.SUBMITTED,
            volume=req.volume,
            price=req.price,
            client_order_id=req.client_order_id,
        )

        self._orders[order_id] = order
        await self._emit_order(order)

        # Simulate immediate fill for market orders
        if req.order_type == OrderType.MARKET:
            order.status = OrderStatus.FILLED
            order.traded = order.volume
            order.avg_price = self._current_price
            await self._emit_order(order)

            trade = TradeData(
                trade_id=f"trade_{order_id}",
                order_id=order_id,
                symbol=req.symbol,
                direction=req.direction,
                order_type=req.order_type,
                volume=order.volume,
                price=order.avg_price,
            )
            await self._emit_trade(trade)

        logger.info(f"MockGateway: Order submitted: {order_id}")
        return order_id

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Mock order cancellation."""
        if order_id in self._orders:
            self._orders[order_id].status = OrderStatus.CANCELLED
            await self._emit_order(self._orders[order_id])
            logger.info(f"MockGateway: Order cancelled: {order_id}")
            return True
        return False

    async def query_order(self, order_id: str, symbol: str) -> Optional[OrderData]:
        """Mock order query."""
        return self._orders.get(order_id)

    async def _mock_data_stream(self):
        """Generate mock tick data."""
        import random

        while self._running:
            # Simulate price movement
            price_change = random.uniform(-10, 10)
            self._current_price += price_change

            tick = TickData(
                symbol="BTC/USDT",
                exchange="BINANCE",
                last_price=self._current_price,
                volume=random.uniform(0.1, 1.0),
                bid_price_1=self._current_price - 5,
                bid_volume_1=random.uniform(0.5, 2.0),
                ask_price_1=self._current_price + 5,
                ask_volume_1=random.uniform(0.5, 2.0),
            )
            await self._emit_tick(tick)

            await asyncio.sleep(1.0)  # 1 tick per second


# ============================================================================
# Gateway Registry
# ============================================================================

_gateway_registry: Dict[str, type] = {}


def register_gateway(gateway_class: type) -> None:
    """Register a gateway class for factory access."""
    _gateway_registry[gateway_class.__name__] = gateway_class


def create_gateway(gateway_type: str, **kwargs) -> BaseGateway:
    """
    Factory function to create gateway instances.

    Args:
        gateway_type: Gateway class name
        **kwargs: Additional arguments for gateway constructor

    Returns:
        Gateway instance

    Raises:
        ValueError: If gateway type not found
    """
    if gateway_type not in _gateway_registry:
        raise ValueError(f"Unknown gateway type: {gateway_type}")

    return _gateway_registry[gateway_type](**kwargs)


# Register built-in gateways
register_gateway(MockGateway)


if __name__ == "__main__":
    # Simple test of the Gateway system
    async def test_gateway():
        from .event_engine import init_event_engine

        engine = init_event_engine(start=True)

        # Create mock gateway
        gateway = MockGateway(event_engine=engine)

        # Register tick handler
        @engine.register(EventType.EVENT_TICK)
        async def handle_tick(event: Event):
            print(f"Tick: {event.data}")

        # Connect gateway
        await gateway.connect()

        # Wait for some ticks
        await asyncio.sleep(3)

        # Send a test order
        req = OrderRequest(
            symbol="BTC/USDT",
            direction=OrderDirection.BUY,
            order_type=OrderType.MARKET,
            volume=0.001
        )
        order_id = await gateway.send_order(req)
        print(f"Order sent: {order_id}")

        await asyncio.sleep(1)

        # Disconnect
        await gateway.disconnect()
        await engine.stop()

    asyncio.run(test_gateway())
