"""
Redis Event Bridge - Adapter between Redis PubSub and EventEngine

This module provides bidirectional bridging between the existing Redis PubSub
architecture and the new EventEngine-based event system.

This allows incremental migration:
1. Existing services continue using Redis PubSub
2. New services can use EventEngine
3. The bridge transparently connects both systems

Channel Mapping:
    nexus:ingestion:market_data  <-> EVENT_TICK / EVENT_MARKET_DATA
    nexus:ingestion:orderbook    <-> EVENT_ORDERBOOK
    nexus:brain:signals          <-> EVENT_SIGNAL
    nexus:brain:config           <-> EVENT_CONFIG / EVENT_REGIME_CHANGE
    nexus:execution:reports      <-> EVENT_ORDER / EVENT_TRADE
"""

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import redis.asyncio as redis

from .event_engine import Event, EventEngine, EventType

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | REDIS_BRIDGE | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("RedisEventBridge")


# ============================================================================
# Channel to Event Type Mapping
# ============================================================================

REDIS_CHANNEL_TO_EVENT_TYPE: Dict[str, EventType] = {
    "nexus:ingestion:market_data": EventType.EVENT_MARKET_DATA,
    "nexus:ingestion:orderbook": EventType.EVENT_ORDERBOOK,
    "nexus:brain:signals": EventType.EVENT_SIGNAL,
    "nexus:brain:config": EventType.EVENT_CONFIG,
    "nexus:execution:reports": EventType.EVENT_ORDER,  # Will parse for order/trade
}

EVENT_TYPE_TO_REDIS_CHANNEL: Dict[EventType, str] = {
    EventType.EVENT_TICK: "nexus:ingestion:market_data",
    EventType.EVENT_MARKET_DATA: "nexus:ingestion:market_data",
    EventType.EVENT_ORDERBOOK: "nexus:ingestion:orderbook",
    EventType.EVENT_SIGNAL: "nexus:brain:signals",
    EventType.EVENT_CONFIG: "nexus:brain:config",
    EventType.EVENT_REGIME_CHANGE: "nexus:brain:config",
    EventType.EVENT_ORDER: "nexus:execution:reports",
    EventType.EVENT_TRADE: "nexus:execution:reports",
}


# ============================================================================
# Bridge Configuration
# ============================================================================

@dataclass
class BridgeConfig:
    """Configuration for the Redis Event Bridge."""
    redis_url: str
    enable_ingestion_to_engine: bool = True
    enable_engine_to_ingestion: bool = False  # EventEngine -> Redis (new services)
    enable_brain_to_engine: bool = True
    enable_engine_to_brain: bool = False
    enable_executor_to_engine: bool = True
    enable_engine_to_executor: bool = False
    heartbeat_interval: float = 30.0  # Seconds


# ============================================================================
# Redis Event Bridge
# ============================================================================

class RedisEventBridge:
    """
    Bidirectional bridge between Redis PubSub and EventEngine.

    This class subscribes to Redis channels and converts messages to EventEngine
    events, and optionally publishes EventEngine events back to Redis.

    Usage:
        engine = EventEngine()
        bridge = RedisEventBridge(redis_url="redis://localhost:6379/0")
        bridge.connect(engine)
        await bridge.start()
    """

    def __init__(
        self,
        redis_url: Optional[str] = None,
        config: Optional[BridgeConfig] = None,
    ):
        """
        Initialize the Redis Event Bridge.

        Args:
            redis_url: Redis connection URL (defaults to REDIS_URL env var)
            config: Bridge configuration
        """
        self.redis_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.config = config or BridgeConfig(redis_url=self.redis_url)

        # State
        self._running = False
        self._connected = False
        self._redis_client: Optional[redis.Redis] = None
        self._pubsub: Optional[redis.client.PubSub] = None

        # Event engine reference
        self._event_engine: Optional[EventEngine] = None

        # Statistics
        self._stats = {
            "redis_to_engine": 0,
            "engine_to_redis": 0,
            "errors": 0,
            "last_heartbeat": 0.0,
        }

        logger.info(f"RedisEventBridge initialized with URL: {self.redis_url}")

    async def connect(self, event_engine: EventEngine) -> None:
        """
        Connect to Redis and attach to EventEngine.

        Args:
            event_engine: The EventEngine instance to bridge
        """
        self._event_engine = event_engine

        # Connect to Redis
        if self.redis_url.startswith("mock://"):
            from unittest.mock import AsyncMock
            self._redis_client = AsyncMock()
            logger.warning("Using mock Redis client for testing")
        else:
            self._redis_client = redis.from_url(self.redis_url)
            try:
                await self._redis_client.ping()
                logger.info("✅ Connected to Redis")
            except Exception as e:
                logger.error(f"❌ Failed to connect to Redis: {e}")
                raise

        self._connected = True

    async def start(self) -> None:
        """Start the bridge's subscription loops."""
        if not self._connected:
            raise RuntimeError("Bridge not connected. Call connect() first.")

        if self._running:
            logger.warning("Bridge is already running")
            return

        self._running = True
        self._pubsub = self._redis_client.pubsub()

        # Start subscription loops
        tasks = []

        if self.config.enable_ingestion_to_engine:
            tasks.append(self._subscribe_ingestion_channels())

        if self.config.enable_brain_to_engine:
            tasks.append(self._subscribe_brain_channels())

        if self.config.enable_executor_to_engine:
            tasks.append(self._subscribe_executor_channels())

        # Heartbeat task
        tasks.append(self._heartbeat_loop())

        # Run all tasks
        if tasks:
            await asyncio.gather(*tasks)

        logger.info("🛑 RedisEventBridge stopped")

    async def stop(self) -> None:
        """Stop the bridge gracefully."""
        if not self._running:
            return

        self._running = False

        if self._pubsub:
            await self._pubsub.close()

        if self._redis_client:
            await self._redis_client.close()

        self._connected = False
        logger.info("RedisEventBridge stopped")

    # ========================================================================
    # Subscription Methods
    # ========================================================================

    async def _subscribe_ingestion_channels(self) -> None:
        """Subscribe to ingestion channels and forward to EventEngine."""
        channels = ["nexus:ingestion:market_data", "nexus:ingestion:orderbook"]

        for channel in channels:
            await self._pubsub.subscribe(channel)
            logger.debug(f"Subscribed to: {channel}")

        logger.info("📡 Ingestion channels subscription loop started")

        while self._running:
            try:
                message = await self._pubsub.get_message(timeout=1.0)
                if message and message["type"] == "message":
                    await self._process_redis_message(message)
            except Exception as e:
                self._stats["errors"] += 1
                logger.error(f"Error in ingestion subscription: {e}", exc_info=True)
                await asyncio.sleep(1.0)

    async def _subscribe_brain_channels(self) -> None:
        """Subscribe to brain channels and forward to EventEngine."""
        channels = ["nexus:brain:signals", "nexus:brain:config"]

        for channel in channels:
            await self._pubsub.subscribe(channel)
            logger.debug(f"Subscribed to: {channel}")

        logger.info("🧠 Brain channels subscription loop started")

        while self._running:
            try:
                message = await self._pubsub.get_message(timeout=1.0)
                if message and message["type"] == "message":
                    await self._process_redis_message(message)
            except Exception as e:
                self._stats["errors"] += 1
                logger.error(f"Error in brain subscription: {e}", exc_info=True)
                await asyncio.sleep(1.0)

    async def _subscribe_executor_channels(self) -> None:
        """Subscribe to executor channels and forward to EventEngine."""
        channels = ["nexus:execution:reports"]

        for channel in channels:
            await self._pubsub.subscribe(channel)
            logger.debug(f"Subscribed to: {channel}")

        logger.info("⚡ Executor channels subscription loop started")

        while self._running:
            try:
                message = await self._pubsub.get_message(timeout=1.0)
                if message and message["type"] == "message":
                    await self._process_redis_message(message)
            except Exception as e:
                self._stats["errors"] += 1
                logger.error(f"Error in executor subscription: {e}", exc_info=True)
                await asyncio.sleep(1.0)

    # ========================================================================
    # Message Processing
    # ========================================================================

    async def _process_redis_message(self, message: Any) -> None:
        """
        Process a Redis PubSub message and convert to EventEngine event.

        Args:
            message: Redis message object
        """
        if not self._event_engine:
            return

        try:
            channel = message["channel"].decode() if isinstance(message["channel"], bytes) else message["channel"]
            data = message["data"]

            # Parse JSON payload
            if isinstance(data, bytes):
                payload = json.loads(data.decode())
            else:
                payload = json.loads(data)

            # Map channel to event type
            event_type = REDIS_CHANNEL_TO_EVENT_TYPE.get(channel)

            if not event_type:
                logger.debug(f"No event type mapping for channel: {channel}")
                return

            # Special handling for execution reports (may contain order or trade)
            if channel == "nexus:execution:reports":
                event_type = self._infer_execution_event_type(payload)

            # Create and publish event
            event = Event(
                type=event_type,
                data=payload,
                source="redis_bridge"
            )

            await self._event_engine.put(event)
            self._stats["redis_to_engine"] += 1

            logger.debug(f"Redis -> EventEngine: {channel} -> {event_type}")

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Redis message JSON: {e}")
            self._stats["errors"] += 1
        except Exception as e:
            logger.error(f"Error processing Redis message: {e}", exc_info=True)
            self._stats["errors"] += 1

    def _infer_execution_event_type(self, payload: Dict[str, Any]) -> EventType:
        """
        Infer event type from execution report payload.

        Args:
            payload: Execution report payload

        Returns:
            Appropriate EventType
        """
        # Check for trade evidence
        if "filled_price" in payload or "avg_price" in payload:
            return EventType.EVENT_TRADE

        # Check for order evidence
        if "order_id" in payload or "client_order_id" in payload:
            return EventType.EVENT_ORDER

        # Default to order
        return EventType.EVENT_ORDER

    # ========================================================================
    # Publishing Methods (EventEngine -> Redis)
    # ========================================================================

    async def publish_to_redis(self, event: Event) -> bool:
        """
        Publish an EventEngine event to Redis (for new services).

        Args:
            event: The event to publish

        Returns:
            True if published successfully, False otherwise
        """
        if not self._connected or not self._redis_client:
            logger.warning("Bridge not connected, cannot publish to Redis")
            return False

        try:
            # Map event type to Redis channel
            channel = EVENT_TYPE_TO_REDIS_CHANNEL.get(event.type)

            if not channel:
                logger.debug(f"No Redis channel mapping for event type: {event.type}")
                return False

            # Serialize data
            payload = json.dumps(event.data) if event.data else "{}"

            # Publish
            await self._redis_client.publish(channel, payload)
            self._stats["engine_to_redis"] += 1

            logger.debug(f"EventEngine -> Redis: {event.type} -> {channel}")
            return True

        except Exception as e:
            logger.error(f"Error publishing to Redis: {e}", exc_info=True)
            self._stats["errors"] += 1
            return False

    # ========================================================================
    # Heartbeat
    # ========================================================================

    async def _heartbeat_loop(self) -> None:
        """Periodic heartbeat to monitor bridge health."""
        import time

        while self._running:
            try:
                await asyncio.sleep(self.config.heartbeat_interval)

                # Check Redis connection
                if self._redis_client:
                    await self._redis_client.ping()

                self._stats["last_heartbeat"] = time.time()

                logger.debug(
                    f"Bridge heartbeat | R->E: {self._stats['redis_to_engine']} "
                    f"E->R: {self._stats['engine_to_redis']} "
                    f"Errors: {self._stats['errors']}"
                )

            except Exception as e:
                logger.error(f"Heartbeat error: {e}", exc_info=True)

    # ========================================================================
    # Utility Methods
    # ========================================================================

    def get_stats(self) -> Dict[str, Any]:
        """Get bridge statistics."""
        return self._stats.copy()

    def is_connected(self) -> bool:
        """Check if bridge is connected."""
        return self._connected

    def is_running(self) -> bool:
        """Check if bridge is running."""
        return self._running


# ============================================================================
# Convenience Functions
# ============================================================================

async def create_redis_bridge(
    event_engine: EventEngine,
    redis_url: Optional[str] = None,
    config: Optional[BridgeConfig] = None,
) -> RedisEventBridge:
    """
    Factory function to create and start a Redis Event Bridge.

    Args:
        event_engine: The EventEngine instance to bridge
        redis_url: Optional Redis connection URL
        config: Optional bridge configuration

    Returns:
        Connected and running RedisEventBridge instance
    """
    bridge = RedisEventBridge(redis_url=redis_url, config=config)
    await bridge.connect(event_engine)
    return bridge


# ============================================================================
# Event Engine Integration
# ============================================================================

def integrate_with_event_engine(
    event_engine: EventEngine,
    bridge_config: Optional[BridgeConfig] = None,
) -> Callable[[], RedisEventBridge]:
    """
    Create a bridge starter function for integration with EventEngine.

    Usage:
        bridge_starter = integrate_with_event_engine(engine)
        bridge = await bridge_starter()
    """

    async def start_bridge() -> RedisEventBridge:
        bridge = RedisEventBridge(config=bridge_config)
        await bridge.connect(event_engine)
        asyncio.create_task(bridge.start())
        return bridge

    return start_bridge


if __name__ == "__main__":
    # Simple test of the Redis Event Bridge
    async def test_redis_bridge():
        from .event_engine import init_event_engine

        # Create event engine
        engine = init_event_engine(start=True)

        # Register event handler
        @engine.register(EventType.EVENT_SIGNAL)
        async def handle_signal(event: Event):
            print(f"📡 Signal received via EventEngine: {event.data}")

        @engine.register(EventType.EVENT_TICK)
        async def handle_tick(event: Event):
            print(f"📊 Tick received via EventEngine: {event.data}")

        # Create and start bridge
        bridge = await create_redis_bridge(engine)

        # Test publishing from EventEngine to Redis
        test_event = Event(
            type=EventType.EVENT_SIGNAL,
            data={"signal_score": 0.5, "action": "BUY"},
            source="test"
        )
        await bridge.publish_to_redis(test_event)

        # Keep running for a bit
        await asyncio.sleep(5)

        # Print stats
        print(f"\nBridge Stats: {bridge.get_stats()}")

        # Stop
        await bridge.stop()
        await engine.stop()

    asyncio.run(test_redis_bridge())
