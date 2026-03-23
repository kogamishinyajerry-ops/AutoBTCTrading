"""
EventEngine - vnpy-style Event Driven Architecture

This module provides a lightweight event engine for handling asynchronous event
distribution within the trading system. It replaces implicit Redis coupling with
an explicit, testable event-driven architecture.

Based on vnpy.event (simplified for our use case):
https://github.com/vnpy/vnpy/tree/master/vnpy/event
"""

import asyncio
import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | EVENT_ENGINE | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("EventEngine")


# ============================================================================
# Event Type Definitions
# ============================================================================

class EventType(str, Enum):
    """Standard event types for the trading system"""
    # Market Data Events
    EVENT_TICK = "eTick"
    EVENT_MARKET_DATA = "eMarketData"
    EVENT_ORDERBOOK = "eOrderbook"

    # Signal Events
    EVENT_SIGNAL = "eSignal"
    EVENT_STRATEGY_SIGNAL = "eStrategySignal"

    # Order Events
    EVENT_ORDER = "eOrder"
    EVENT_ORDER_SUBMIT = "eOrderSubmit"
    EVENT_ORDER_REJECTED = "eOrderRejected"
    EVENT_ORDER_CANCELLED = "eOrderCancelled"

    # Trade Events
    EVENT_TRADE = "eTrade"
    EVENT_TRADE_FILLED = "eTradeFilled"
    EVENT_TRADE_PARTIAL = "eTradePartial"

    # Risk Events
    EVENT_RISK = "eRisk"
    EVENT_RISK_ALERT = "eRiskAlert"
    EVENT_KILL_SWITCH = "eKillSwitch"

    # Configuration Events
    EVENT_CONFIG = "eConfig"
    EVENT_REGIME_CHANGE = "eRegimeChange"

    # System Events
    EVENT_LOG = "eLog"
    EVENT_TIMER = "eTimer"
    EVENT_STOP = "eStop"


# ============================================================================
# Event Data Classes
# ============================================================================

@dataclass
class Event:
    """
    Base event class carrying event type and data.

    Attributes:
        type: The event type from EventType enum
        data: Optional event payload (dict, object, etc.)
        timestamp: Unix timestamp of event creation
        source: Optional source identifier (e.g., "binance", "brain", "executor")
    """
    type: EventType
    data: Optional[Any] = None
    timestamp: float = field(default_factory=time.time)
    source: Optional[str] = None

    def __str__(self) -> str:
        data_preview = str(self.data)[:50] if self.data else "None"
        return f"Event({self.type}, source={self.source}, data={data_preview}...)"


# ============================================================================
# Event Handler Type
# ============================================================================

EventHandler = Callable[[Event], None]


# ============================================================================
# Event Engine
# ============================================================================

class EventEngine:
    """
    vnpy-style Event Engine for asynchronous event distribution.

    Features:
    - Thread-safe event queue
    - Event type registration and filtering
    - Asynchronous event processing loop
    - Graceful shutdown support

    Usage:
        engine = EventEngine()
        engine.register(EVENT_SIGNAL, my_handler)
        engine.start()
        engine.put(Event(type=EVENT_SIGNAL, data={"price": 50000}))
    """

    def __init__(self, interval: float = 0.01):
        """
        Initialize the EventEngine.

        Args:
            interval: Event processing interval in seconds (default: 0.01s)
        """
        self._interval = interval
        self._queue: asyncio.Queue = asyncio.Queue()
        self._handlers: defaultdict[EventType, list[EventHandler]] = defaultdict(list)
        self._active = False
        self._event_loop: Optional[asyncio.AbstractEventLoop] = None
        self._process_task: Optional[asyncio.Task] = None

    def start(self) -> None:
        """Start the event engine's processing loop."""
        if self._active:
            logger.warning("EventEngine is already running")
            return

        self._active = True
        self._event_loop = asyncio.get_event_loop()
        self._process_task = self._event_loop.create_task(self._run_loop())
        logger.info("✅ EventEngine started")

    async def stop(self) -> None:
        """Stop the event engine gracefully."""
        if not self._active:
            return

        self._active = False

        # Send stop event to exit the loop
        await self.put(Event(type=EventType.EVENT_STOP))

        if self._process_task:
            await asyncio.wait_for(self._process_task, timeout=5.0)

        logger.info("🛑 EventEngine stopped")

    def register(self, event_type: EventType, handler: EventHandler) -> None:
        """
        Register a handler for a specific event type.

        Args:
            event_type: The event type to listen for
            handler: Callable that accepts an Event object
        """
        if not callable(handler):
            raise TypeError(f"Handler must be callable, got {type(handler)}")

        self._handlers[event_type].append(handler)
        logger.debug(f"Registered handler for {event_type}: {handler.__name__}")

    def unregister(self, event_type: EventType, handler: EventHandler) -> None:
        """
        Unregister a handler for a specific event type.

        Args:
            event_type: The event type to stop listening for
            handler: The handler to remove
        """
        if handler in self._handlers[event_type]:
            self._handlers[event_type].remove(handler)
            logger.debug(f"Unregistered handler for {event_type}: {handler.__name__}")

    async def put(self, event: Event) -> None:
        """
        Put an event into the processing queue.

        Args:
            event: The event to process
        """
        await self._queue.put(event)

    def put_sync(self, event: Event) -> None:
        """
        Synchronously put an event into the queue (thread-safe).

        Args:
            event: The event to process
        """
        if self._event_loop and not self._event_loop.is_closed():
            asyncio.run_coroutine_threadsafe(self.put(event), self._event_loop)

    async def _run_loop(self) -> None:
        """Main event processing loop."""
        logger.info("EventEngine processing loop started")

        while self._active:
            try:
                event = await asyncio.wait_for(self._queue.get(), timeout=0.1)
                await self._process(event)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Error in event loop: {e}", exc_info=True)

        logger.info("EventEngine processing loop stopped")

    async def _process(self, event: Event) -> None:
        """
        Process a single event by calling all registered handlers.

        Args:
            event: The event to process
        """
        # Handle stop event
        if event.type == EventType.EVENT_STOP:
            return

        handlers = self._handlers.get(event.type, [])

        if not handlers:
            logger.debug(f"No handlers registered for {event.type}")
            return

        # Call all handlers for this event type
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(event)
                else:
                    handler(event)
            except Exception as e:
                logger.error(
                    f"Error in handler {handler.__name__} for event {event.type}: {e}",
                    exc_info=True
                )

    def get_handler_count(self, event_type: EventType) -> int:
        """Get the number of registered handlers for an event type."""
        return len(self._handlers.get(event_type, []))

    def is_running(self) -> bool:
        """Check if the event engine is running."""
        return self._active


# ============================================================================
# Global Event Engine Instance
# ============================================================================

_global_event_engine: Optional[EventEngine] = None
_lock = threading.Lock()


def get_event_engine() -> EventEngine:
    """
    Get or create the global EventEngine instance (singleton pattern).

    Returns:
        The global EventEngine instance
    """
    global _global_event_engine

    with _lock:
        if _global_event_engine is None:
            _global_event_engine = EventEngine()
            logger.info("Global EventEngine instance created")

        return _global_event_engine


# ============================================================================
# Convenience Decorators
# ============================================================================

def on_event(event_type: EventType, engine: Optional[EventEngine] = None) -> Callable:
    """
    Decorator to register a function as an event handler.

    Usage:
        @on_event(EVENT_SIGNAL)
        def handle_signal(event: Event):
            print(f"Received signal: {event.data}")

    Args:
        event_type: The event type to handle
        engine: Optional event engine (defaults to global instance)

    Returns:
        Decorator function
    """
    def decorator(func: EventHandler) -> EventHandler:
        target_engine = engine or get_event_engine()
        target_engine.register(event_type, func)
        return func

    return decorator


# ============================================================================
# Event Logger Handler
# ============================================================================

class EventLogger:
    """Default event logger that logs all events to the logging system."""

    def __init__(self, engine: Optional[EventEngine] = None):
        """
        Initialize the EventLogger.

        Args:
            engine: Optional event engine to use (defaults to global)
        """
        self.engine = engine or get_event_engine()
        self._register_handlers()

    def _register_handlers(self) -> None:
        """Register handlers for all event types."""
        for event_type in EventType:
            self.engine.register(event_type, self._log_event)

    def _log_event(self, event: Event) -> None:
        """Log an event with appropriate log level."""
        # Use different log levels based on event type
        if event.type in (EventType.EVENT_RISK_ALERT, EventType.EVENT_KILL_SWITCH):
            log_level = logging.WARNING
        elif event.type == EventType.EVENT_ORDER_REJECTED:
            log_level = logging.ERROR
        else:
            log_level = logging.DEBUG

        logger.log(
            log_level,
            f"[{event.type}] source={event.source} data={event.data}"
        )


# ============================================================================
# Module Initialization
# ============================================================================

def init_event_engine(start: bool = True) -> EventEngine:
    """
    Initialize the global EventEngine.

    Args:
        start: Whether to start the engine immediately (default: True)

    Returns:
        The initialized EventEngine instance
    """
    engine = get_event_engine()

    # Add default event logger
    EventLogger(engine)

    if start:
        if not engine.is_running():
            # Note: This should be called from within an async context
            logger.warning("EventEngine.start() should be called from async context")
            engine.start()

    return engine


if __name__ == "__main__":
    # Simple test of the EventEngine
    async def test_event_engine():
        engine = EventEngine()

        # Register test handlers
        def handle_tick(event: Event):
            print(f"Tick received: {event.data}")

        def handle_signal(event: Event):
            print(f"Signal received: {event.data}")

        engine.register(EventType.EVENT_TICK, handle_tick)
        engine.register(EventType.EVENT_SIGNAL, handle_signal)

        engine.start()

        # Test events
        await engine.put(Event(type=EventType.EVENT_TICK, data={"price": 50000}))
        await engine.put(Event(type=EventType.EVENT_SIGNAL, data={"action": "BUY"}))

        await asyncio.sleep(0.1)
        await engine.stop()

    asyncio.run(test_event_engine())
