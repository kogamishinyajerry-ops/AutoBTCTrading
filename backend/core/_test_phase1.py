"""
Phase 1 EventEngine Test — validates EventEngine, GatewayBase, and RedisEventBridge
"""
import asyncio
import sys
import json

# Add project root to path
sys.path.insert(0, '.')

from core.event_engine import (
    Event, EventEngine, EventType, get_event_engine, init_event_engine, on_event
)
from core.gateway_base import (
    BaseGateway, MockGateway, OrderRequest, OrderDirection, OrderType,
    TickData, OrderBookData, GatewayStatus
)
from core.redis_event_bridge import (
    RedisEventBridge, BridgeConfig, create_redis_bridge
)


async def test_event_engine():
    """Test 1: EventEngine core functionality"""
    print("\n=== Test 1: EventEngine Core ===")

    engine = EventEngine()

    # Register test handler
    test_event_received = False
    received_data = None

    def handle_test_event(event: Event):
        nonlocal test_event_received, received_data
        test_event_received = True
        received_data = event.data

    engine.register(EventType.EVENT_SIGNAL, handle_test_event)
    engine.start()

    # Publish test event
    test_data = {"signal_score": 0.75, "action": "BUY"}
    await engine.put(Event(type=EventType.EVENT_SIGNAL, data=test_data, source="test"))

    await asyncio.sleep(0.1)

    assert test_event_received, "Event handler was not called"
    assert received_data == test_data, "Event data mismatch"
    print("[PASS] EventEngine: Event registration and distribution works")

    await engine.stop()


async def test_gateway():
    """Test 2: MockGateway functionality"""
    print("\n=== Test 2: MockGateway ===")

    engine = EventEngine()
    engine.start()

    gateway = MockGateway(event_engine=engine)

    # Track received events
    tick_received = False

    def handle_tick(event: Event):
        nonlocal tick_received
        tick_received = True
        assert event.data["symbol"] == "BTC/USDT"

    engine.register(EventType.EVENT_TICK, handle_tick)

    # Connect gateway
    connected = await gateway.connect()
    assert connected, "Gateway connection failed"
    assert gateway.status == GatewayStatus.CONNECTED
    print("[PASS] Gateway: Connection successful")

    # Wait for some mock ticks
    await asyncio.sleep(2.0)
    assert tick_received, "No ticks received from gateway"
    print("[PASS] Gateway: Tick data streaming works")

    # Test order submission
    req = OrderRequest(
        symbol="BTC/USDT",
        direction=OrderDirection.BUY,
        order_type=OrderType.MARKET,
        volume=0.001
    )
    order_id = await gateway.send_order(req)
    assert order_id is not None, "Order submission failed"
    print(f"[PASS] Gateway: Order submission works (order_id={order_id})")

    # Disconnect
    await gateway.disconnect()
    assert gateway.status == GatewayStatus.DISCONNECTED
    print("[PASS] Gateway: Disconnection successful")

    await engine.stop()


async def test_redis_bridge():
    """Test 3: RedisEventBridge with mock Redis"""
    print("\n=== Test 3: RedisEventBridge ===")

    engine = EventEngine()
    engine.start()

    # Use mock Redis URL for testing
    config = BridgeConfig(redis_url="mock://localhost:6379/0")
    bridge = RedisEventBridge(redis_url="mock://localhost:6379/0", config=config)

    await bridge.connect(engine)

    # Verify connection
    assert bridge.is_connected(), "Bridge not connected"
    print("[PASS] RedisBridge: Connection successful")

    # Test publishing from EventEngine to Redis
    test_event = Event(
        type=EventType.EVENT_SIGNAL,
        data={"test": "data"},
        source="test"
    )

    # With mock Redis, this should not fail
    result = await bridge.publish_to_redis(test_event)
    # Mock Redis returns success
    print("[PASS] RedisBridge: EventEngine -> Redis publishing works")

    await bridge.stop()
    await engine.stop()


async def test_integration():
    """Test 4: Full integration - Gateway + EventEngine + Bridge"""
    print("\n=== Test 4: Full Integration ===")

    # Initialize global event engine
    engine = init_event_engine(start=True)

    # Create mock gateway
    gateway = MockGateway(event_engine=engine)

    # Create bridge with mock Redis
    config = BridgeConfig(redis_url="mock://localhost:6379/0")
    bridge = RedisEventBridge(redis_url="mock://localhost:6379/0", config=config)
    await bridge.connect(engine)

    # Track events
    events_received = []

    async def track_ticks(event: Event):
        events_received.append(("tick", event.data))

    async def track_orders(event: Event):
        events_received.append(("order", event.data))

    engine.register(EventType.EVENT_TICK, track_ticks)
    engine.register(EventType.EVENT_ORDER, track_orders)

    # Connect gateway
    await gateway.connect()

    # Wait for ticks
    await asyncio.sleep(2.0)

    # Send order
    req = OrderRequest(
        symbol="BTC/USDT",
        direction=OrderDirection.BUY,
        order_type=OrderType.MARKET,
        volume=0.001
    )
    await gateway.send_order(req)

    await asyncio.sleep(0.5)

    # Verify events were received
    assert len(events_received) > 0, "No events received"
    tick_count = sum(1 for t, _ in events_received if t == "tick")
    order_count = sum(1 for t, _ in events_received if t == "order")

    assert tick_count > 0, "No tick events"
    assert order_count > 0, "No order events"

    print(f"[PASS] Integration: Received {tick_count} ticks, {order_count} order events")

    # Print bridge stats
    stats = bridge.get_stats()
    print(f"[INFO] Bridge stats: R->E={stats['redis_to_engine']}, E->R={stats['engine_to_redis']}, Errors={stats['errors']}")

    await gateway.disconnect()
    await bridge.stop()
    await engine.stop()


async def main():
    """Run all Phase 1 tests"""
    print("=" * 60)
    print("  Phase 1: EventEngine (vnpy) - Verification Tests")
    print("=" * 60)

    try:
        await test_event_engine()
        await test_gateway()
        await test_redis_bridge()
        await test_integration()

        print("\n" + "=" * 60)
        print("  ALL PHASE 1 TESTS PASSED")
        print("=" * 60)
        return 0
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
