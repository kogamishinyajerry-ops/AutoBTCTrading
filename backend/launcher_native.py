import asyncio
import logging
import json
import websockets
import ccxt.pro as ccxt
from unittest.mock import AsyncMock

# 导入5大微服务节点
from service_ingestion import IngestionNode
from service_brain import BrainNode
from service_executor import ExecutionNode
from service_storage import StorageNode
from service_evolution import EvolutionNode

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | LAUNCHER | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("NativeLauncher")

class SharedMockPubSub:
    """An advanced Mock PubSub that can bridge between our 5 node classes when running natively."""
    def __init__(self):
        self.channels = {}
        self.ws_clients = set()

    async def publish(self, channel, message):
        # 1. Internal microservice routing
        if channel not in self.channels:
            self.channels[channel] = []
        for q in self.channels[channel]:
            await q.put({"type": "message", "channel": channel, "data": message})
            
        # 2. External WebUI routing
        if self.ws_clients and "signals" in channel:
            logger.info(f"📡 [Broadcast] Sending signal to {len(self.ws_clients)} clients...")
            dead_clients = []
            for ws in self.ws_clients:
                try:
                    await ws.send(message)
                except Exception as e:
                    logger.warning(f"Failed to send to WS client: {e}")
                    dead_clients.append(ws)
            for dc in dead_clients:
                if dc in self.ws_clients:
                    self.ws_clients.remove(dc)

    def pubsub(self):
        ps = type('PubSubObj', (), {})()
        
        async def subscribe(channel):
            q = asyncio.Queue()
            if channel not in self.channels:
                self.channels[channel] = []
            self.channels[channel].append(q)
            ps._q = q
            
        async def listen():
            while True:
                msg = await ps._q.get()
                yield msg
                
        ps.subscribe = subscribe
        ps.listen = listen
        return ps

async def websocket_handler(websocket, mock_ps):
    logger.info(f"⚡ [WebSocket] Incoming connection attempt...")
    mock_ps.ws_clients.add(websocket)
    logger.info(f"🌐 [WebSocket] Frontend connected. Total: {len(mock_ps.ws_clients)}")
    
    # Send History Data immediately with timeout
    exchange = ccxt.kraken()
    try:
        logger.info("⏳ [WebSocket] Fetching historical k-lines for new client...")
        ohlcv_data = await asyncio.wait_for(exchange.fetch_ohlcv('BTC/USDT', timeframe='1m', limit=150), timeout=5.0)
        formatted_history = []
        for kline in ohlcv_data:
            formatted_history.append({
                'time': int(kline[0] / 1000), 
                'open': kline[1],
                'high': kline[2],
                'low': kline[3],
                'close': kline[4]
            })
        await websocket.send(json.dumps({"type": "history", "data": formatted_history}))
        logger.info("✅ [WebSocket] History sent to client.")
    except asyncio.TimeoutError:
        logger.warning("⚠️ [WebSocket] Kraken history fetch timed out. UI may start empty.")
    except Exception as e:
        logger.error(f"Failed to fetch initial history for UI: {e}")
    finally:
        await exchange.close()

    try:
        async for _ in websocket: # Keep connection alive
            pass
    except websockets.ConnectionClosed:
        pass
    finally:
        if websocket in mock_ps.ws_clients:
            mock_ps.ws_clients.remove(websocket)
        logger.info("📡 [WebSocket] Frontend disconnected.")

async def start_ws_server(mock_ps):
    logger.info("🌐 [Visual Gateway] Starting server on ws://127.0.0.1:8765 ...")
    async with websockets.serve(lambda ws: websocket_handler(ws, mock_ps), "127.0.0.1", 8765):
        logger.info("✅ [Visual Gateway] Server is now LISTENING on 127.0.0.1:8765.")
        await asyncio.Future()


async def bootstrap_cluster():
    logger.info("==================================================")
    logger.info("🚀 INITIATING NATIVE MICROSERVICES MOCK CLUSTER 🚀")
    logger.info("==================================================")
    
    # 建立全局共享的内存级 Redis 总线
    shared_redis = AsyncMock()
    mock_ps = SharedMockPubSub()
    shared_redis.publish = mock_ps.publish
    shared_redis.pubsub = mock_ps.pubsub
    
    # Node 1: Ingestion
    ingestion = IngestionNode()
    ingestion.redis_client = shared_redis
    
    # Node 2: Brain
    brain = BrainNode()
    brain.redis_client = shared_redis
    
    # Node 3: Executor
    executor = ExecutionNode()
    executor.redis_client = shared_redis
    
    # Node 4: Storage
    storage = StorageNode()
    storage.redis_client = shared_redis
    
    # Node 5: Evolution
    evolution = EvolutionNode()
    evolution.redis_client = shared_redis

    logger.info("✅ Core cluster instantiated. Firing async task group...")

    try:
        await asyncio.gather(
            start_ws_server(mock_ps),
            ingestion.start(),
            brain.start(),
            executor.start(),
            storage.start(),
            evolution.start()
        )
    except Exception as e:
        logger.error(f"Cluster crashed: {e}")

if __name__ == "__main__":
    import sys
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        asyncio.run(bootstrap_cluster())
    except KeyboardInterrupt:
        logger.info("Cluster shut down.")
