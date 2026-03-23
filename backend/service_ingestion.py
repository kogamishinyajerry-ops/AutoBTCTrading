import asyncio
import logging
import json
import os
import time
import redis.asyncio as redis
from core.data_engine import DataStreamManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | INGESTION | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("ServiceIngestion")

class IngestionNode:
    def __init__(self):
        self.redis_url = os.getenv("REDIS_URL", "mock://localhost:6379/0")
        self.data_manager = DataStreamManager()
        self._running = False

    async def _redis_publisher_loop(self):
        """Pulls from DataStreamManager memory_bus and pushes to Redis streams/channels"""
        if not hasattr(self, 'redis_client'):
            if self.redis_url.startswith("mock://"):
                from unittest.mock import AsyncMock
                self.redis_client = AsyncMock()
            else:
                self.redis_client = redis.from_url(self.redis_url)
            
        logger.info(f"🔗 Connected to Redis Bus at {self.redis_url}")
        
        while self._running:
            try:
                if len(self.data_manager.memory_bus) > 0:
                    packet = self.data_manager.memory_bus.popleft()
                    packet["orderbook"] = {
                        "bids": self.data_manager.orderbook["bids"][:5],
                        "asks": self.data_manager.orderbook["asks"][:5],
                    }
                    # Publish Data Packet to Redis Channel
                    payload = json.dumps(packet)
                    await self.redis_client.publish("nexus:ingestion:market_data", payload)
                    logger.debug(f"📤 Published market data to Redis: {payload[:50]}...")
                
                # We also need to stream live orderbook to frontend via redis
                if self.data_manager.orderbook['bids']:
                    ob_payload = json.dumps({
                        "bids": self.data_manager.orderbook['bids'][:5],
                        "asks": self.data_manager.orderbook['asks'][:5]
                    })
                    await self.redis_client.publish("nexus:ingestion:orderbook", ob_payload)
                    
                await asyncio.sleep(0.05) # 50ms polling
            except Exception as e:
                logger.error(f"Redis Publisher Error: {e}")
                await asyncio.sleep(1)

    async def start(self):
        self._running = True
        logger.info("🚀 Starting Ingestion Microservice...")
        
        await asyncio.gather(
            self.data_manager.run_forever(),
            self._redis_publisher_loop()
        )

if __name__ == "__main__":
    node = IngestionNode()
    try:
        asyncio.run(node.start())
    except KeyboardInterrupt:
        logger.info("Ingestion Node shutting down.")
