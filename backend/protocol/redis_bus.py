"""
Redis Pub/Sub 消息总线 - Agent 间通信基础设施
"""
import asyncio
import json
import logging
import time
import uuid
from typing import Callable, Dict, Optional, Any
import redis.asyncio as redis

from .messages import Message, MessageType, create_error


class RedisMessageBus:
    """Redis 消息总线 - 异步实现"""

    def __init__(self, redis_url: str = "redis://localhost:6379/0"):
        self.redis_url = redis_url
        self.redis_client: Optional[redis.Redis] = None
        self.subscribers: Dict[str, Callable] = {}
        self.logger = logging.getLogger("RedisMessageBus")
        self._subscription_tasks: Dict[str, asyncio.Task] = {}

    async def connect(self) -> None:
        """连接到 Redis"""
        try:
            self.redis_client = redis.from_url(self.redis_url)
            await self.redis_client.ping()
            self.logger.info(f"✅ Connected to Redis at {self.redis_url}")
        except Exception as e:
            self.logger.error(f"❌ Failed to connect to Redis: {e}")
            raise

    async def disconnect(self) -> None:
        """断开 Redis 连接"""
        if self.redis_client:
            await self.redis_client.close()
            self.logger.info("⏹️ Disconnected from Redis")

        # 取消所有订阅任务
        for channel, task in self._subscription_tasks.items():
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    async def publish(self, channel: str, message: Message) -> None:
        """发布消息到频道"""
        if not self.redis_client:
            raise RuntimeError("Redis client not connected")

        try:
            message_json = message.to_json()
            await self.redis_client.publish(channel, message_json)
            self.logger.debug(
                f"📤 Published to {channel}: {message.message_type.value} (from {message.sender_id})"
            )
        except Exception as e:
            self.logger.error(f"❌ Failed to publish message: {e}")
            raise

    async def subscribe(
        self,
        channel: str,
        handler: Callable[[Message], None],
        start_immediately: bool = True,
    ) -> asyncio.Task:
        """订阅频道并注册处理器"""

        if not self.redis_client:
            raise RuntimeError("Redis client not connected")

        async def listen():
            """监听消息"""
            pubsub = self.redis_client.pubsub()
            await pubsub.subscribe(channel)
            self.logger.info(f"🔔 Subscribed to channel: {channel}")

            try:
                async for msg in pubsub.listen():
                    if msg["type"] == "message":
                        try:
                            message_data = json.loads(msg["data"])
                            message = Message.from_dict(message_data)
                            await handler(message)
                        except json.JSONDecodeError as e:
                            self.logger.error(f"❌ Failed to decode JSON: {e}")
                        except Exception as e:
                            self.logger.error(f"❌ Error processing message: {e}")
            except asyncio.CancelledError:
                self.logger.info(f"⏹️ Unsubscribed from channel: {channel}")
                await pubsub.unsubscribe(channel)
                raise
            except Exception as e:
                self.logger.error(f"❌ Error in subscription for {channel}: {e}")
                raise

        # 创建并启动监听任务
        task = asyncio.create_task(listen())
        self._subscription_tasks[channel] = task

        self.logger.info(f"✅ Subscription task created for {channel}")

        return task

    async def request_response(
        self,
        channel: str,
        message: Message,
        timeout: float = 5.0,
    ) -> Message:
        """请求-响应模式"""
        # 生成唯一响应频道
        correlation_id = str(uuid.uuid4())
        message.correlation_id = correlation_id
        response_channel = f"{channel}_response_{correlation_id}"
        response_future = asyncio.Future()

        async def response_handler(msg: Message):
            if not response_future.done():
                response_future.set_result(msg)

        # 订阅响应频道
        await self.subscribe(response_channel, response_handler, start_immediately=True)

        # 发送请求
        await self.publish(channel, message)

        try:
            response = await asyncio.wait_for(response_future, timeout=timeout)
            return response
        except asyncio.TimeoutError:
            self.logger.error(f"⏱️ No response within {timeout} seconds")
            raise TimeoutError(f"No response within {timeout} seconds")
        finally:
            # 清理响应订阅
            if response_channel in self._subscription_tasks:
                task = self._subscription_tasks.pop(response_channel)
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    async def broadcast(self, message: Message, channels: list[str]) -> None:
        """广播消息到多个频道"""
        tasks = [self.publish(channel, message) for channel in channels]
        await asyncio.gather(*tasks, return_exceptions=True)

    def is_connected(self) -> bool:
        """检查是否已连接"""
        return self.redis_client is not None

    async def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        try:
            if self.redis_client:
                await self.redis_client.ping()
                return {
                    "status": "healthy",
                    "connected": True,
                    "subscribers": len(self.subscribers),
                }
            else:
                return {
                    "status": "unhealthy",
                    "connected": False,
                    "error": "Redis client not initialized",
                }
        except Exception as e:
            return {
                "status": "unhealthy",
                "connected": False,
                "error": str(e),
            }


# 模拟版本用于测试
class MockMessageBus:
    """模拟消息总线 - 用于测试"""

    def __init__(self):
        self.subscribers: Dict[str, list] = {}
        self.logger = logging.getLogger("MockMessageBus")

    async def connect(self) -> None:
        """连接（无操作）"""
        self.logger.info("✅ Mock message bus connected")

    async def disconnect(self) -> None:
        """断开连接（无操作）"""
        self.logger.info("⏹️ Mock message bus disconnected")

    async def publish(self, channel: str, message: Message) -> None:
        """发布消息"""
        if channel in self.subscribers:
            for handler in self.subscribers[channel]:
                try:
                    await handler(message)
                except Exception as e:
                    self.logger.error(f"❌ Error in handler: {e}")
        self.logger.debug(f"📤 Published to {channel}: {message.message_type.value}")

    async def subscribe(self, channel: str, handler: Callable, start_immediately: bool = True) -> asyncio.Task:
        """订阅频道"""
        if channel not in self.subscribers:
            self.subscribers[channel] = []
        self.subscribers[channel].append(handler)
        self.logger.info(f"🔔 Subscribed to channel: {channel}")
        return asyncio.create_task(self._dummy_task())

    async def _dummy_task(self):
        """空任务"""
        while True:
            await asyncio.sleep(1)

    async def request_response(self, channel: str, message: Message, timeout: float = 5.0) -> Message:
        """请求-响应（模拟）"""
        # 模拟延迟
        await asyncio.sleep(0.1)
        # 返回 ACK
        from .messages import create_ack
        return create_ack("mock_bus", message.sender_id, message)

    def is_connected(self) -> bool:
        return True

    async def health_check(self) -> Dict[str, Any]:
        return {"status": "healthy", "connected": True, "subscribers": len(self.subscribers)}
