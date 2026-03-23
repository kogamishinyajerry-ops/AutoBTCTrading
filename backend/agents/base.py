"""
Agent 基类 - 所有 Agents 的基础接口
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import logging
import asyncio
import time


class Agent(ABC):
    """Agent 抽象基类 - 所有智能体的基础"""

    def __init__(self, agent_id: str, config: Dict[str, Any]):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = logging.getLogger(f"Agent.{agent_id}")
        self._running = False
        self._tasks = []

    @abstractmethod
    async def initialize(self) -> None:
        """初始化 Agent - 加载模型、配置等"""

    @abstractmethod
    async def process_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """处理消息 - Agent 的主要工作循环"""

    @abstractmethod
    async def shutdown(self) -> None:
        """优雅关闭 Agent - 清理资源"""

    async def start(self) -> None:
        """启动 Agent"""
        self._running = True
        await self.initialize()
        self.logger.info(f"✅ Agent {self.agent_id} started")

    async def stop(self) -> None:
        """停止 Agent"""
        self._running = False

        # 取消所有后台任务
        for task in self._tasks:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        await self.shutdown()
        self.logger.info(f"⏹️ Agent {self.agent_id} stopped")

    async def create_background_task(self, coro) -> None:
        """创建后台任务"""
        if self._running:
            task = asyncio.create_task(coro)
            self._tasks.append(task)
            return task
        return None

    def is_running(self) -> bool:
        """检查 Agent 是否运行中"""
        return self._running

    def get_config(self, key: str, default: Any = None) -> Any:
        """获取配置"""
        return self.config.get(key, default)

    def set_config(self, key: str, value: Any) -> None:
        """设置配置"""
        self.config[key] = value
