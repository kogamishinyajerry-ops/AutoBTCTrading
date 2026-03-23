"""
Coordinator Agent - 多 Agent 系统协调器
基于 Temporal 工作流引擎的任务编排
"""
import asyncio
import logging
import time
import uuid
from typing import Dict, Any, List, Optional, Any as AnyType

from .base import Agent
from ..protocol.messages import MessageType, Message, create_message, create_ack


class CoordinatorAgent(Agent):
    """协调器 Agent - 负责任务分发与 Agent 生命周期管理"""

    def __init__(self, agent_id: str = "coordinator", config: Dict[str, Any] = None):
        super().__init__(agent_id, config or {})
        self.agents: Dict[str, str] = {}  # agent_id -> status
        self.message_bus = config.get("message_bus")
        self.task_queue: asyncio.Queue = asyncio.Queue()
        self.active_tasks: Dict[str, Dict] = {}
        self.heartbeat_interval = config.get("heartbeat_interval", 30)
        self._heartbeat_task: Optional[asyncio.Task] = None

    async def initialize(self) -> None:
        """初始化协调器"""
        self.logger.info("🚀 Initializing Coordinator Agent...")

        # 注册已知 Agents
        self._register_agents()

        # 如果有消息总线，订阅 coordinator 频道
        if self.message_bus:
            await self.message_bus.subscribe("coordinator", self._handle_message)

        # 启动心跳任务
        self._heartbeat_task = await self.create_background_task(self._heartbeat_loop())

        # 启动任务处理器
        await self.create_background_task(self._process_tasks())

        self.logger.info(f"✅ Coordinator Agent initialized with {len(self.agents)} agents registered")

    def _register_agents(self) -> None:
        """注册已知的 Agents"""
        # 这些是已知的 Agent 类型，实际实例会在运行时注册
        self.agents = {
            "strategy_agent": "idle",
            "backtest_agent": "idle",
            "execution_agent": "idle",
            "risk_agent": "idle",
            "research_agent": "idle",
            "monitoring_agent": "idle",
        }
        self.logger.info(f"📋 Registered agents: {list(self.agents.keys())}")

    async def process_message(self, message: Message) -> Dict[str, Any]:
        """处理消息"""
        self.logger.info(f"📥 Processing message: {message.message_type.value}")

        try:
            if message.message_type == MessageType.TASK_ASSIGN:
                return await self._handle_task_assign(message)

            elif message.message_type == MessageType.AGENT_START:
                return await self._handle_agent_start(message)

            elif message.message_type == MessageType.AGENT_STOP:
                return await self._handle_agent_stop(message)

            elif message.message_type == MessageType.EMERGENCY_HALT:
                return await self._handle_emergency_halt(message)

            elif message.message_type == MessageType.HEARTBEAT:
                return await self._handle_heartbeat(message)

            elif message.message_type == MessageType.ACK:
                return await self._handle_ack(message)

            else:
                self.logger.warning(f"⚠️ Unknown message type: {message.message_type.value}")
                return {"status": "error", "message": "Unknown message type"}

        except Exception as e:
            self.logger.error(f"❌ Error processing message: {e}")
            return {"status": "error", "error": str(e)}

    async def _handle_task_assign(self, message: Message) -> Dict[str, Any]:
        """处理任务分配"""
        payload = message.payload
        task_type = payload.get("task_type")
        target_agent = payload.get("target_agent")

        # 生成任务 ID
        task_id = str(uuid.uuid4())
        task = {
            "task_id": task_id,
            "task_type": task_type,
            "target_agent": target_agent,
            "payload": payload,
            "status": "pending",
            "created_at": time.time(),
            "timeout": payload.get("timeout", 300),
        }

        self.active_tasks[task_id] = task
        await self.task_queue.put(task)

        self.logger.info(f"📋 Task assigned: {task_id} ({task_type}) -> {target_agent}")

        return {
            "status": "success",
            "task_id": task_id,
            "message": "Task queued successfully",
        }

    async def _handle_agent_start(self, message: Message) -> Dict[str, Any]:
        """处理 Agent 启动"""
        agent_id = message.payload.get("agent_id")
        self.agents[agent_id] = "running"
        self.logger.info(f"✅ Agent started: {agent_id}")
        return {"status": "success", "message": f"Agent {agent_id} marked as running"}

    async def _handle_agent_stop(self, message: Message) -> Dict[str, Any]:
        """处理 Agent 停止"""
        agent_id = message.payload.get("agent_id")
        self.agents[agent_id] = "stopped"
        self.logger.info(f"⏹️ Agent stopped: {agent_id}")
        return {"status": "success", "message": f"Agent {agent_id} marked as stopped"}

    async def _handle_emergency_halt(self, message: Message) -> Dict[str, Any]:
        """处理紧急停止"""
        self.logger.error("🚨 EMERGENCY HALT received!")

        # 停止所有 Agents
        halt_message = create_message(
            MessageType.EMERGENCY_HALT,
            "coordinator",
            None,  # broadcast
            {"reason": message.payload.get("reason", "Emergency halt triggered")},
        )

        # 发送到所有 Agents
        if self.message_bus:
            for agent_id in self.agents.keys():
                agent_message = create_message(
                    MessageType.EMERGENCY_HALT,
                    "coordinator",
                    agent_id,
                    halt_message.payload,
                )
                await self.message_bus.publish(f"agent_{agent_id}", agent_message)

        # 停止所有活跃任务
        for task_id, task in self.active_tasks.items():
            if task["status"] == "running":
                task["status"] = "halted"

        self.logger.error("🚨 All agents halted")
        return {"status": "success", "message": "Emergency halt executed"}

    async def _handle_heartbeat(self, message: Message) -> Dict[str, Any]:
        """处理心跳"""
        agent_id = message.sender_id
        self.agents[agent_id] = "alive"
        return create_ack("coordinator", agent_id, message, {"status": "alive"})

    async def _handle_ack(self, message: Message) -> Dict[str, Any]:
        """处理 ACK"""
        # 更新任务状态
        correlation_id = message.correlation_id
        if correlation_id:
            for task_id, task in self.active_tasks.items():
                if task.get("correlation_id") == correlation_id:
                    task["status"] = "completed"
                    task["completed_at"] = time.time()
                    self.logger.info(f"✅ Task completed: {task_id}")

        return {"status": "success"}

    async def _handle_message(self, message: Message) -> None:
        """处理接收到的消息"""
        result = await self.process_message(message)
        self.logger.debug(f"📤 Response: {result}")

    async def _process_tasks(self) -> None:
        """处理任务队列"""
        self.logger.info("🔄 Starting task processor")

        while self._running:
            try:
                # 从队列获取任务
                task = await asyncio.wait_for(self.task_queue.get(), timeout=1.0)

                # 分发任务
                await self._dispatch_task(task)

                await asyncio.sleep(0.1)  # 避免忙等待

            except asyncio.TimeoutError:
                continue
            except Exception as e:
                self.logger.error(f"❌ Error processing task: {e}")

    async def _dispatch_task(self, task: Dict[str, Any]) -> None:
        """分发任务到目标 Agent"""
        task_id = task["task_id"]
        target_agent = task["target_agent"]

        self.logger.info(f"📤 Dispatching task {task_id} to {target_agent}")

        # 创建任务消息
        task_message = create_message(
            MessageType.TASK_ASSIGN,
            "coordinator",
            target_agent,
            {
                "task_id": task_id,
                "task_type": task["task_type"],
                "payload": task["payload"],
            },
            correlation_id=task_id,
        )

        # 发送到目标 Agent
        if self.message_bus:
            await self.message_bus.publish(f"agent_{target_agent}", task_message)
            task["status"] = "dispatched"
            task["dispatched_at"] = time.time()
        else:
            self.logger.warning("⚠️ No message bus available, task cannot be dispatched")
            task["status"] = "failed"
            task["error"] = "No message bus available"

    async def _heartbeat_loop(self) -> None:
        """心跳循环"""
        self.logger.info("💓 Starting heartbeat loop")

        while self._running:
            try:
                # 发送心跳到所有 Agents
                for agent_id, status in self.agents.items():
                    if status in ["running", "alive"]:
                        heartbeat_msg = create_message(
                            MessageType.HEARTBEAT,
                            "coordinator",
                            agent_id,
                            {"timestamp": time.time()},
                        )

                        if self.message_bus:
                            await self.message_bus.publish(f"agent_{agent_id}", heartbeat_msg)

                await asyncio.sleep(self.heartbeat_interval)

            except asyncio.CancelledError:
                self.logger.info("⏹️ Heartbeat loop stopped")
                break
            except Exception as e:
                self.logger.error(f"❌ Error in heartbeat loop: {e}")

    async def shutdown(self) -> None:
        """关闭协调器"""
        self.logger.info("⏹️ Shutting down Coordinator Agent...")

        # 清理超时任务
        current_time = time.time()
        for task_id, task in self.active_tasks.items():
            if task["status"] in ["pending", "running"]:
                elapsed = current_time - task.get("created_at", 0)
                if elapsed > task.get("timeout", 300):
                    task["status"] = "timeout"

        self.logger.info(f"📊 Task summary: {len(self.active_tasks)} tasks total")
        completed = sum(1 for t in self.active_tasks.values() if t["status"] == "completed")
        self.logger.info(f"✅ Completed: {completed}/{len(self.active_tasks)}")

    # 公共 API
    async def assign_task(self, task_type: str, target_agent: str, payload: Dict[str, Any], timeout: int = 300) -> str:
        """分配任务（公共 API）"""
        task = {
            "task_type": task_type,
            "target_agent": target_agent,
            "payload": payload,
            "timeout": timeout,
        }

        result = await self.process_message(
            create_message(
                MessageType.TASK_ASSIGN,
                "external",
                "coordinator",
                task,
            )
        )

        return result.get("task_id")

    def get_agent_status(self) -> Dict[str, str]:
        """获取所有 Agent 状态"""
        return self.agents.copy()

    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """获取任务状态"""
        return self.active_tasks.get(task_id)

    def get_all_tasks(self) -> Dict[str, Dict[str, Any]]:
        """获取所有任务"""
        return self.active_tasks.copy()
