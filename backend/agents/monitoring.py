"""
Monitoring Agent - 系统监控专家
负责系统性能监控、异常检测、告警
"""
import asyncio
import logging
import psutil
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta

from .base import Agent
from ..protocol.messages import MessageType, Message, create_ack

logger = logging.getLogger("MonitoringAgent")


class MonitoringAgent(Agent):
    """系统监控 Agent - 负责性能监控与告警"""

    def __init__(self, agent_id: str = "monitoring_agent", config: Dict[str, Any] = None):
        super().__init__(agent_id, config or {})
        self.message_bus = config.get("message_bus")
        self.metrics_history: Dict[str, List] = {}
        self.alerts: List[Dict] = []
        self.anomalies: List[Dict] = []
        self.agent_health: Dict[str, Dict] = {}
        self.alert_cooldowns: Dict[str, float] = {}

    async def initialize(self) -> None:
        """初始化监控 Agent"""
        self.logger.info("📊 Initializing Monitoring Agent...")

        # 初始化指标历史
        self.metrics_history = {
            "cpu": [],
            "memory": [],
            "disk": [],
            "network": [],
            "latency": [],
            "uptime": [],
        }

        # 如果有消息总线，订阅频道
        if self.message_bus:
            await self.message_bus.subscribe(f"agent_{self.agent_id}", self._handle_message)

        # 启动监控任务
        await self.create_background_task(self._system_monitoring_loop())
        await self.create_background_task(self._agent_health_check_loop())
        await self.create_background_task(self._alert_cleanup_loop())

        self.logger.info("✅ Monitoring Agent initialized")

    async def process_message(self, message: Message) -> Dict[str, Any]:
        """处理消息"""
        self.logger.info(f"📥 Processing message: {message.message_type.value}")

        try:
            if message.message_type == MessageType.HEALTH_CHECK:
                return await self._health_check(message.payload)

            elif message.message_type == MessageType.METRICS_REPORT:
                return await self._generate_metrics_report(message.payload)

            elif message.message_type == MessageType.ALERT:
                return await self._handle_alert(message.payload)

            elif message.message_type == MessageType.ANOMALY_DETECTED:
                return await self._handle_anomaly(message.payload)

            elif message.message_type == MessageType.TASK_ASSIGN:
                return await self._handle_task(message.payload)

            elif message.message_type == MessageType.HEARTBEAT:
                return {"status": "alive", "message": "Monitoring agent is alive"}

            elif message.message_type == MessageType.EMERGENCY_HALT:
                return await self._handle_emergency_halt()

            else:
                self.logger.warning(f"⚠️ Unknown message type: {message.message_type.value}")
                return {"status": "error", "message": "Unknown message type"}

        except Exception as e:
            self.logger.error(f"❌ Error processing message: {e}")
            return {"status": "error", "error": str(e)}

    async def _health_check(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """健康检查"""
        target = payload.get("target", "system")

        if target == "system":
            return await self._check_system_health()
        elif target == "agents":
            return await self._check_agents_health()
        else:
            return await self._check_agent_health(target)

    async def _check_system_health(self) -> Dict[str, Any]:
        """检查系统健康"""
        # CPU
        cpu_percent = psutil.cpu_percent(interval=1)
        cpu_count = psutil.cpu_count()

        # Memory
        memory = psutil.virtual_memory()
        memory_percent = memory.percent
        memory_used = memory.used / (1024**3)  # GB
        memory_total = memory.total / (1024**3)  # GB

        # Disk
        disk = psutil.disk_usage("/")
        disk_percent = disk.percent
        disk_used = disk.used / (1024**3)  # GB
        disk_total = disk.total / (1024**3)  # GB

        # Network
        net_io = psutil.net_io_counters()
        net_sent = net_io.bytes_sent / (1024**2)  # MB
        net_recv = net_io.bytes_recv / (1024**2)  # MB

        # 判断健康状态
        health_status = "healthy"
        issues = []

        if cpu_percent > 90:
            health_status = "warning"
            issues.append(f"High CPU usage: {cpu_percent}%")

        if memory_percent > 90:
            health_status = "warning"
            issues.append(f"High memory usage: {memory_percent}%")

        if disk_percent > 90:
            health_status = "warning"
            issues.append(f"High disk usage: {disk_percent}%")

        # 记录指标
        timestamp = datetime.now()
        self.metrics_history["cpu"].append((timestamp, cpu_percent))
        self.metrics_history["memory"].append((timestamp, memory_percent))
        self.metrics_history["disk"].append((timestamp, disk_percent))
        self.metrics_history["network"].append((timestamp, net_sent + net_recv))

        # 限制历史长度
        max_history = 1000
        for key in self.metrics_history:
            if len(self.metrics_history[key]) > max_history:
                self.metrics_history[key] = self.metrics_history[key][-max_history:]

        return {
            "status": health_status,
            "timestamp": timestamp.isoformat(),
            "cpu": {
                "percent": cpu_percent,
                "count": cpu_count,
            },
            "memory": {
                "percent": memory_percent,
                "used_gb": round(memory_used, 2),
                "total_gb": round(memory_total, 2),
            },
            "disk": {
                "percent": disk_percent,
                "used_gb": round(disk_used, 2),
                "total_gb": round(disk_total, 2),
            },
            "network": {
                "sent_mb": round(net_sent, 2),
                "recv_mb": round(net_recv, 2),
            },
            "issues": issues,
        }

    async def _check_agents_health(self) -> Dict[str, Any]:
        """检查所有 Agents 健康"""
        return {
            "status": "healthy",
            "agents": self.agent_health.copy(),
        }

    async def _check_agent_health(self, agent_id: str) -> Dict[str, Any]:
        """检查单个 Agent 健康"""
        if agent_id in self.agent_health:
            return self.agent_health[agent_id]
        else:
            return {
                "status": "unknown",
                "message": f"Agent {agent_id} not found",
            }

    async def _generate_metrics_report(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """生成指标报告"""
        metric_type = payload.get("metric_type", "all")
        time_range = payload.get("time_range", "1h")

        # 时间范围过滤
        cutoff_time = datetime.now() - timedelta(hours=1)

        report = {
            "metric_type": metric_type,
            "time_range": time_range,
            "generated_at": datetime.now().isoformat(),
            "metrics": {},
        }

        if metric_type in ["all", "cpu"]:
            report["metrics"]["cpu"] = self._calculate_metric_stats("cpu", cutoff_time)

        if metric_type in ["all", "memory"]:
            report["metrics"]["memory"] = self._calculate_metric_stats("memory", cutoff_time)

        if metric_type in ["all", "disk"]:
            report["metrics"]["disk"] = self._calculate_metric_stats("disk", cutoff_time)

        return report

    def _calculate_metric_stats(self, metric_name: str, cutoff_time: datetime) -> Dict[str, Any]:
        """计算指标统计"""
        history = self.metrics_history.get(metric_name, [])

        # 过滤时间范围
        filtered = [(ts, val) for ts, val in history if ts >= cutoff_time]

        if not filtered:
            return {
                "count": 0,
                "current": 0,
                "avg": 0,
                "min": 0,
                "max": 0,
            }

        values = [val for ts, val in filtered]

        return {
            "count": len(filtered),
            "current": values[-1],
            "avg": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
        }

    async def _handle_alert(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """处理告警"""
        alert_type = payload.get("alert_type", "info")
        message = payload.get("message", "")
        severity = payload.get("severity", "info")

        alert = {
            "alert_id": f"alert_{len(self.alerts):06d}",
            "alert_type": alert_type,
            "message": message,
            "severity": severity,
            "timestamp": datetime.now().isoformat(),
            "acknowledged": False,
        }

        self.alerts.append(alert)

        # 检查是否需要立即告警（避免重复）
        alert_key = f"{alert_type}:{message}"
        if self._should_send_alert(alert_key, severity):
            await self._send_alert(alert)

        self.logger.warning(f"🚨 Alert: {alert_type} - {message} (Severity: {severity})")

        return {
            "status": "success",
            "alert_id": alert["alert_id"],
        }

    def _should_send_alert(self, alert_key: str, severity: str) -> bool:
        """判断是否应该发送告警（考虑冷却时间）"""
        now = time.time()

        # 检查冷却时间
        if alert_key in self.alert_cooldowns:
            last_sent = self.alert_cooldowns[alert_key]
            cooldown_seconds = 300  # 5分钟冷却

            if now - last_sent < cooldown_seconds:
                return False

        # 高严重性告警总是发送
        if severity in ["critical", "error"]:
            return True

        # 更新冷却时间
        self.alert_cooldowns[alert_key] = now
        return True

    async def _send_alert(self, alert: Dict[str, Any]) -> None:
        """发送告警通知"""
        # TODO: 实现实际的告警发送
        # - Telegram
        # - Email
        # - Webhook

        self.logger.error(f"📧 Sending alert: {alert['message']}")

    async def _handle_anomaly(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """处理异常检测"""
        anomaly = {
            "anomaly_id": f"anomaly_{len(self.anomalies):06d}",
            "metric": payload.get("metric", ""),
            "value": payload.get("value", 0),
            "expected_range": payload.get("expected_range", []),
            "severity": payload.get("severity", "warning"),
            "timestamp": datetime.now().isoformat(),
        }

        self.anomalies.append(anomaly)

        self.logger.warning(f"🔍 Anomaly detected: {anomaly['metric']} = {anomaly['value']}")

        # 高严重性异常发送告警
        if anomaly["severity"] in ["critical", "error"]:
            await self._handle_alert({
                "alert_type": "anomaly",
                "message": f"Anomaly detected in {anomaly['metric']}",
                "severity": anomaly["severity"],
            })

        return {
            "status": "success",
            "anomaly_id": anomaly["anomaly_id"],
        }

    async def _handle_task(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """处理任务"""
        task_type = payload.get("task_type")

        if task_type == "health_check":
            return await self._health_check(payload.get("payload", {}))

        elif task_type == "metrics_report":
            return await self._generate_metrics_report(payload.get("payload", {}))

        else:
            return {
                "status": "error",
                "message": f"Unknown task type: {task_type}",
            }

    async def _handle_emergency_halt(self) -> Dict[str, Any]:
        """处理紧急停止"""
        self.logger.error("🚨 Emergency halt received!")
        return {"status": "success", "message": "Emergency halt acknowledged"}

    async def _handle_message(self, message: Message) -> None:
        """处理接收到的消息"""
        result = await self.process_message(message)

        # 如果需要，发送 ACK
        if message.message_type == MessageType.TASK_ASSIGN:
            if self.message_bus:
                ack = create_ack(self.agent_id, message.sender_id, message, result)
                await self.message_bus.publish(f"agent_{message.sender_id}", ack)

        # 更新 Agent 健康
        if message.sender_id and message.message_type == MessageType.HEARTBEAT:
            self.agent_health[message.sender_id] = {
                "status": "alive",
                "last_heartbeat": datetime.now().isoformat(),
            }

    async def _system_monitoring_loop(self) -> None:
        """系统监控循环"""
        self.logger.info("🔄 Starting system monitoring loop")

        while self._running:
            try:
                # 每30秒检查一次系统健康
                await asyncio.sleep(30)

                health = await self._check_system_health()

                # 检查是否需要告警
                if health["status"] != "healthy":
                    for issue in health["issues"]:
                        await self._handle_alert({
                            "alert_type": "system",
                            "message": issue,
                            "severity": "warning",
                        })

            except asyncio.CancelledError:
                self.logger.info("⏹️ System monitoring loop stopped")
                break
            except Exception as e:
                self.logger.error(f"❌ Error in system monitoring loop: {e}")

    async def _agent_health_check_loop(self) -> None:
        """Agent 健康检查循环"""
        self.logger.info("🔄 Starting agent health check loop")

        while self._running:
            try:
                # 每60秒检查一次 Agent 健康
                await asyncio.sleep(60)

                # 清理超时的 Agent
                now = datetime.now()
                timeout = timedelta(minutes=5)

                for agent_id, health in list(self.agent_health.items()):
                    last_heartbeat = datetime.fromisoformat(health["last_heartbeat"])
                    if now - last_heartbeat > timeout:
                        self.logger.warning(f"⚠️ Agent {agent_id} is unresponsive")
                        await self._handle_alert({
                            "alert_type": "agent",
                            "message": f"Agent {agent_id} is unresponsive",
                            "severity": "warning",
                        })

            except asyncio.CancelledError:
                self.logger.info("⏹️ Agent health check loop stopped")
                break
            except Exception as e:
                self.logger.error(f"❌ Error in agent health check loop: {e}")

    async def _alert_cleanup_loop(self) -> None:
        """告警清理循环"""
        self.logger.info("🔄 Starting alert cleanup loop")

        while self._running:
            try:
                # 每小时清理一次旧告警
                await asyncio.sleep(3600)

                # 保留最近 24 小时的告警
                cutoff = datetime.now() - timedelta(hours=24)
                self.alerts = [
                    alert for alert in self.alerts
                    if datetime.fromisoformat(alert["timestamp"]) >= cutoff
                ]

                self.logger.info(f"🧹 Cleaned up alerts. Active alerts: {len(self.alerts)}")

            except asyncio.CancelledError:
                self.logger.info("⏹️ Alert cleanup loop stopped")
                break
            except Exception as e:
                self.logger.error(f"❌ Error in alert cleanup loop: {e}")

    # 公共 API
    def get_metrics_history(self, metric_type: str, limit: int = 100) -> List[tuple]:
        """获取指标历史"""
        history = self.metrics_history.get(metric_type, [])
        return history[-limit:]

    def get_alerts(self, limit: int = 100) -> List[Dict]:
        """获取告警"""
        return self.alerts[-limit:]

    def get_anomalies(self, limit: int = 100) -> List[Dict]:
        """获取异常"""
        return self.anomalies[-limit:]

    async def shutdown(self) -> None:
        """关闭监控 Agent"""
        self.logger.info("⏹️ Shutting down Monitoring Agent...")
        self.logger.info(f"📊 Total alerts: {len(self.alerts)}")
        self.logger.info(f"📊 Total anomalies: {len(self.anomalies)}")
