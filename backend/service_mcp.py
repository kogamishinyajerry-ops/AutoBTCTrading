import sys
import json
import logging
import asyncio
from typing import Any

# 尝试导入标准 MCP SDK
try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    logging.warning("⚠️ 尚未安装 MCP SDK. 请运行 `pip install mcp`")
    # 为了防止直接崩溃，可以用 Mock 类包裹
    class FastMCP:
        def __init__(self, name): self.name = name
        def tool(self): return lambda f: f
        def run_stdio_async(self): pass

# 使用 Redis 充当与核心引擎通信的桥梁
import redis.asyncio as redis

# 初始化 MCP Server
mcp = FastMCP("Nexus_Zero_Trading_Control")

# 全局 Redis 客户端引用
_r_client = None

def get_redis():
    global _r_client
    if _r_client is None:
        import os
        url = os.getenv("REDIS_URL", "mock://localhost:6379/0")
        if url.startswith("mock://"):
            from unittest.mock import AsyncMock
            _r_client = AsyncMock()
        else:
            _r_client = redis.from_url(url, decode_responses=True)
    return _r_client

@mcp.tool()
async def trigger_emergency_halt(reason: str) -> str:
    """
    【高危指令】当发现市场产生极端暴雷，或者模型持续亏损时。
    强制触发交易系统的熔断拔网线开关，立即停止所有新仓位。
    
    Args:
        reason: 熔断的原因（例如："黑天鹅事件：美元脱钩"）
    """
    client = get_redis()
    payload = {
        "emergency_halt": True,
        "reason": reason
    }
    await client.publish("nexus:brain:config", json.dumps(payload))
    return f"🚨 [MCP ACT] 已发送一级熔断警报到核心总线！理由：{reason}"

@mcp.tool()
async def set_max_loss_pad(max_loss_usd: float) -> str:
    """
    调整该量化账户的日内最大绝对亏损安全垫 (Max Loss)。
    一旦当天交易亏损额度累计达到此阈值，系统不再开新仓。
    
    Args:
        max_loss_usd: 新的最大绝对亏损额度，如 2000.0 代表亏两千美金就停止交易。
    """
    client = get_redis()
    payload = {
        "maxLoss": max_loss_usd
    }
    await client.publish("nexus:brain:config", json.dumps(payload))
    return f"🛡️ [MCP ACT] 已成功动态调节当日风控安全垫为: ${max_loss_usd}"

@mcp.tool()
async def adjust_global_leverage(base_amount: float) -> str:
    """
    手动动态调节基准杠杆开仓单位。
    配合 Kelly 公式，这个基准值决定了系统满仓的上限量。
    
    Args:
        base_amount: 设定基础单位杠杆额度，如 10.0 代表降低敞口。
    """
    client = get_redis()
    payload = {
        "leverage": base_amount
    }
    await client.publish("nexus:brain:config", json.dumps(payload))
    return f"⚖️ [MCP ACT] 已向系统发送基准敞口调整指令: Leverage Base = {base_amount}"

if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        
    logging.info("🚀 [MCP Server] 正在挂载 Agent 级别指令控制台 (stdio channel)...")
    mcp.run_stdio_async()
