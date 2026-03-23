import asyncio
import logging
import json
import os
import time
import random
import websockets
import redis.asyncio as redis
from core.data_engine import DataStreamManager
from core.analysis_engine import AnalysisBrain
from core.risk_manager import RiskGuard
from core.executor import TradeExecutor

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | %(name)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("SystemOrchestrator")

class MockPubSub:
    def __init__(self, broker):
        self.broker = broker
        self.q = asyncio.Queue()
    async def subscribe(self, channel):
        self.broker.subscribers[channel].append(self.q)
    async def listen(self):
        while True:
            msg = await self.q.get()
            yield {"type": "message", "data": msg}

class MockRedis:
    _instance = None
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MockRedis, cls).__new__(cls)
            import collections
            cls._instance.subscribers = collections.defaultdict(list)
        return cls._instance
    def pubsub(self):
        return MockPubSub(self)
    async def publish(self, channel, message):
        for q in self.subscribers[channel]:
            await q.put(message)
    async def aclose(self): pass

def get_redis_client(url):
    if url.startswith("mock://"):
        logger.info("⚠️ [WARN] Using IN-MEMORY MockRedis (No Docker).")
        return MockRedis()
    else:
        return redis.from_url(url, decode_responses=True)

class NexusOrchestrator:
    def __init__(self):
        """
        # 极高速 3 秒级交响乐指挥台 (Orchestrator)
        通过 Redis Pub/Sub 完全解耦数据摄取 (Ingestion)、因子计算 (Brain) 和风控拔枪 (Executor)。
        通过 asyncio.TaskGroup (Python 3.11+) 实现容错并发，一损俱损保证安全：
        如果数据源掉线重启，大脑和枪管也会同步休眠，不盲开乱枪。
        """
        # 解析环境变量，默认取本地内存 Mock (无须 Docker)
        self.redis_url = os.getenv("REDIS_URL", "mock://localhost:6379/0")
        self.redis_client = get_redis_client(self.redis_url)
        
        # 实例化核心组件 (此处以模拟/回测兼容形态启动)
        self.data_manager = DataStreamManager(exchanges=['bitget', 'okx', 'kraken', 'bybit', 'binance'], symbol="BTC/USDT", market_type='spot')
        self.analysis_brain = AnalysisBrain()
        self.history_cache = []
        self.risk_guard = RiskGuard(total_capital=100000.0)
        self.executor = TradeExecutor(exchange_client=None, risk_guard=self.risk_guard) # 实盘需传入 ccxt 实例
        
        # Telemetry / Health Check
        self.last_heartbeat = time.time()
        
    async def _publish_data_node(self):
        """
        **Node 1 [摄取层]**: DataStreamManager
        连接真实交易所数据！(Binance Live)
        """
        logger.info("📡 [Node Ingestion] 正在启动真实行情接入服务 (Multi-Exchange Failover)...")
        
        # 启动后台数据引擎异步守护 (会自动执行 connect 级联查找)
        asyncio.create_task(self.data_manager.run_forever())
        
        # 等待 WS 底层引擎 connect() 顺利确立后拉取历史
        await asyncio.sleep(5)
        if self.data_manager.exchange_id:
            self.history_cache = await self.data_manager.fetch_recent_ohlcv(limit=150)
        
        while True:
            # 高频轮询内存总线
            await asyncio.sleep(0.1)
            
            while self.data_manager.memory_bus:
                packet = self.data_manager.memory_bus.popleft()
                
                # 获取真实盘口深度
                ob = {
                    'bids': self.data_manager.orderbook.get('bids', [])[:10],
                    'asks': self.data_manager.orderbook.get('asks', [])[:10]
                }
                
                # 获取最新真实主动成交流
                tr = list(self.data_manager.trades)[-20:]
                
                payload = {
                    "type": "ohlcv_tick",
                    "timestamp": packet['ohlcv']['timestamp_ms'] / 1000.0,
                    "symbol": self.data_manager.symbol,
                    "data": packet['ohlcv'],
                    "orderbook": ob,
                    "trades": tr
                }
                
                # Pub/Sub 广播
                await self.redis_client.publish("nexus:streams:raw_data", json.dumps(payload))
                logger.debug("➡️ [Ingestion -> Redis] 发送了真实行情快照。")

    async def _subscribe_brain_node(self):
        """
        **Node 2 [策略层]**: AnalysisBrain
        监听 "nexus:streams:raw_data" 频道，
        解包后送入分析引擎做向量计算，产生带确信度的信号，再度打入 Redis。
        """
        logger.info("🧠 [Node Brain] 正在挂载分析大脑订阅...")
        pubsub = self.redis_client.pubsub()
        await pubsub.subscribe("nexus:streams:raw_data")
        
        async for message in pubsub.listen():
            if message["type"] == "message":
                payload = json.loads(message["data"])
                
                # 网络延迟监控抛点
                latency_ms = (time.time() - payload["timestamp"]) * 1000
                if latency_ms > 10.0:
                    logger.warning(f"⚠️ [Latency Alert] 从 Ingestion 到 Brain 耗时 {latency_ms:.2f}ms。")
                
                # 注入大脑计算 ...
                # 将 Ingestion 传来的真实/模拟数据送入 Quant Brain
                self.risk_guard.update_heartbeat()
                
                current_price = payload["data"]["close"]
                ob = payload.get("orderbook", {})
                tr = payload.get("trades", [])
                
                # 计算得出包含数学推导解释的多因子评分
                try:
                    signal_score, explanation, rationale = self.analysis_brain.generate_composite_score(
                        ohlcv=payload["data"],
                        orderbook=ob,
                        trades=tr
                    )
                except Exception as e:
                    logger.error(f"Brain execution failed: {e}")
                    signal_score, explanation, rationale = 0.0, "Brain computation error.", ""
                
                decision_payload = {
                    "type": "tick", # 新增让前端知道这是增量 tick
                    "signal_score": signal_score,
                    "current_price": current_price,
                    "orderbook": ob,
                    "explanation": explanation,
                    "rationale": rationale,
                    "timestamp": time.time(),
                    # 新增 K线形状支持
                    "ohlcv": payload["data"] 
                }
                
                await self.redis_client.publish("nexus:streams:signals", json.dumps(decision_payload))

    async def _subscribe_executor_node(self):
        """
        **Node 3 [执行层]**: TradeExecutor
        接收大脑发射的弹药，经过风控关卡后执行扣扳机。
        """
        logger.info("⚡ [Node Execution] 正在挂载执行器与风控阀门订阅...")
        pubsub = self.redis_client.pubsub()
        await pubsub.subscribe("nexus:streams:signals")
        
        async for message in pubsub.listen():
            if message["type"] == "message":
                decision = json.loads(message["data"])
                
                # 直接丢入底层执行器，包含绝对的一票否决拦截网
                try:
                    await self.executor.execute_trade(
                        signal_score=decision['signal_score'],
                        current_price=decision['current_price'],
                        orderbook=decision['orderbook'],
                        explanation=decision['explanation'],
                        rationale=decision.get('rationale', '')
                    )
                except Exception as e:
                    logger.error(f"❌ [Execution Failed] 致命执行报错: {e}")
                    self.telegram_alert(f"URGENT: Executor failed to route order! {e}")

    def telegram_alert(self, msg: str):
        """异常告警 (Telegram Bot 兜底)"""
        # 实盘中请求 api.telegram.org/bot<TOKEN>/sendMessage
        logger.critical(f"📱 [TELEGRAM PUSH] => {msg}")

    async def _websocket_server(self, websocket):
        """
        **Node 4 [Websocket Gateway]**: Push to Next.js
        将信号打向前端的 3D 终端，彻底消除前后端鸿沟。并接收前端面板参数。
        """
        client_id = f"frontend_{time.time()}"
        logger.info(f"🌐 [WebSocket] Client {client_id} connected.")
        
        # 启动一个后台监听任务，响应前台 ControlPanel 的实时调参
        async def listen_for_config():
            try:
                async for message in websocket:
                    try:
                        data = json.loads(message)
                        if data.get("type") == "config_update":
                            payload = data.get("payload", {})
                            logger.info(f"⚙️ [Control Config] 拦截到实时调参: {payload}")
                            
                            # 动态改写 Brain 参数
                            if "oibWeight" in payload:
                                self.analysis_brain.weights["OIB"] = payload["oibWeight"]
                            if "emaWeight" in payload:
                                self.analysis_brain.weights["EMA_Cross"] = payload["emaWeight"]
                            if "leverage" in payload:
                                self.executor.simulated_order_margin = payload["leverage"] * 1000
                                
                        elif data.get("type") == "run_backtest":
                            logger.info("⚙️ [Control Config] 收到前端模拟指令, 启动光速回测引擎...")
                            
                            def run_bt():
                                from research.backtester import VectorizedBacktester
                                bt = VectorizedBacktester()
                                bt.load_mock_data(size=1_000_000)
                                bt.run_strategy(fast_window=20, slow_window=60)
                                return bt.portfolio.stats()

                            try:
                                stats = await asyncio.to_thread(run_bt)
                                result_payload = {
                                    "net_profit": f"{stats.get('Total Return [%]', 0):.2f}",
                                    "win_rate": f"{stats.get('Win Rate [%]', 0):.2f}",
                                    "mdd": f"{stats.get('Max Drawdown [%]', 0):.2f}",
                                    "sharpe": f"{stats.get('Sharpe Ratio', 0):.2f}",
                                    "total_trades": int(stats.get('Total Trades', 0)),
                                    "profit_factor": f"{stats.get('Profit Factor', 0):.2f}"
                                }
                                await websocket.send(json.dumps({
                                    "type": "backtest_result",
                                    "payload": result_payload
                                }))
                                logger.info(f"✅ [Control Config] 回测计算完成，已发送 Tearsheet.")
                            except Exception as e:
                                logger.error(f"❌ [Backtest Error] 执行回测失败: {e}")
                    except Exception as e:
                        logger.error(f"WebSocket parsing error: {e}")
            except websockets.ConnectionClosed:
                pass
                
        # 挂载 Config 监听协程，不阻塞当前数据推送流
        asyncio.create_task(listen_for_config())

        pubsub = self.redis_client.pubsub()
        await pubsub.subscribe("nexus:streams:signals")
        
        # 1. 向刚连上来的客户端立刻推送积攒的真实历史 K 线，冲刷掉随机走势
        if self.history_cache:
            history_payload = {
                "type": "history",
                "data": self.history_cache
            }
            try:
                await websocket.send(json.dumps(history_payload))
                logger.info(f"📜 [WebSocket] Send {len(self.history_cache)} historical candles to Frontend.")
            except:
                pass
                
        # 2. 持续倾泻实时信号 tick
        try:
            async for message in pubsub.listen():
                if message["type"] == "message":
                    await websocket.send(message["data"])
        except websockets.exceptions.ConnectionClosed:
            logger.info("📡 [WebSocket] Frontend client disconnected.")
            pass
            
    async def _start_ws(self):
        logger.info("🌐 [Node View] 启动可视舱数据泵 (WebSocket -> ws://0.0.0.0:8765) ...")
        async with websockets.serve(self._websocket_server, "0.0.0.0", 8765):
            await asyncio.Future()  # 永不退出

    async def ignite(self):
        """
        # 🚀 点火主程序
        利用 asyncio.TaskGroup (Python 3.11 引入的现代并发控制原语)。
        如果内部任何一个 Node (摄取、大脑、执行) 崩溃退出，
        TaskGroup 会原子级地取消其他健康的 Node，确保系统同生共死 (Fail-fast)，绝不瘸腿运行。
        """
        logger.info("="*50)
        logger.info("🚀 [SYSTEM BOOT] Nexus-BTC High-Frequency Engine Initiating...")
        logger.info(f"➤ Redis Bus: {self.redis_url}")
        logger.info("="*50)
        
        try:
            # 兼容老版本 Python 3.10 我们也可以用 gather，如果是 3.11 及以上官方推荐 TaskGroup
            if hasattr(asyncio, 'TaskGroup'):
                async with asyncio.TaskGroup() as tg:
                    tg.create_task(self._publish_data_node())
                    tg.create_task(self._subscribe_brain_node())
                    tg.create_task(self._subscribe_executor_node())
                    tg.create_task(self._start_ws())
            else:
                await asyncio.gather(
                    self._publish_data_node(),
                    self._subscribe_brain_node(),
                    self._subscribe_executor_node(),
                    self._start_ws()
                )
        except Exception as e:
            logger.critical(f"💥 [SYSTEM HALTED] Engine crashed heavily: {e}")
            self.telegram_alert(f"FATAL SYSTEM CRASH: {e}")
        finally:
            await self.redis_client.aclose()


if __name__ == "__main__":
    # Windows 平台建议设定正确的事件循环策略
    import sys
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        
    orchestrator = NexusOrchestrator()
    try:
        asyncio.run(orchestrator.ignite())
    except KeyboardInterrupt:
        logger.info("🛑 [MANUAL SHUTDOWN] Received Ctrl+C, halting engines safely...")
