import asyncio
import time
import logging
from collections import deque
import ccxt.pro as ccxt
try:
    from backend.core.data_sanitizer import DataSanitizer
except ImportError:
    from core.data_sanitizer import DataSanitizer

# ================= 极速日志配置 =================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("DataStream")

class DataStreamManager:
    def __init__(self, exchanges: list = None, symbol: str = 'BTC/USDT', market_type: str = 'spot'):
        """
        初始化 3 秒级实时数据引擎，加入多极灾备(Failover)
        :param exchanges: 备选交易所列表，按优先级排序
        :param symbol: 交易对 (CCXT 统一格式)
        :param market_type: 市场类型 ('spot' 或 'swap')
        """
        if exchanges is None:
            exchanges = ['bitget', 'okx', 'kraken', 'bybit', 'binance']
            
        self.exchanges_list = exchanges
        self.symbol = symbol
        self.market_type = market_type
        self.exchange = None
        self.exchange_id = None
        
        # 2. 内存热交换区 (Memory Stores)
        self.orderbook = {'bids': [], 'asks': []}
        self.ticker = {}
        # 资金流向计算池和爆仓队列
        self.trades = deque(maxlen=5000)        
        self.liquidations = deque(maxlen=1000)  
        
        # 3. 3 秒周期聚合内部状态
        self.aggregation_interval = 3
        self.current_kline_start = time.time()
        self.current_period_trades = []
        
        # 4. 模拟发往 Redis / 下游策略引擎的内存总线
        self.memory_bus = deque(maxlen=100)
        
        self.sanitizer = DataSanitizer(max_price_jump_pct=0.10)
        
        self._running = False

    async def connect(self):
        """挂载前的环境检查，支持灾备轮询 (Failover)"""
        for ex_id in self.exchanges_list:
            try:
                logger.info(f"🔄 尝试挂载首选交易所 [{ex_id}]...")
                exchange_class = getattr(ccxt, ex_id)
                self.exchange = exchange_class({
                    'enableRateLimit': True,
                    'options': {
                        'defaultType': self.market_type,
                    }
                })
                # Check if it connects
                await self.exchange.load_markets()
                self.exchange_id = ex_id
                logger.info(f"✅ [{self.exchange_id}] 市场加载成功, 准备订阅 {self.symbol}")
                return
            except Exception as e:
                logger.warning(f"❌ 挂载 [{ex_id}] 失败: {e}，尝试下一个备选极点...")
                if self.exchange:
                    await self.exchange.close()
                    
        raise RuntimeError("🚨 灾难性错误：所有配置的交易所节点均无法建立连线或被地区墙阻隔。")

    async def fetch_recent_ohlcv(self, limit: int = 150) -> list:
        """
        通过 REST API 拉取近期 1 分钟历史 K 线数据，用于初次启动时向前端画布预填入真实形状。
        """
        try:
            # 采用 1 分钟线，凑齐前 150 根作为展示底图
            ohlcv_data = await self.exchange.fetch_ohlcv(self.symbol, timeframe='1m', limit=limit)
            formatted_history = []
            for kline in ohlcv_data:
                # [timestamp, open, high, low, close, volume]
                formatted_history.append({
                    'time': int(kline[0] / 1000),  # 前端 Lightweight Charts 需求 Unix 秒级时间戳
                    'open': kline[1],
                    'high': kline[2],
                    'low': kline[3],
                    'close': kline[4]
                })
            logger.info(f"📜 成功获取并格式化最新的 {len(formatted_history)} 根 {self.exchange_id} 历史真实 K 线。")
            return formatted_history
        except Exception as e:
            logger.error(f"历史 K 线种子数据获取失败: {e}")
            return []

    async def close(self):
        """接收系统中断信号优雅关闭"""
        self._running = False
        await self.exchange.close()
        logger.info("数据总线已安全关闭。")

    # ================= 核心 WebSocket 多维订阅 =================

    async def _watch_ticker(self):
        """全量 Ticker (含最新价与 24h 成交金额)"""
        backoff = 1
        while self._running:
            try:
                self.ticker = await self.exchange.watch_ticker(self.symbol)
                backoff = 1  # 成功后重置退避时间
            except (ccxt.NetworkError, ccxt.ExchangeError, Exception) as e:
                logger.error(f"Ticker 异常: {e}，将在 {backoff}s 后重试...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

    async def _watch_order_book(self):
        """L2 订单簿快照 (内部 CCXT Pro 已实现增量维护 Incremental Updates)"""
        backoff = 1
        while self._running:
            try:
                # CCXT Pro 的 watch_order_book 底层维护了一棵完整的增量树，
                # 每次 await 只在本地内存树发生变动（收到增量 delta）时才返回，绝非全量拉取。
                ob = await self.exchange.watch_order_book(self.symbol, limit=20)
                self.orderbook['bids'] = ob.get('bids', [])[:20]
                self.orderbook['asks'] = ob.get('asks', [])[:20]
                backoff = 1
            except (ccxt.NetworkError, ccxt.ExchangeError, Exception) as e:
                logger.error(f"Orderbook 维护异常: {e}，退避 {backoff}s...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

    async def _watch_trades(self):
        """实时逐笔成交 (Tick级别事件驱动)"""
        backoff = 1
        while self._running:
            try:
                trades = await self.exchange.watch_trades(self.symbol)
                for trade in trades:
                    self.trades.append(trade)
                    # 用于计算 3秒级 OHLCV 和 多空比
                    self.current_period_trades.append(trade)
                backoff = 1
            except (ccxt.NetworkError, ccxt.ExchangeError, Exception) as e:
                logger.error(f"Trades 断线: {e}，退避 {backoff}s...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

    async def _watch_liquidations(self):
        """订阅全网爆仓与强平 (部分交易所的 CCXT Pro 支持)"""
        while self._running:
            try:
                # 若 ccxt.pro 此接口未在此交易所完全实现，我们可以兼容绕过或回退
                if self.exchange.has.get('watchLiquidations'):
                    liquidations = await self.exchange.watch_liquidations(self.symbol)
                    for liq in liquidations:
                        self.liquidations.append(liq)
                        logger.warning(f"💥 爆仓预警: {liq['side']} {liq['amount']} (Price: {liq['price']})")
                else:
                    await asyncio.sleep(5) 
            except Exception as e:
                # 静默处理不支持的高级特性
                await asyncio.sleep(5)

    # ================= 高频衍生指标计算 =================

    def _calc_impact_cost(self, order_size_usd=100000) -> float:
        """
        计算订单流冲击成本 (Impact Cost, 默认模拟 10万美元市价吃单)
        单位: bp (万分之一)
        """
        asks = self.orderbook.get('asks', [])
        if not asks or not self.ticker:
            return 0.0
            
        best_ask = asks[0][0]
        remaining_qty = order_size_usd / best_ask
        total_cost = 0.0
        
        for ask in asks:
            price, amount = ask[0], ask[1]
            if remaining_qty <= 0:
                break
            take_qty = min(remaining_qty, amount)
            total_cost += take_qty * price
            remaining_qty -= take_qty
            
        if remaining_qty > 0:
            return float('inf') # 第一层级深度不足 20 档无法完全吃掉
            
        avg_price = total_cost / (order_size_usd / best_ask)
        slippage_bp = (avg_price - best_ask) / best_ask * 10000
        return slippage_bp

    def _calc_ls_ratio(self) -> float:
        """
        计算实时主买与主卖的资金力量比例 (LS Ratio)
        """
        if not self.current_period_trades:
            return 1.0 # 无成交默认为均衡
            
        buy_vol = sum(t['amount'] for t in self.current_period_trades if t['side'] == 'buy')
        sell_vol = sum(t['amount'] for t in self.current_period_trades if t['side'] == 'sell')
        
        if sell_vol == 0:
            return 999.0
        return buy_vol / sell_vol

    # ================= 极速引擎节拍器 (3s Loop) =================

    async def _aggregate_3s_loop(self):
        """按照 3 秒固定频率生成聚合包，并输出分析"""
        while self._running:
            now = time.time()
            elapsed = now - self.current_kline_start
            
            # 严格控制 3秒 节拍
            if elapsed < self.aggregation_interval:
                await asyncio.sleep(self.aggregation_interval - elapsed)
                continue
                
            # >>>> 数据快照与池清空 (内存计算)
            trades_snapshot = self.current_period_trades[:]
            self.current_period_trades.clear()
            self.current_kline_start = time.time()
            
            # >>>> OHLVC 合成
            if trades_snapshot:
                prices = [t['price'] for t in trades_snapshot]
                volumes = [t['amount'] for t in trades_snapshot]
                open_p, high_p, low_p, close_p = prices[0], max(prices), min(prices), prices[-1]
                vol_sum = sum(volumes)
                ticks_count = len(trades_snapshot)
            else:
                last_price = self.ticker.get('last', 0.0)
                open_p = high_p = low_p = close_p = last_price
                vol_sum, ticks_count = 0.0, 0

            ohlcv = {
                'timestamp_ms': int(now * 1000),
                'open': open_p, 'high': high_p, 'low': low_p, 'close': close_p,
                'volume': vol_sum, 'ticks': ticks_count
            }
            
            # >>>> 经清洗网关拦截和修复异常跳空/NaN
            ohlcv = self.sanitizer.sanitize_kline(ohlcv)

            # >>>> 指标计算
            impact_bp = self._calc_impact_cost(100000)
            ls_ratio = self._calc_ls_ratio()
            
            # >>>> 推送至下游 (模拟 Redis 队列/内存总线)
            data_packet = {
                'ohlcv': ohlcv,
                'impact_cost_100k_bp': round(impact_bp, 2),
                'ls_ratio': round(ls_ratio, 3)
            }
            self.memory_bus.append(data_packet)
            
            # 终端可视化输出：满足实盘监控要求
            logger.info(
                f"[3s引擎] Close: {close_p:<8} | "
                f"Tick/3s: {ticks_count:<4} | "
                f"Taker LS Ratio: {ls_ratio:>5.2f} | "
                f"100kU Impact Cost: {impact_bp:>5.2f} bp"
            )

    # ================= 启动总线 =================

    async def run_forever(self):
        """核心路由：并发拓扑网挂载"""
        self._running = True
        await self.connect()
        
        # 将各路高频订阅抛入事件循环，且互不阻塞
        tasks = [
            asyncio.create_task(self._watch_ticker()),
            asyncio.create_task(self._watch_order_book()),
            asyncio.create_task(self._watch_trades()),
            asyncio.create_task(self._watch_liquidations()),
            asyncio.create_task(self._aggregate_3s_loop())
        ]
        
        try:
            # 类似 Kubernetes 监控守护
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            logger.info("捕获退出信号，解散拓扑网...")
        except BaseException as e:
            logger.error(f"引擎发生未捕获致命异常: {e}", exc_info=True)
        finally:
            await self.close()

if __name__ == "__main__":
    # 配置 uvloop 将 Python 异步效率极大提高（贴近 Go/Nodejs）
    try:
        import uvloop
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        logger.info("uvloop 极速事件循环引擎已激活。")
    except ImportError:
        logger.warning("未检测到 uvloop，回退至原生 asyncio。可 pip install uvloop。")

    # 默认挂载多极灾备引擎
    engine = DataStreamManager(exchanges=['bitget', 'kraken', 'okx', 'binance', 'bybit'], symbol='BTC/USDT', market_type='spot')
    
    try:
        asyncio.run(engine.run_forever())
    except KeyboardInterrupt:
        logger.info("量化终端安全退出。")
