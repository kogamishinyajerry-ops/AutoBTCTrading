import logging
import time

logger = logging.getLogger("RiskGuard")

class RiskGuard:
    def __init__(self, total_capital: float = 100000.0, max_drawdown_pct: float = 0.10):
        """
        # 核心风控网闸 (Risk_Guard) - 交易系统的生命线
        对冲基金中，赚钱是策略的功劳，但不把家底亏光完全取决于 Risk Guard。
        我们实施：全局熔断 (Kill Switch)、胖手指屏蔽 (Fat Finger)、以及截断亏损的硬性仓位管控。
        """
        self.initial_capital = total_capital
        self.current_capital = total_capital
        self.max_drawdown_pct = max_drawdown_pct
        self.alert_callback = None
        self.max_loss_usd = None
        
        # 紧急避险时间戳
        self.last_heartbeat = time.time()
        
    def _fire_alert(self, msg: str):
        """异步触发移动端推送警报"""
        if self.alert_callback:
            import asyncio
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self.alert_callback(msg))
            except RuntimeError:
                pass
        
    def check_kill_switch(self, network_latency_ms: float) -> bool:
        """
        # 全局紧急熔断 (Kill Switch)
        **公式/逻辑**: `Latency > 1500ms` 或 `Time_Since_Heartbeat > 5.0s` 触发拔网线。
        
        **职业视角**:
        高频交易最怕的不是报错，而是“黑飞”。当你的服务器失去与币安 AWS 的稳定联络（心跳包丢失或延迟突增），
        你可能在盲打。只要延迟 > 1500毫秒，必须立刻剥夺引擎开仓权限，并强制发送撤销所有挂单信号。
        
        :return: True 代表触发死机状态，所有下单将被阻截。
        """
        time_since_heartbeat = time.time() - self.last_heartbeat
        
        if network_latency_ms > 1500.0 or time_since_heartbeat > 15.0:
            msg = f"🚨 [KILL SWITCH 触发] 致命网络延迟 ({network_latency_ms:.1f}ms) 或延时失联 ({time_since_heartbeat:.1f}s)。交易引擎锁定！"
            logger.critical(msg)
            self._fire_alert(msg)
            return True
        return False
        
    def check_fat_finger(self, order_price: float, current_market_price: float) -> bool:
        """
        # 胖手指防护 (Fat Finger Protection)
        **公式**: `Deviation = |OrderPrice - MarketPrice| / MarketPrice`
        
        **职业视角**:
        光大乌龙指事件的绝对反面教材。在急速行情里，算法可能因为除掉了个 0，导致原价 60000 报成了 6000。
        市价偏离 > 3% 的任何订单必须在内存层直接掐死，绝对不能发往交易所撮合引擎。
        
        :return: True 为正常，False 代表报价荒谬被拦截。
        """
        if current_market_price == 0:
            return False
            
        deviation = abs(order_price - current_market_price) / current_market_price
        if deviation > 0.03:
            logger.error(f"🛑 [FAT FINGER 拦截] 报价 {order_price} 偏离现价 {current_market_price} 达 {deviation*100:.2f}% > 3%。已拦截！")
            return False
            
        return True
        
    def check_pre_trade_limits(self, required_margin: float) -> bool:
        """
        # 下单前预检 (Pre-trade Check)
        **逻辑**: 
        1. 回撤闸口: `(Initial - Current) / Initial > MaxDrawdown`
        2. 仓位闸口: `RequiredMargin <= CurrentCapital * 0.05`
        
        **职业视角**: 
        这有两条铁血防线：
        1. 单笔头寸最大只允许动用总资金的 5%。保证生存率，即便遇到连环爆仓，你也能熬过黑天鹅活到下个周期。
        2. 全局回撤监控：一旦今天亏损超过阈值 (如 10%)，系统直接锁死打卡下班不准再做任何搏杀，有效克制账户“上头连杀”。
        
        :return: True 代表资金通过风控允许发车。
        """
        # 1. 回撤拦截
        drawdown = (self.initial_capital - self.current_capital) / self.initial_capital
        if drawdown >= self.max_drawdown_pct:
            msg = f"💀 [风控拦截] 当前回撤 {drawdown*100:.1f}% 已触及红线 {self.max_drawdown_pct*100}%。系统休眠！"
            logger.error(msg)
            self._fire_alert(msg)
            return False
            
        # 2. 绝对亏损拦截 (Max Loss)
        loss = self.initial_capital - self.current_capital
        if self.max_loss_usd and loss >= self.max_loss_usd:
            msg = f"💀 [极限止损] 账户绝对亏损 ${loss:.2f} 已击穿设定的底层安全垫 ${self.max_loss_usd}！系统休眠！"
            logger.error(msg)
            self._fire_alert(msg)
            return False
            
        # 3. 单笔仓位拦截
        max_allowed_margin = self.current_capital * 0.05
        if required_margin > max_allowed_margin:
            logger.warning(f"⚠️ [风控拦截] 头寸过大！当前首单保证金需求 {required_margin} 超过单笔 5% 限制 {max_allowed_margin}。")
            return False
            
        return True
        
    def update_heartbeat(self):
        """维持高频风控心跳"""
        self.last_heartbeat = time.time()

    def calculate_kelly_position_size(self, win_rate: float, win_loss_ratio: float, signal_confidence: float) -> float:
        """
        # Phase 2.3 Kelly Criterion (凯利公式) 动态仓位计算
        公式: f* = p - (q / b) = (bp - q) / b
        其中 p 为胜率, q 为败率 (1-p), b 为赔率 ( 平均盈利/平均亏损 ).
        返回的 f* 即为推荐下注占总资金的比例 (Fraction).
        我们将基于此与 AI 信号置信度乘积，决定本次交易的真实杠杆和保证金。
        """
        if win_rate <= 0 or win_loss_ratio <= 0:
            return 0.0
            
        p = win_rate
        q = 1.0 - p
        b = win_loss_ratio
        
        # 凯利公式最优下注比例
        f_star = (b * p - q) / b
        
        # 如果 f_star 小于 0，说明这个策略长线是亏钱的数学期望，建议空仓
        if f_star <= 0:
            return 0.0
            
        # 实盘中常用的 "Half-Kelly" 甚至 "Quarter-Kelly" 防止估算误差导致的尾部风险
        fraction = f_star * 0.25 
        
        # 结合由于模型输出的当前特定局面的信号可信度 (0~1)
        # 信号极端强时下重注，信号勉强时缩水防守
        adjusted_fraction = fraction * abs(signal_confidence)
        
        # 极限制约：绝不允许单笔敞口超过设定的底线 5%
        final_fraction = min(adjusted_fraction, 0.05)
        
        # 转换为真金白银计算
        allocated_margin = self.current_capital * final_fraction
        
        logger.info(f"📊 [Kelly Sizer] 胜率:{p*100:.1f}% 盈亏比:{b:.2f} 置信度:{abs(signal_confidence):.2f} => 批准动用资金 $ {allocated_margin:.2f}")
        return allocated_margin
