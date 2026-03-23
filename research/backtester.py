import logging
import pandas as pd
import numpy as np
import vectorbt as vbt
import warnings

# 过滤因未来 pandas 版本引发的警告
warnings.filterwarnings("ignore", category=FutureWarning)
logger = logging.getLogger("VectorizedBacktester")

class VectorizedBacktester:
    def __init__(self, data_path: str = None):
        """
        # Vectorized Backtester (极速回测器)
        传统的 Python `for` 循环回测在 1分钟 K线可能跑得动，
        但在 3秒级 Tick 切片下，1 年有超过 `1年 * 365天 * 24时 * 3600秒 / 3秒 = 10,512,000` 条数据。
        用 for 循环跑 1 千万条记录将耗时数小时。
        我们必须使用 Pandas / VectorBT 的纯底层的 C 代码矩阵广播运算 (Vectorization)，将测试缩短至秒级。
        """
        self.data_path = data_path
        self.df = None
        self.portfolio = None
        
        # 定义实盘强相关的惩罚系数 (Penalty)
        self.taker_fee = 0.0004   # 0.04% 币安市价吃单费率
        self.maker_fee = 0.0002   # 0.02% 限价做市费率
        self.slippage  = 0.0001   # 万分之一的冲击滑点 (Slippage)
        
    def load_mock_data(self, size: int = 1_000_000):
        """
        加载 3 秒级数据。如果没有真实 CSV，直接生成带有趋势漂移的千万级随机游走序列
        时间复杂度 O(N) numpy vector 生成
        """
        logger.info(f"💾 [Booting] 正在内存中生成 {size} 条 3秒级 HFT 测试数据...")
        
        # 建立时间索引 (每 3 秒一次)
        timestamps = pd.date_range("2025-01-01", periods=size, freq="3s")
        
        # 生成随机价格游走 (Cumsum)
        rets = np.random.normal(0, 0.0005, size)
        prices = 60000 * np.exp(np.cumsum(rets)) 
        
        # 伪造 OHLCV
        self.df = pd.DataFrame({
            'open': prices * (1 + np.random.normal(0, 0.0001, size)),
            'high': prices * (1 + abs(np.random.normal(0, 0.0002, size))),
            'low': prices * (1 - abs(np.random.normal(0, 0.0002, size))),
            'close': prices,
            'volume': np.random.lognormal(0, 1, size)
        }, index=timestamps)
        
        logger.info("✔️ [Booting] 千万级 HFT 矩阵构建完毕！")

    def run_strategy(self, df=None, fast_window=20, slow_window=60, rsi_window=14, rsi_overbought=70, rsi_oversold=30, strategy_type='ema_cross', **kwargs):
        """
        # 投研级向量化运算核心层
        要求将我们在 AnalysisBrain 中写的 EMA 交叉 和 RSI 指标用 VectorBT 完全矩阵化。
        1. 首先计算全量指标数组。
        2. 取交集产生信号 bool 矩阵。
        3. 调用 vbt.Portfolio.from_signals 进行撮合评估。
        """
        if df is None:
            if self.df is None:
                self.load_mock_data(1_000_000)
            df = self.df
            
        close = df['close']
        
        logger.info(f"⚡ [Brain] 正在计算千万级 HFT 矩阵动能信号 ({strategy_type})...")
        
        if strategy_type == 'ema_cross':
            fast_ema = close.ewm(span=fast_window, adjust=False).mean()
            slow_ema = close.ewm(span=slow_window, adjust=False).mean()
            ema_entries = fast_ema.vbt.crossed_above(slow_ema)
            ema_exits = fast_ema.vbt.crossed_below(slow_ema)
            rsi = vbt.RSI.run(close, window=rsi_window)
            rsi_safe_to_enter = rsi.rsi < rsi_overbought 
            entries = (ema_entries & rsi_safe_to_enter).shift(1).fillna(False)
            exits = ema_exits.shift(1).fillna(False)
            
        elif strategy_type == 'macd':
            # vectorBT includes MACD natively
            macd = vbt.MACD.run(close, fast_window=fast_window, slow_window=slow_window, signal_window=kwargs.get('signal_window', 9))
            macd_entries = macd.macd.vbt.crossed_above(macd.signal)
            macd_exits = macd.macd.vbt.crossed_below(macd.signal)
            entries = macd_entries.shift(1).fillna(False)
            exits = macd_exits.shift(1).fillna(False)
            
        elif strategy_type == 'bollinger_reversion':
            bb = vbt.BBANDS.run(close, window=fast_window, alpha=kwargs.get('bb_alpha', 2.0))
            # 均值回归：跌破下轨买入，反弹到中轨或者上轨卖出
            bb_entries = close.vbt.crossed_below(bb.lower)
            bb_exits = close.vbt.crossed_above(bb.middle)
            entries = bb_entries.shift(1).fillna(False)
            exits = bb_exits.shift(1).fillna(False)
            
        elif strategy_type == 'vwap_reversion':
            volume = df['volume'].replace(0, np.nan).ffill().fillna(1.0)
            rolling_pv = (close * volume).rolling(fast_window).sum()
            rolling_vol = volume.rolling(fast_window).sum().replace(0, np.nan)
            rolling_vwap = (rolling_pv / rolling_vol).ffill()
            vwap_gap = (close / rolling_vwap) - 1.0
            threshold = kwargs.get('vwap_threshold', 0.002)
            entries = (vwap_gap < -threshold).shift(1).fillna(False)
            exits = (close.vbt.crossed_above(rolling_vwap) | (vwap_gap > threshold * 0.5)).shift(1).fillna(False)

        elif strategy_type == 'donchian_breakout':
            breakout_window = kwargs.get('breakout_window', slow_window)
            exit_window = kwargs.get('exit_window', fast_window)
            upper_band = df['high'].rolling(breakout_window).max().shift(1)
            lower_band = df['low'].rolling(exit_window).min().shift(1)
            entries = (close > upper_band).fillna(False)
            exits = (close < lower_band).fillna(False)

        else:
            raise ValueError(f"Unknown strategy type: {strategy_type}")
        
        logger.info("⚖️ [Simulator] 进入 Event-Driven 仿真撮合阶段，计入手续费和网络滑点...")
        # 考虑到不同窗口下 OOS 拼装的需要，这里返回构建好的 Portfolio
        portfolio = vbt.Portfolio.from_signals(
            df['close'],
            price=df['open'],   # 严禁使用 close 撮合，必须用下一秒的 open
            entries=entries, 
            exits=exits, 
            init_cash=100000.0,      # 本金 10w U
            fees=self.taker_fee,     # 吃单手续费 0.04%
            slippage=self.slippage,  # 3秒级网络造成的冲击滑点 0.01%
            freq='3s'                # 设定夏普计算的时间基准为 3s
        )
        self.portfolio = portfolio
        return portfolio

    def run_walk_forward(self, train_days: int = 14, test_days: int = 3, **kwargs):
        """
        # Walk-Forward OOS (前向滚动样本外) 验证引擎
        打破由于全样本回测带来的“未来函数/拟合幻觉”。
        方式：用前面 `train_days` 的数据寻找规律（为了简便，此函数目前只做切片验证，未来可结合自动优化器），
        然后将相同的参数推导至 `test_days` 的**从未见过**的样本外数据中进行撮合。
        如果参数在 IS (训练集) 表现极好，而在 OOS (测试集) 极差，说明严重过拟合。
        """
        if self.df is None:
            self.load_mock_data(1_000_000) # 约 34 天
        
        logger.info(f"🚂 [Walk-Forward] 启动滚动回测验证... 训练窗口: {train_days}天 | 测试验证窗口: {test_days}天")
        
        df_index = self.df.index
        total_days = (df_index[-1] - df_index[0]).days
        
        if total_days < train_days + test_days:
            logger.warning(f"数据量不足 {train_days + test_days} 天，无法进行滚动窗口拆分。")
            return
            
        start_date = df_index[0]
        step = 0
        oos_portfolios = []
        
        while True:
            train_start = start_date + pd.Timedelta(days=step * test_days)
            train_end = train_start + pd.Timedelta(days=train_days)
            test_end = train_end + pd.Timedelta(days=test_days)
            
            if test_end > df_index[-1]:
                break
                
            # 切片 IS 和 OOS
            train_df = self.df[(self.df.index >= train_start) & (self.df.index < train_end)]
            test_df = self.df[(self.df.index >= train_end) & (self.df.index < test_end)]
            
            if len(test_df) == 0:
                break
                
            logger.info(f"   ▶️ 窗口 {step+1}: Train [{train_start.strftime('%m-%d')} ~ {train_end.strftime('%m-%d')}] | Test [{train_end.strftime('%m-%d')} ~ {test_end.strftime('%m-%d')}]")
            
            # TODO: 真正极客做法应该在 Train 上跑参数网格搜索(Grid Search)，然后把 Best Params 放到 Test 上跑
            # 目前暂时用通用参数在 Test 上跑，验证策略在不同市场制度下的鲁棒性衰减
            oos_pf = self.run_strategy(df=test_df, **kwargs)
            oos_portfolios.append((test_df, oos_pf))
            
            step += 1

        if not oos_portfolios:
            return

        logger.info("\n" + "="*50)
        logger.info(f"🏆 [Walk-Forward OOS] 样本外严格检验最终财报")
        logger.info("="*50)
        
        total_trades = sum(pf.stats().get('Total Trades', 0) for _, pf in oos_portfolios)
        avg_win_rate = np.mean([pf.stats().get('Win Rate [%]', 0.0) for _, pf in oos_portfolios if not pd.isna(pf.stats().get('Win Rate [%]'))])
        avg_sharpe = np.mean([pf.stats().get('Sharpe Ratio', 0.0) for _, pf in oos_portfolios if not pd.isna(pf.stats().get('Sharpe Ratio'))])
        
        logger.info(f"➤ OOS 独立验证折叠数 (Folds): {step} 阶段")
        logger.info(f"➤ OOS 样本外总交易笔数:      {total_trades} 笔")
        logger.info(f"➤ OOS 平均胜率防线衰减预期:  {avg_win_rate:.2f} %")
        logger.info(f"➤ OOS 平均真实夏普率 (SR):   {avg_sharpe:.2f}")
        
        if avg_sharpe > 1.2:
            logger.info("✅ 判定: 策略在未知数据上具有极强鲁棒性，允许进入下一阶段！")
        else:
            logger.warning("❌ 判定: OOS 样本外衰减过大或不赚钱，说明参数全样本过拟合。需回炉重造！")
        logger.info("="*50)

    def print_tearsheet(self):
        """
        # 职业级投研分析财报 (Tearsheet)
        输出华尔街量化基金衡量策略生死的五大核心指标。
        """
        if self.portfolio is None:
            return
            
        stats = self.portfolio.stats()
        
        logger.info("\n" + "="*50)
        logger.info("🏆 [Nexus-BTC] Vectorized Backtest Tearsheet (极速回测研报)")
        logger.info("="*50)
        
        # 1. 核心盈亏比 (赢钱时的平均盈利 / 输钱时的平均亏损)
        profit_factor = stats.get('Profit Factor', 0.0)
        win_rate = stats.get('Win Rate [%]', 0.0)
        
        # 2. 夏普与回撤
        sharpe = stats.get('Sharpe Ratio', 0.0)
        mdd = stats.get('Max Drawdown [%]', 0.0)
        
        # 3. 总体收益
        net_profit = stats.get('Total Return [%]', 0.0)
        total_trades = stats.get('Total Trades', 0)
        
        logger.info(f"➤ 总交易笔数 (Trades):   {total_trades} 笔 (高频)")
        logger.info(f"➤ 净收益率 (Net Return): {net_profit:+.2f} % (含手续费与滑点扣损)")
        logger.info(f"➤ 胜率 (Win Rate):       {win_rate:.2f} %")
        logger.info(f"➤ 盈亏比 (Profit Factor):{profit_factor:.2f}")
        logger.info(f"➤ 年化夏普 (Sharpe):     {sharpe:.2f} (>1.5为及格, >2为优秀)")
        logger.info(f"➤ 最大回撤 (MDD):        {mdd:.2f} % (<10%代表策略极稳)")
        logger.info("="*50)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    bt = VectorizedBacktester()
    # 降低模拟数据量至 50 万条（约 17 天的数据），以便在本地快速跑穿 Walk-Forward 测试
    bt.load_mock_data(size=500_000) 
    
    # Walk-Forward 滚动 OOS 验证 (7天训练，2天测试验证)
    bt.run_walk_forward(train_days=7, test_days=2, fast_window=20, slow_window=60)
