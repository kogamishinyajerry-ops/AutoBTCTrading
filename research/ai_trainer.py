import logging
import pandas as pd
import numpy as np
import warnings
import os
import matplotlib.pyplot as plt

# 机器学习集成库
try:
    import optuna
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import accuracy_score, precision_score
except ImportError:
    warnings.warn("缺少 AI 核心依赖，请执行: pip install optuna lightgbm scikit-learn matplotlib")

logger = logging.getLogger("AIOptimizer")

class AIOptimizer:
    def __init__(self):
        """
        # AI 智能调参与机器学习大脑 (AIOptimizer)
        这套微服务包含两大极客模块：
        1. Smart Tuning (贝叶斯调参): 通过 Optuna 在上千种参数组合中以非穷举（概率分布）的方式光速找到最优夏普所在的甜蜜点（Sweet Spot）。
        2. Machine Learning: 利用 LightGBM 梯度提升树预测未来 30s 的上涨概率。
        """
        self.model = None

    def load_real_data(self, csv_path: str = None) -> pd.DataFrame:
        """
        从本地 CSV Data Lake 加载真实的 Paper Trading 历史数据。
        如果 CSV 不存在或数据不足，自动回退到 mock 数据。
        """
        if csv_path is None:
            csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'backend', 'klines_history.csv')
        
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                if len(df) > 500:
                    logger.info(f"✅ [Data Lake] 从本地 CSV 加载了 {len(df)} 条真实行情数据。")
                    df.index = pd.to_datetime(df['time'], unit='s')
                    return df[['open', 'high', 'low', 'close', 'volume']].astype(float)
                else:
                    logger.warning(f"⚠️ [Data Lake] CSV 数据量不足 ({len(df)} 条)，回退到 Mock 数据。")
            except Exception as e:
                logger.warning(f"⚠️ [Data Lake] CSV 读取失败: {e}，回退到 Mock 数据。")
        else:
            logger.warning(f"⚠️ [Data Lake] 未找到 CSV 文件: {csv_path}，回退到 Mock 数据。")
        return None

    # ================= 1. Smart Tuning (贝叶斯优化) =================

    def optimize_strategy_params(self, backtester_instance, trials: int = 50, strategy_choices: list[str] = None):
        """
        # 贝叶斯寻优空间 (Smart Tuning)
        **职业视角**: 
        穷举法（Grid Search）跑 3 秒级数据上的五维参数组合需要几天几夜。
        Optuna 利用贝叶斯优化（TPE采样），它会自动记住“往哪个方向走收益更高”，
        在极少的 Trial (例如 50 次) 内就能逼近全局最优解。
        
        :param backtester_instance: 已经加载好千万级数据的 VectorizedBacktester 实例
        """
        logger.info(f"🧠 [Smart Tuning] 启动贝叶斯超参数优化，计划探索 {trials} 种维度组合...")
        
        def objective(trial):
            # 1. 定义探针参数空间 (Search Space) - 含多策略维度
            strategy_pool = strategy_choices or ['ema_cross', 'macd', 'bollinger_reversion', 'vwap_reversion', 'donchian_breakout']
            strategy = trial.suggest_categorical('strategy_type', strategy_pool)
            fast_w = trial.suggest_int('fast_window', 10, 40)
            slow_w = trial.suggest_int('slow_window', 50, 100)
            
            extra_kwargs = {}
            if strategy == 'ema_cross':
                rsi_w = trial.suggest_int('rsi_window', 7, 21)
                rsi_overbought = trial.suggest_int('rsi_overbought', 65, 85)
            elif strategy == 'macd':
                extra_kwargs['signal_window'] = trial.suggest_int('signal_window', 5, 15)
                rsi_w = 14
                rsi_overbought = 70
            elif strategy == 'bollinger_reversion':
                extra_kwargs['bb_alpha'] = trial.suggest_float('bb_alpha', 1.5, 3.0)
                rsi_w = 14
                rsi_overbought = 70
            elif strategy == 'vwap_reversion':
                extra_kwargs['vwap_threshold'] = trial.suggest_float('vwap_threshold', 0.001, 0.006)
                rsi_w = 14
                rsi_overbought = 70
            elif strategy == 'donchian_breakout':
                extra_kwargs['breakout_window'] = trial.suggest_int('breakout_window', 20, 120)
                extra_kwargs['exit_window'] = trial.suggest_int('exit_window', 10, 60)
                rsi_w = 14
                rsi_overbought = 70
            
            # 防御无效倒挂逻辑
            if fast_w >= slow_w and strategy != 'donchian_breakout':
                raise optuna.exceptions.TrialPruned()
            if strategy == 'donchian_breakout' and extra_kwargs['exit_window'] >= extra_kwargs['breakout_window']:
                raise optuna.exceptions.TrialPruned()
                
            # 2. 调用外挂的 C++ 层极速打分
            try:
                backtester_instance.run_strategy(
                    fast_window=fast_w, 
                    slow_window=slow_w, 
                    rsi_window=rsi_w, 
                    rsi_overbought=rsi_overbought,
                    strategy_type=strategy,
                    **extra_kwargs
                )
            except Exception:
                raise optuna.exceptions.TrialPruned()
            
            # 3. Use a validation-aligned composite score instead of Sharpe alone.
            stats = backtester_instance.portfolio.stats()
            sharpe = stats.get('Sharpe Ratio', -1.0)
            total_return = stats.get('Total Return [%]', -100.0)
            max_drawdown = abs(stats.get('Max Drawdown [%]', 100.0))
            total_trades = stats.get('Total Trades', 0)

            if pd.isna(sharpe):
                sharpe = -1.0
            if pd.isna(total_return):
                total_return = -100.0
            if pd.isna(max_drawdown):
                max_drawdown = 100.0
            if pd.isna(total_trades):
                total_trades = 0

            trade_penalty = 0.0 if total_trades >= 5 else (5 - total_trades) * 1.5
            equity_penalty = 25.0 if total_return < 0 else 0.0
            composite_score = (
                float(total_return)
                + float(sharpe) * 8.0
                - float(max_drawdown) * 0.35
                - float(trade_penalty)
                - float(equity_penalty)
            )
            return composite_score

        # 创建最大化夏普比率的研究对象
        study = optuna.create_study(direction="maximize")
        optuna.logging.set_verbosity(optuna.logging.WARNING) # 静默以防刷屏
        
        # 开启多进程并行提升效率 n_jobs=-1
        logger.info("⚙️ 开启多核心并行寻优 (n_jobs=-1) ...")
        study.optimize(objective, n_trials=trials, n_jobs=-1)
        
        logger.info("\n" + "="*50)
        logger.info("🏆 [Optuna 贝叶斯最优解发现] 甜蜜点锁定完毕！")
        logger.info(f"➤ 最优复合评分 (Validation-Aligned Score): {study.best_value:.2f}")
        logger.info(f"➤ 最优参数群组 (Best Params):")
        for k, v in study.best_params.items():
            logger.info(f"    - {k}: {v}")
        logger.info("="*50)
        
        return study.best_params, study

    def render_parameter_heatmap(self, study):
        """
        # Teaching Visuals (原理展示: 热力图)
        将 Optuna 探索出的地形转化为直观的 2D Heatmap。
        **职业视角**:
        如果你找到的最优参数 (如 EMA=20) 旁边全是悬崖（EMA=19 巨亏），这叫**过拟合 (Overfitting)**。
        职业交易员只敢把钱投在“参数平原”（甜蜜点周边都是平缓盈利）的策略上，而非“孤高的山峰”。
        """
        try:
            from optuna.visualization.matplotlib import plot_contour
            logger.info("🗺️ [Visuals] 生成二维参数热力地形图 Contour Plot ...")
            
            # 生成 EMA 快线与慢线的等高线填色图
            plot_contour(study, params=['fast_window', 'slow_window'])
            plt.title("Sharpe Ratio Sweet Spot (EMA Slow vs Fast)")
            plt.tight_layout()
            plt.savefig("parameter_heatmap.png")
            
            logger.info("✔️ 图表已保存至工作区: parameter_heatmap.png")
            
        except Exception as e:
            logger.warning(f"绘图失败 (可能是无界面的容器环境): {e}")

    # ================= 2. Machine Learning Model (LightGBM 预测未来的 30s) =================

    def build_ml_features(self, df_3s: pd.DataFrame) -> pd.DataFrame:
        """
        # 特征工程 (Feature Engineering)
        使用真实衍生技术指标替代 mock 数据，构建高信噪比特征矩阵。
        """
        features = pd.DataFrame(index=df_3s.index)
        close = df_3s['close']
        
        # 基础波动特征
        features['returns'] = close.pct_change()
        features['volatility_5m'] = features['returns'].rolling(100).std()
        features['volatility_15m'] = features['returns'].rolling(300).std()
        
        # EMA 交叉信号 (真实指标替代 mock)
        ema20 = close.ewm(span=20, adjust=False).mean()
        ema60 = close.ewm(span=60, adjust=False).mean()
        features['ema_spread'] = (ema20 - ema60) / ema60
        
        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        features['rsi'] = (100 - (100 / (1 + rs)) - 50) / 50.0
        
        # MACD Histogram
        macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        features['macd_hist'] = (macd_line - signal_line) / close * 10000
        
        # Bollinger Band Position
        sma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        features['bb_pos'] = ((close - sma20) / (2 * std20.replace(0, np.nan))).clip(-1, 1)
        
        # VWAP Divergence (如果有 volume 列)
        if 'volume' in df_3s.columns:
            cum_vol = df_3s['volume'].cumsum()
            cum_pv = (close * df_3s['volume']).cumsum()
            vwap = cum_pv / cum_vol.replace(0, np.nan)
            features['vwap_div'] = ((close - vwap) / vwap * 10000).clip(-100, 100)
        
        # 价格动量多尺度
        features['momentum_10'] = close.pct_change(10)
        features['momentum_30'] = close.pct_change(30)
        
        # --- Label (靶心分类器: 提前 30 秒判断方向) ---
        future_return_30s = close.shift(-10) / close - 1
        features['target'] = (future_return_30s > 0.001).astype(int)
        
        return features.dropna()

    def train_lightgbm_model(self, df: pd.DataFrame):
        """
        # LightGBM 梯度提升树实兵对抗
        **职业视角**: 
        为何不用深度学习？因为在表格型高频盘口数据竞赛里，XGBoost 和 LightGBM 绝对统治一切。
        并且树模型自带可解释性 (Feature Importance)，可以直观看到到底 OIB 和 CVD 谁的权重大。
        """
        logger.info("🌲 [Machine Learning] 启动 LightGBM 分类器针对 30s 预测的靶向训练...")
        
        features_df = self.build_ml_features(df)
        
        # 1. 严格的滚动前向交叉验证 (Walk-forward validation)
        # 抛弃简单的 80-20 切分，使用 TimeSeriesSplit 拒绝未来函数穿越
        tscv = TimeSeriesSplit(n_splits=5)
        X = features_df.drop('target', axis=1)
        y = features_df['target']
        
        logger.info("⏳ 进行 5折 Walk-forward 滚动交叉验证中...")
        acc_scores = []
        prec_scores = []
        
        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            # 2. 训练极其轻量且抗过拟合的模型
            self.model = LGBMClassifier(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=5, 
                random_state=42,
                n_jobs=-1,      # 启用并行加速
                verbose=-1      # 避免多折刷屏
            )
            
            # 使用早期停止 (Early Stopping 需手动或在新版 API 配置，此处纯 fit 保持简单抗过拟合)
            self.model.fit(X_train, y_train)
            
            # 3. 验证推断
            preds = self.model.predict(X_test)
            
            acc_scores.append(accuracy_score(y_test, preds))
            prec_scores.append(precision_score(y_test, preds, zero_division=0))
        
        # 计算 5 次折叠验证的平均真实指标
        acc = np.mean(acc_scores)
        # 精确率 (预测会拉升时，真实拉升的比率；这是量化最看重的指标，宁可漏判不可错判)
        prec = np.mean(prec_scores)
        
        logger.info(f"📊 [ML 财报] 模型训练完成:")
        logger.info(f"   -> 准确率 (Accuracy):  {acc*100:.2f}%")
        logger.info(f"   -> 精确率 (Precision): {prec*100:.2f}% (预测上涨的信噪比)")
        
        # 4. 特征重要度暴露
        importance = pd.DataFrame({
            'Feature': X.columns,
            'Weight': self.model.feature_importances_
        }).sort_values(by='Weight', ascending=False)
        
        logger.info(f"⚙️ [Feature Power] 占据主导权的核心维度:\n{importance.to_string(index=False)}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    from research.backtester import VectorizedBacktester
    
    ai = AIOptimizer()
    
    # 尝试加载真实 Data Lake 数据
    real_df = ai.load_real_data()
    
    mock_bt = VectorizedBacktester()
    if real_df is not None:
        mock_bt.df = real_df
        logger.info(f"🎯 使用真实行情数据 ({len(real_df)} 条) 进行回测与训练。")
    else:
        mock_bt.load_mock_data(size=100000)
    
    # 1. 启动多策略贝叶斯自动寻参
    best_params, study = ai.optimize_strategy_params(mock_bt, trials=15)
    
    # 2. 输出等高线热点图
    ai.render_parameter_heatmap(study)
    
    # 3. LightGBM 模型预测未来训练
    ai.train_lightgbm_model(mock_bt.df)
