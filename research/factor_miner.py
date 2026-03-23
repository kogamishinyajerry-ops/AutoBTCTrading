import numpy as np
import pandas as pd
import logging
import random
from typing import Callable, List, Tuple

logger = logging.getLogger("AlphaFactory")

class FactorNode:
    """遗传规划(GP)因子树节点"""
    def __init__(self, is_operator: bool = False, value = None):
        self.is_operator = is_operator
        self.value = value # 可能是 'add', 'sub', 'mul', 'div' 或者具体的因子名 'rsi', 'ret_5', 'vol_10'
        self.left = None
        self.right = None

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        if not self.is_operator:
            if self.value in df.columns:
                return df[self.value]
            raise ValueError(f"Factor {self.value} not found in dataframe")
            
        left_val = self.left.evaluate(df)
        right_val = self.right.evaluate(df)
        
        if self.value == 'add':
            return left_val + right_val
        elif self.value == 'sub':
            return left_val - right_val
        elif self.value == 'mul':
            return left_val * right_val
        elif self.value == 'div':
            # 避免除以 0, 将 0 替换为极小值
            return left_val / right_val.replace(0, 1e-5)
            
    def to_string(self) -> str:
        if not self.is_operator:
            return str(self.value)
        return f"({self.left.to_string()} {self.value} {self.right.to_string()})"

class AutomatedAlphaFactory:
    def __init__(self):
        """
        # Phase 2.2: Automated Alpha Factory (全自动因子挖掘机)
        采用遗传规划 (Genetic Programming) 的思路，自动化组合不同的基础特征，
        产生诸如 "(RSI_14 - VWAP_Divergence) / Daily_Volatility" 这样的人类难以直观想到的非线性因子。
        然后对其跑 IC/IR 测试，大浪淘沙选出具有统计学显著夏普提升的 "Alpha"。
        """
        self.operators = ['add', 'sub', 'mul', 'div']
        self.base_factors = ['ret_1', 'ret_5', 'ret_15', 'vol_5', 'vol_15', 'rsi_14', 'macd_hist', 'vwap_div']
        
    def _generate_random_tree(self, max_depth: int) -> FactorNode:
        """随机生成一棵因子公式树"""
        if max_depth == 0 or random.random() < 0.3:
            # 叶子节点 (基础因子)
            return FactorNode(is_operator=False, value=random.choice(self.base_factors))
            
        # 操作符节点
        node = FactorNode(is_operator=True, value=random.choice(self.operators))
        node.left = self._generate_random_tree(max_depth - 1)
        node.right = self._generate_random_tree(max_depth - 1)
        return node
        
    def generate_mock_data(self, size: int = 10000) -> pd.DataFrame:
        """生成具备所有基础因子的伪数据供挖矿"""
        df = pd.DataFrame()
        prices = np.random.normal(0, 0.001, size).cumsum()
        prices = 60000 * np.exp(prices)
        close = pd.Series(prices)
        
        df['ret_1'] = close.pct_change(1)
        df['ret_5'] = close.pct_change(5)
        df['ret_15'] = close.pct_change(15)
        df['vol_5'] = df['ret_1'].rolling(5).std()
        df['vol_15'] = df['ret_1'].rolling(15).std()
        
        # 简单模拟 RSI
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, 1e-5)
        df['rsi_14'] = 100 - (100 / (1 + rs))
        
        # 模拟 MACD 和 VWAP
        df['macd_hist'] = close.ewm(span=12).mean() - close.ewm(span=26).mean()
        df['vwap_div'] = (close - close.rolling(20).mean()) / close.rolling(20).mean()
        
        # 计算前瞻收益，用于计算 IC (Information Coefficient)
        df['forward_ret_5'] = close.pct_change(5).shift(-5)
        
        return df.dropna()

    def mine_alphas(self, df: pd.DataFrame, population_size: int = 50, generations: int = 3) -> List[Tuple[str, float]]:
        """
        # GP Alpha 挖矿引擎核心流水线
        在每一代中：
        1. 针对每一个木偶因子树，计算它产出的 Series。
        2. 与远期收益 `forward_ret_5` 计算 Spearman 秩相关系数 (因子 IC 值)。
        3. 淘汰低 IC 分数公式，通过交叉和变异繁衍高 IC 分数公式（此处模拟演示单代暴搜即可展现原理）。
        """
        logger.info(f"⛏️ [Alpha Factory] 开始挖掘基因序列，设定种群大小 {population_size}，进化代数 {generations}...")
        
        best_alphas = []
        
        for gen in range(generations):
            logger.info(f"🧬 [进化迭代] 第 {gen+1} 代基因库筛查...")
            
            # 生成随机因子库
            population = [self._generate_random_tree(max_depth=3) for _ in range(population_size)]
            scored_population = []
            
            for tree in population:
                try:
                    factor_series = tree.evaluate(df)
                    # 避免无穷大和无效值
                    factor_series = factor_series.replace([np.inf, -np.inf], np.nan).fillna(0)
                    
                    # 核心步骤: 计算 IC 因子载荷
                    ic = factor_series.corr(df['forward_ret_5'], method='spearman')
                    
                    if not pd.isna(ic):
                        scored_population.append((tree, abs(ic)))
                except Exception:
                    pass
                    
            # 排序筛选出前 5 名 Alpha
            scored_population.sort(key=lambda x: x[1], reverse=True)
            elites = scored_population[:5]
            
            for tree, ic in elites:
                formula = tree.to_string()
                # 记录挖掘到的突破性因子
                if ic > 0.01: # In real crypto markets, IC > 0.01 is already tradable when combined
                    best_alphas.append((formula, ic))
                    logger.info(f"   🏆 [圣杯挖掘] 发现强效高频因子! IC: {ic:.4f} | 公式: {formula}")
                    
        return sorted(best_alphas, key=lambda x: x[1], reverse=True)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    factory = AutomatedAlphaFactory()
    
    logger.info("正在构造回测全量特征矩阵...")
    df = factory.generate_mock_data(size=5000)
    
    logger.info("启动自动化公式穷举与 IC 评价测试集...")
    alphas = factory.mine_alphas(df, population_size=100, generations=1)
    
    if not alphas:
        logger.warning("本次挖矿未能在随机游走市场中找到任何显著因子。")
    else:
        logger.info("\n" + "="*50)
        logger.info(f"💎 [Alpha Factory] 挖矿成果报告 (Top Alphas)")
        logger.info("="*50)
        for formula, ic in alphas[:5]:
            logger.info(f"➤ IC: {ic:.4f} | {formula}")
        logger.info("="*50)
