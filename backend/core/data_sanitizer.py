import logging
import math
import copy

logger = logging.getLogger("DataSanitizer")

class DataSanitizer:
    def __init__(self, max_price_jump_pct: float = 0.10):
        """
        数据预处理与清洗网关 (Data Sanitizer)
        防范极端情况下交易所 API 返回 NaN、0 价格或单针探底的脏数据。
        """
        self.prev_kline = None
        self.max_price_jump_pct = max_price_jump_pct

    def sanitize_kline(self, kline: dict) -> dict:
        """
        清洗 3s 级 Kline。主要包含：
        1. 缺失值 (NaN/0) 插补
        2. 极值 (离群跳空) 平滑
        3. 逻辑约束 (High >= Low 等)
        """
        clean_kline = copy.deepcopy(kline)
        
        # 1. NaN/Infinity 检查与 0 检查
        for key in ['open', 'high', 'low', 'close', 'volume']:
            val = clean_kline.get(key, 0.0)
            if val is None or math.isnan(val) or math.isinf(val) or (key != 'volume' and val <= 0):
                if self.prev_kline:
                    logger.warning(f"🧹 [数据清洗] 发现异常值: {key}={val}，使用上一期收盘价 {self.prev_kline['close']} 插补。")
                    clean_kline[key] = self.prev_kline['close'] if key != 'volume' else 0.0
                else:
                    # 如果没有历史，只能用强制默认值或抛错，这里尽量设一个合理的容错值
                    logger.warning(f"🧹 [数据清洗] 无历史数据的情况下发现异常值: {key}={val}。")
                    clean_kline[key] = 60000.0 if key != 'volume' else 0.0
        
        # 2. 逻辑约束：确保高低点正确
        if clean_kline['high'] < clean_kline['open']: clean_kline['high'] = clean_kline['open']
        if clean_kline['high'] < clean_kline['close']: clean_kline['high'] = clean_kline['close']
        if clean_kline['low'] > clean_kline['open']: clean_kline['low'] = clean_kline['open']
        if clean_kline['low'] > clean_kline['close']: clean_kline['low'] = clean_kline['close']
        
        # 3. 离群跳空 (Price Jump) 平滑化 (Winsorization)
        if self.prev_kline:
            prev_close = self.prev_kline['close']
            for price_key in ['open', 'high', 'low', 'close']:
                current_price = clean_kline[price_key]
                jump_pct = abs(current_price - prev_close) / prev_close
                if jump_pct > self.max_price_jump_pct:
                    # 超过阈值，进行缩尾处理
                    sign = 1 if current_price > prev_close else -1
                    capped_price = prev_close * (1 + sign * self.max_price_jump_pct)
                    logger.warning(f"🧹 [极值缩尾] {price_key} 价格跳空超 {self.max_price_jump_pct*100}% ({current_price})，截断至 {capped_price}。")
                    clean_kline[price_key] = capped_price
                    
        self.prev_kline = copy.deepcopy(clean_kline)
        return clean_kline
