import unittest
import math
from backend.core.data_sanitizer import DataSanitizer

class TestDataSanitizer(unittest.TestCase):

    def setUp(self):
        self.sanitizer = DataSanitizer(max_price_jump_pct=0.10) # 10% max jump

    def test_normal_kline(self):
        kline = {'open': 60000.0, 'high': 60100.0, 'low': 59900.0, 'close': 60050.0, 'volume': 10.5}
        clean = self.sanitizer.sanitize_kline(kline)
        self.assertEqual(clean, kline)
        self.assertEqual(self.sanitizer.prev_kline, kline)

    def test_nan_values_with_history(self):
        # 建立历史
        self.sanitizer.sanitize_kline({'open': 60000.0, 'high': 60100.0, 'low': 59900.0, 'close': 60000.0, 'volume': 10.5})
        
        # 异常数据
        dirty = {'open': float('nan'), 'high': 60100.0, 'low': 0.0, 'close': float('inf'), 'volume': float('nan')}
        clean = self.sanitizer.sanitize_kline(dirty)
        
        self.assertEqual(clean['open'], 60000.0)    # 用上一次的 close 插补 NaN
        self.assertEqual(clean['low'], 60000.0)     # 用上一次的 close 插补 0.0
        self.assertEqual(clean['close'], 60000.0)   # inf 同样处理
        self.assertEqual(clean['volume'], 0.0)      # Vol NaN 变 0

    def test_logical_constraints(self):
        # 高点比开盘价还低，低点比收盘价高
        dirty = {'open': 60000.0, 'high': 59000.0, 'low': 61000.0, 'close': 60500.0, 'volume': 10.0}
        clean = self.sanitizer.sanitize_kline(dirty)
        
        self.assertTrue(clean['high'] >= clean['open'])
        self.assertTrue(clean['high'] >= clean['close'])
        self.assertEqual(clean['high'], 60500.0) # 修正为四者最高
        
        self.assertTrue(clean['low'] <= clean['open'])
        self.assertTrue(clean['low'] <= clean['close'])
        self.assertEqual(clean['low'], 60000.0) # 修正为四者最低

    def test_extreme_jump_winsorization(self):
        # 建立历史
        self.sanitizer.sanitize_kline({'open': 60000.0, 'high': 60000.0, 'low': 60000.0, 'close': 60000.0, 'volume': 10.5})
        
        # 瞬间跳空 +50% (插针)
        dirty = {'open': 60000.0, 'high': 90000.0, 'low': 60000.0, 'close': 90000.0, 'volume': 10.0}
        clean = self.sanitizer.sanitize_kline(dirty)
        
        # 应该被截断在 +10% = 66000
        self.assertEqual(clean['high'], 66000.0)
        self.assertEqual(clean['close'], 66000.0)
        
        # 瞬间砸盘 -50%
        dirty2 = {'open': 66000.0, 'high': 66000.0, 'low': 30000.0, 'close': 30000.0, 'volume': 10.0}
        clean2 = self.sanitizer.sanitize_kline(dirty2)
        
        # 应该被截断在 -10% = 66000 * 0.9 = 59400
        self.assertEqual(clean2['low'], 59400.0)
        self.assertEqual(clean2['close'], 59400.0)

if __name__ == '__main__':
    unittest.main()
