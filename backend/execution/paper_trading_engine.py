"""
AutoBTCTrading 模拟盘交易引擎
- 实时BTC行情获取
- 模拟交易执行
- 飞书通知
"""

import json
import asyncio
import aiohttp
import websockets
import sqlite3
import psutil
import os
import sys
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum

# 添加backend路径
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

# ============== 配置 ==============
CONFIG = {
    "initial_capital": 10000.0,      # 初始资金 USDT
    "btc_symbol": "btcusdt",         # 交易对
    "position_size": 0.1,            # 每次开仓比例
    "stop_loss": -0.05,              # 止损5%
    "take_profit": 0.10,             # 止盈10%
    "check_interval": 60,            # 检查间隔(秒)
    "feishu_webhook": "",            # 飞书Webhook URL
    "feishu_app_id": "cli_a92570d113f95cc5",
    "feishu_app_secret": "",         # 从配置文件读取
}

# ============== 数据模型 ==============
class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"

class OrderStatus(Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    CLOSED = "CLOSED"

@dataclass
class Position:
    symbol: str
    side: str
    size: float
    entry_price: float
    entry_time: datetime
    stop_loss: float
    take_profit: float
    pnl: float = 0.0
    pnl_pct: float = 0.0

@dataclass
class Trade:
    order_id: str
    symbol: str
    side: OrderSide
    size: float
    price: float
    timestamp: datetime
    pnl: float = 0.0
    pnl_pct: float = 0.0

@dataclass
class MarketData:
    symbol: str
    price: float
    change_24h: float
    volume: float
    timestamp: datetime

# ============== 数据库 ==============
class Database:
    def __init__(self, db_path: str = None):
        if db_path is None:
            db_path = ROOT_DIR / "data" / "paper_trading.db"
        self.db_path = str(db_path)
        self.init_db()
    
    def init_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 持仓表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT,
                side TEXT,
                size REAL,
                entry_price REAL,
                entry_time TEXT,
                stop_loss REAL,
                take_profit REAL,
                pnl REAL,
                pnl_pct REAL,
                status TEXT
            )
        ''')
        
        # 交易记录表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT,
                symbol TEXT,
                side TEXT,
                size REAL,
                price REAL,
                pnl REAL,
                pnl_pct REAL,
                timestamp TEXT
            )
        ''')
        
        # 账户状态表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS account (
                key TEXT PRIMARY KEY,
                value REAL
            )
        ''')
        
        # 初始化账户
        cursor.execute('INSERT OR IGNORE INTO account VALUES (?, ?)', 
            ('balance', CONFIG["initial_capital"]))
        cursor.execute('INSERT OR IGNORE INTO account VALUES (?, ?)', 
            ('total_pnl', 0))
        cursor.execute('INSERT OR IGNORE INTO account VALUES (?, ?)', 
            ('trade_count', 0))
        
        conn.commit()
        conn.close()
    
    def get_balance(self) -> float:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT value FROM account WHERE key="balance"')
        result = cursor.fetchone()[0]
        conn.close()
        return result
    
    def update_balance(self, amount: float):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('UPDATE account SET value=value+? WHERE key="balance"', (amount,))
        conn.commit()
        conn.close()
    
    def add_position(self, position: Position):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO positions (symbol, side, size, entry_price, entry_time, stop_loss, take_profit, pnl, pnl_pct, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (position.symbol, position.side, position.size, position.entry_price,
              position.entry_time.isoformat(), position.stop_loss, position.take_profit,
              position.pnl, position.pnl_pct, "OPEN"))
        conn.commit()
        conn.close()
    
    def get_open_positions(self) -> List[Position]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM positions WHERE status="OPEN"')
        rows = cursor.fetchall()
        conn.close()
        
        positions = []
        for row in rows:
            positions.append(Position(
                symbol=row[1], side=row[2], size=row[3], entry_price=row[4],
                entry_time=datetime.fromisoformat(row[5]), stop_loss=row[6],
                take_profit=row[7], pnl=row[8], pnl_pct=row[9]
            ))
        return positions
    
    def close_position(self, position_id: int, close_price: float, pnl: float):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('UPDATE positions SET status="CLOSED", pnl=?, pnl_pct=? WHERE id=?',
            (pnl, pnl/1000*100, position_id))  # 简化计算
        conn.commit()
        conn.close()
    
    def add_trade(self, trade: Trade):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO trades (order_id, symbol, side, size, price, pnl, pnl_pct, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (trade.order_id, trade.symbol, trade.side.value, trade.size,
              trade.price, trade.pnl, trade.pnl_pct, trade.timestamp.isoformat()))
        conn.commit()
        conn.close()
    
    def get_trades(self, limit: int = 10) -> List[Trade]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM trades ORDER BY id DESC LIMIT ?', (limit,))
        rows = cursor.fetchall()
        conn.close()
        
        trades = []
        for row in rows:
            trades.append(Trade(
                order_id=row[1], symbol=row[2], side=OrderSide(row[3]),
                size=row[4], price=row[5], pnl=row[6], pnl_pct=row[7],
                timestamp=datetime.fromisoformat(row[8])
            ))
        return trades

# ============== 实时行情 ==============
class BinanceMarket:
    """Binance WebSocket实时行情"""
    
    def __init__(self, symbol: str = "btcusdt"):
        self.symbol = symbol
        self.price = 0.0
        self.change_24h = 0.0
        self.volume = 0.0
        self.connected = False
        self._ws = None
    
    async def connect(self):
        """连接Binance WebSocket"""
        url = f"wss://stream.binance.com:9443/ws/{self.symbol}@ticker"
        try:
            self._ws = await websockets.connect(url)
            self.connected = True
            print(f"==> 已连接Binance {self.symbol.upper()}")
            return True
        except Exception as e:
            print(f"==> 连接失败: {e}")
            return False
    
    async def subscribe(self) -> MarketData:
        """订阅行情数据"""
        if not self.connected:
            await self.connect()
        
        try:
            data = await self._ws.recv()
            ticker = json.loads(data)
            
            return MarketData(
                symbol=self.symbol,
                price=float(ticker.get('c', 0)),
                change_24h=float(ticker.get('P', 0)),
                volume=float(ticker.get('v', 0)),
                timestamp=datetime.now()
            )
        except Exception as e:
            print(f"[行情] 获取数据失败: {e}")
            return None
    
    async def close(self):
        if self._ws:
            await self._ws.close()

# ============== 飞书通知 ==============
class FeishuNotifier:
    """飞书通知"""
    
    def __init__(self, webhook_url: str = None):
        self.webhook_url = webhook_url or os.environ.get("FEISHU_WEBHOOK", "")
        self.app_id = CONFIG["feishu_app_id"]
        self.app_secret = os.environ.get("FEISHU_APP_SECRET", "")
    
    async def send_message(self, text: str) -> bool:
        """发送文本消息到飞书"""
        if not self.webhook_url:
            print(f"==> 飞书未配置，跳过通知")
            return False
        
        try:
            async with aiohttp.ClientSession() as session:
                payload = {"msg_type": "text", "content": {"text": text}}
                async with session.post(self.webhook_url, json=payload) as resp:
                    if resp.status == 200:
                        print(f"==> 飞书通知发送成功")
                        return True
                    else:
                        print(f"[飞书] 发送失败: {resp.status}")
                        return False
        except Exception as e:
            print(f"[飞书] 错误: {e}")
            return False
    
    async def send_daily_report(self, market: MarketData, positions: List[Position], 
                                 balance: float, trades: List[Trade]):
        """发送日报"""
        total_pnl = sum(t.pnl for t in trades)
        win_rate = len([t for t in trades if t.pnl > 0]) / len(trades) * 100 if trades else 0
        
        text = f"""[日报] AutoBTCTrading 模拟盘日报
━━━━━━━━━━━━━━━
[时间] 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

[资金] 账户状态
  余额: ${balance:,.2f}
  总盈亏: ${total_pnl:,.2f}
  交易次数: {len(trades)}

[行情] BTC行情
  价格: ${market.price:,.2f}
  24h涨跌: {market.change_24h:+.2f}%

[持仓] 持仓 ({len(positions)})
"""
        for p in positions:
            text += f"  • {p.side} {p.size:.4f} @ ${p.entry_price:,.2f}\n"
        
        text += f"""
[交易] 最近交易 ({len(trades[-5:])}笔)
"""
        for t in trades[-5:]:
            emoji = "[+]" if t.pnl > 0 else "[-]"
            text += f"  {emoji} {t.side.value} {t.size:.4f} @ ${t.price:,.2f} PnL: ${t.pnl:+.2f}\n"
        
        text += "━━━━━━━━━━━━━━━"
        
        return await self.send_message(text)

# ============== 模拟交易引擎 ==============
class PaperTradingEngine:
    """模拟交易引擎"""
    
    def __init__(self):
        self.db = Database()
        self.market = BinanceMarket(CONFIG["btc_symbol"])
        self.feishu = FeishuNotifier()
        self.running = False
        self.order_id_counter = 1
    
    async def start(self):
        """启动引擎"""
        print("=" * 50)
        print("==> AutoBTCTrading 模拟盘启动")
        print(f"  初始资金: ${CONFIG['initial_capital']:,.2f}")
        print(f"  交易对: {CONFIG['btc_symbol'].upper()}")
        print("=" * 50)
        
        self.running = True
        
        # 连接行情
        await self.market.connect()
        
        # 发送启动通知
        await self.feishu.send_message(f"""==> AutoBTCTrading 模拟盘已启动
━━━━━━━━━━━━━━━
[资金] 初始资金: ${CONFIG['initial_capital']:,.2f}
[行情] 交易对: {CONFIG['btc_symbol'].upper()}
[时间] 启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
━━━━━━━━━━━━━━━""")
        
        # 主循环
        while self.running:
            try:
                await self.trading_loop()
                await asyncio.sleep(CONFIG["check_interval"])
            except Exception as e:
                print(f"[错误] {e}")
                await asyncio.sleep(10)
    
    async def trading_loop(self):
        """交易循环"""
        # 获取行情
        market = await self.market.subscribe()
        if not market:
            return
        
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] BTC: ${market.price:,.2f} ({market.change_24h:+.2f}%)")
        
        # 检查持仓
        positions = self.db.get_open_positions()
        for pos in positions:
            await self.check_position(pos, market)
        
        # 简单的交易信号（示例：价格下跌超过2%时买入）
        if market.change_24h < -2:
            await self.open_position(market, OrderSide.BUY)
        elif market.change_24h > 2:
            await self.open_position(market, OrderSide.SELL)
    
    async def check_position(self, position: Position, market: MarketData):
        """检查持仓状态"""
        current_price = market.price
        
        # 计算浮动盈亏
        if position.side == "LONG":
            pnl = (current_price - position.entry_price) / position.entry_price
        else:
            pnl = (position.entry_price - current_price) / position.entry_price
        
        pnl_value = position.size * position.entry_price * pnl
        
        print(f"  持仓: {position.side} {position.size:.4f} @ ${position.entry_price:,.2f}")
        print(f"        当前: ${current_price:,.2f} PnL: {pnl*100:+.2f}% (${pnl_value:+,.2f})")
        
        # 检查止损止盈
        if pnl <= CONFIG["stop_loss"]:
            print(f"  [!] 触发止损!")
            await self.close_position(position, current_price, pnl_value)
        elif pnl >= CONFIG["take_profit"]:
            print(f"  [OK] 触发止盈!")
            await self.close_position(position, current_price, pnl_value)
    
    async def open_position(self, market: MarketData, side: OrderSide):
        """开仓"""
        balance = self.db.get_balance()
        position_size = balance * CONFIG["position_size"] / market.price
        
        if position_size < 0.001:
            print("  [!] 资金不足")
            return
        
        order_id = f"PAPER_{self.order_id_counter}_{datetime.now().strftime('%H%M%S')}"
        self.order_id_counter += 1
        
        position = Position(
            symbol=CONFIG["btc_symbol"],
            side=side.value,
            size=position_size,
            entry_price=market.price,
            entry_time=datetime.now(),
            stop_loss=market.price * (1 + CONFIG["stop_loss"] if side == OrderSide.BUY else 1 - CONFIG["stop_loss"]),
            take_profit=market.price * (1 + CONFIG["take_profit"] if side == OrderSide.BUY else 1 - CONFIG["take_profit"])
        )
        
        self.db.add_position(position)
        
        # 扣减保证金
        self.db.update_balance(-position_size * market.price)
        
        print(f"  [开仓] 开仓: {side.value} {position_size:.4f} @ ${market.price:,.2f}")
        
        await self.feishu.send_message(f"""[开仓] 模拟盘开仓信号
━━━━━━━━━━━━━━━
{side.value} {position_size:.4f} {CONFIG['btc_symbol'].upper()}
价格: ${market.price:,.2f}
止损: ${position.stop_loss:,.2f}
止盈: ${position.take_profit:,.2f}
━━━━━━━━━━━━━━━""")
    
    async def close_position(self, position: Position, close_price: float, pnl: float):
        """平仓"""
        # 记录交易
        trade = Trade(
            order_id=f"CLOSE_{position.entry_time.strftime('%H%M%S')}",
            symbol=position.symbol,
            side=OrderSide.SELL if position.side == "LONG" else OrderSide.BUY,
            size=position.size,
            price=close_price,
            timestamp=datetime.now(),
            pnl=pnl,
            pnl_pct=pnl / (position.size * position.entry_price) * 100
        )
        self.db.add_trade(trade)
        
        # 更新余额
        self.db.update_balance(position.size * close_price + pnl)
        
        # 关闭持仓
        self.db.close_position(position.id, close_price, pnl)
        
        print(f"  [平仓] 平仓: {position.side} {position.size:.4f} @ ${close_price:,.2f} PnL: ${pnl:+,.2f}")
        
        await self.feishu.send_message(f"""[平仓] 模拟盘平仓
━━━━━━━━━━━━━━━
{position.side} {position.size:.4f} @ ${close_price:,.2f}
盈亏: ${pnl:+.2f}
━━━━━━━━━━━━━━━""")
    
    async def stop(self):
        """停止引擎"""
        self.running = False
        await self.market.close()
        print("\n[停止] 模拟盘已停止")

# ============== 主程序 ==============
async def main():
    engine = PaperTradingEngine()
    
    # 捕获Ctrl+C
    try:
        await engine.start()
    except KeyboardInterrupt:
        print("\n收到停止信号...")
        await engine.stop()

if __name__ == "__main__":
    asyncio.run(main())