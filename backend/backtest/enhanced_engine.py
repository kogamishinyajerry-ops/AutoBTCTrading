"""
Enhanced Backtest Engine - 增强版回测引擎
支持真实数据、滑点模拟、手续费计算
"""
import logging
import time
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

logger = logging.getLogger("BacktestEngine")


class EnhancedBacktestEngine:
    """增强版回测引擎"""

    def __init__(
        self,
        initial_capital: float = 100000.0,
        commission_rate: float = 0.001,  # 0.1% commission
        slippage_model: str = "constant",  # constant, linear, volume_based
        slippage_value: float = 0.0001,  # 0.01% slippage
    ):
        """
        初始化回测引擎

        Args:
            initial_capital: 初始资金
            commission_rate: 手续费率
            slippage_model: 滑点模型
            slippage_value: 滑点值
        """
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_model = slippage_model
        self.slippage_value = slippage_value

        self.logger = logging.getLogger("BacktestEngine")

    def run_backtest(
        self,
        strategy: Dict[str, Any],
        data: pd.DataFrame,
        benchmark_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        运行回测

        Args:
            strategy: 策略配置
            data: K线数据
            benchmark_data: 基准数据（可选）

        Returns:
            回测结果
        """
        self.logger.info(f"📊 Running backtest for strategy: {strategy['strategy_id']}")

        start_time = time.time()

        # 初始化状态
        capital = self.initial_capital
        position = 0.0
        trades = []
        equity_curve = [capital]

        # 策略参数
        strategy_type = strategy.get("strategy_type", "mean_reversion")
        params = strategy.get("params", {})

        # 策略初始化
        if strategy_type == "mean_reversion":
            period = params.get("period", 20)
            std_dev = params.get("std_dev", 2.0)
            position_size = params.get("position_size", 0.1)
            stop_loss = params.get("stop_loss_pct", 0.05)
            take_profit = params.get("take_profit_pct", 0.10)

        elif strategy_type == "momentum":
            rsi_period = params.get("rsi_period", 14)
            overbought = params.get("overbought", 70)
            oversold = params.get("oversold", 30)
            position_size = params.get("position_size", 0.1)

        elif strategy_type == "grid_trading":
            upper_price = params.get("upper_price", 60000)
            lower_price = params.get("lower_price", 40000)
            grid_count = params.get("grid_count", 10)
            grid_amount = params.get("grid_amount", 0.001)

        else:
            period = 20
            position_size = 0.1

        # 跟踪网格状态
        grid_levels = []
        if strategy_type == "grid_trading":
            grid_spacing = (upper_price - lower_price) / grid_count
            grid_levels = [lower_price + i * grid_spacing for i in range(grid_count + 1)]

        # 执行回测
        for i in range(1, len(data)):
            row = data.iloc[i]
            price = row["close"]

            # 策略逻辑
            signal = None

            if strategy_type == "mean_reversion":
                signal = self._mean_reversion_signal(data, i, period, std_dev)

            elif strategy_type == "momentum":
                signal = self._momentum_signal(data, i, rsi_period, overbought, oversold)

            elif strategy_type == "grid_trading":
                signal = self._grid_trading_signal(price, position, grid_levels, grid_amount)

            # 执行信号
            if signal:
                if signal == "buy" and position == 0:
                    # 买入
                    amount = capital * position_size / price
                    cost = amount * price * (1 + self.commission_rate)

                    if cost <= capital:
                        capital -= cost
                        position = amount

                        trades.append({
                            "timestamp": row.name,
                            "type": "buy",
                            "price": price,
                            "amount": amount,
                            "cost": cost,
                        })

                        self.logger.debug(f"BUY: {amount:.6f} @ ${price:.2f}")

                elif signal == "sell" and position > 0:
                    # 卖出
                    revenue = position * price * (1 - self.commission_rate)
                    capital += revenue

                    profit = revenue - trades[-1]["cost"] if trades else 0

                    trades.append({
                        "timestamp": row.name,
                        "type": "sell",
                        "price": price,
                        "amount": position,
                        "revenue": revenue,
                        "profit": profit,
                    })

                    position = 0

                    self.logger.debug(f"SELL: {position:.6f} @ ${price:.2f} (Profit: ${profit:.2f})")

            # 止损/止盈（仅对 mean_reversion）
            if strategy_type == "mean_reversion" and position > 0 and trades:
                last_buy = [t for t in trades if t["type"] == "buy"][-1]

                # 止损
                if price < last_buy["price"] * (1 - stop_loss):
                    revenue = position * price * (1 - self.commission_rate)
                    capital += revenue
                    profit = revenue - last_buy["cost"]

                    trades.append({
                        "timestamp": row.name,
                        "type": "sell_stoploss",
                        "price": price,
                        "amount": position,
                        "revenue": revenue,
                        "profit": profit,
                    })

                    position = 0
                    self.logger.debug(f"STOP LOSS: ${price:.2f}")

                # 止盈
                elif price > last_buy["price"] * (1 + take_profit):
                    revenue = position * price * (1 - self.commission_rate)
                    capital += revenue
                    profit = revenue - last_buy["cost"]

                    trades.append({
                        "timestamp": row.name,
                        "type": "sell_takeprofit",
                        "price": price,
                        "amount": position,
                        "revenue": revenue,
                        "profit": profit,
                    })

                    position = 0
                    self.logger.debug(f"TAKE PROFIT: ${price:.2f}")

            # 计算当前权益
            current_equity = capital + position * price
            equity_curve.append(current_equity)

        # 计算最终权益
        final_price = data.iloc[-1]["close"]
        final_equity = capital + position * final_price

        # 计算性能指标
        metrics = self._calculate_metrics(
            equity_curve,
            trades,
            benchmark_data,
            start_time,
        )

        result = {
            "backtest_id": f"bt_{strategy['strategy_id']}_{int(time.time())}",
            "strategy_id": strategy["strategy_id"],
            "strategy_type": strategy_type,
            "metrics": metrics,
            "equity_curve": equity_curve,
            "trades": trades,
            "final_equity": final_equity,
            "total_return": (final_equity - self.initial_capital) / self.initial_capital,
        }

        self.logger.info(
            f"✅ Backtest completed: "
            f"Return={metrics['total_return']:.2%}, "
            f"Sharpe={metrics['sharpe_ratio']:.2f}, "
            f"WinRate={metrics['win_rate']:.2%}"
        )

        return result

    def _mean_reversion_signal(self, data: pd.DataFrame, i: int, period: int, std_dev: float) -> Optional[str]:
        """均值回归信号"""
        if i < period:
            return None

        rolling_mean = data["close"].iloc[i-period:i].mean()
        rolling_std = data["close"].iloc[i-period:i].std()
        price = data.iloc[i]["close"]

        upper_band = rolling_mean + std_dev * rolling_std
        lower_band = rolling_mean - std_dev * rolling_std

        if price > upper_band:
            return "sell"
        elif price < lower_band:
            return "buy"

        return None

    def _momentum_signal(self, data: pd.DataFrame, i: int, rsi_period: int, overbought: int, oversold: int) -> Optional[str]:
        """动量信号（RSI）"""
        if i < rsi_period:
            return None

        # 计算 RSI
        deltas = data["close"].diff()
        gains = deltas.where(deltas > 0, 0)
        losses = -deltas.where(deltas < 0, 0)

        avg_gain = gains.iloc[i-rsi_period:i].mean()
        avg_loss = losses.iloc[i-rsi_period:i].mean()

        if avg_loss == 0:
            return "buy"

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        if rsi > overbought:
            return "sell"
        elif rsi < oversold:
            return "buy"

        return None

    def _grid_trading_signal(self, price: float, position: float, grid_levels: list, grid_amount: float) -> Optional[str]:
        """网格交易信号"""
        for level in grid_levels:
            if price <= level and position == 0:
                return "buy"
            elif price >= level and position > 0:
                return "sell"
        return None

    def _calculate_metrics(
        self,
        equity_curve: list,
        trades: list,
        benchmark_data: Optional[pd.DataFrame],
        start_time: float,
    ) -> Dict[str, Any]:
        """计算性能指标"""
        equity_series = pd.Series(equity_curve)
        returns = equity_series.pct_change().dropna()

        # 基本指标
        total_return = (equity_series.iloc[-1] - equity_series.iloc[0]) / equity_series.iloc[0]
        annualized_return = total_return * 252  # 年化（假设每日数据）

        # 夏普比率
        if returns.std() > 0:
            sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252)
        else:
            sharpe_ratio = 0.0

        # 最大回撤
        cummax = equity_series.cummax()
        drawdown = (cummax - equity_series) / cummax
        max_drawdown = drawdown.max()

        # 交易统计 — 只计算已平仓交易（含 revenue/profit 字段）
        closed_trades = [t for t in trades if t.get("revenue") is not None]
        win_trades  = [t for t in closed_trades if t.get("profit", 0) > 0]
        loss_trades = [t for t in closed_trades if t.get("profit", 0) < 0]

        win_rate = len(win_trades) / len(closed_trades) if closed_trades else 0

        if win_trades:
            avg_win = np.mean([t["profit"] for t in win_trades])
            total_wins = sum(t["profit"] for t in win_trades)
        else:
            avg_win = 0
            total_wins = 0

        if loss_trades:
            avg_loss = np.mean([t["profit"] for t in loss_trades])
            total_losses = abs(sum(t["profit"] for t in loss_trades))
        else:
            avg_loss = 0
            total_losses = 0

        # Sum-based Profit Factor (industry standard, not avg-based)
        profit_factor = total_wins / total_losses if total_losses > 0 else 0

        # Sortino 比率
        downside_returns = returns[returns < 0]
        if downside_returns.std() > 0:
            sortino_ratio = returns.mean() / downside_returns.std() * np.sqrt(252)
        else:
            sortino_ratio = 0.0

        # 回测速度
        elapsed = time.time() - start_time
        ticks_per_second = len(equity_curve) / elapsed if elapsed > 0 else 0

        metrics = {
            "total_return": total_return,
            "annualized_return": annualized_return,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
            "max_drawdown": max_drawdown,
            "win_rate": win_rate,
            "total_trades": len(trades),
            "closed_trades": len(closed_trades),
            "win_trades": len(win_trades),
            "loss_trades": len(loss_trades),
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "total_wins": total_wins,
            "total_losses": total_losses,
            "profit_factor": profit_factor,
            "final_equity": equity_series.iloc[-1],
            "ticks_per_second": ticks_per_second,
            "elapsed_time": elapsed,
        }

        return metrics

    def generate_report(self, result: Dict[str, Any]) -> str:
        """生成回测报告"""
        report = []
        report.append("="*60)
        report.append(f"Backtest Report: {result['backtest_id']}")
        report.append("="*60)
        report.append(f"\nStrategy: {result['strategy_id']} ({result['strategy_type']})")
        report.append(f"Initial Capital: ${self.initial_capital:,.2f}")
        report.append(f"Final Equity: ${result['final_equity']:,.2f}")
        report.append(f"Total Return: {result['total_return']:.2%}")

        metrics = result["metrics"]
        report.append(f"\n--- Performance Metrics ---")
        report.append(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        report.append(f"Sortino Ratio: {metrics['sortino_ratio']:.2f}")
        report.append(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
        report.append(f"Win Rate: {metrics['win_rate']:.2%}")
        report.append(f"Profit Factor: {metrics['profit_factor']:.2f}")

        report.append(f"\n--- Trading Statistics ---")
        report.append(f"Total Trades: {metrics['total_trades']}")
        report.append(f"Win Trades: {metrics['win_trades']}")
        report.append(f"Loss Trades: {metrics['loss_trades']}")
        report.append(f"Average Win: ${metrics['avg_win']:.2f}")
        report.append(f"Average Loss: ${metrics['avg_loss']:.2f}")

        report.append(f"\n--- Performance ---")
        report.append(f"Ticks/Second: {metrics['ticks_per_second']:.0f}")
        report.append(f"Elapsed Time: {metrics['elapsed_time']:.2f}s")

        report.append("\n" + "="*60)

        return "\n".join(report)
