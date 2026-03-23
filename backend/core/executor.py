import asyncio
import inspect
import logging
import time
from typing import Callable, Dict, List, Optional

try:
    from backend.core.risk_manager import RiskGuard
    from backend.core.trade_logger import SubMillisecondLogger
    from backend.core.investment_board import AgenticInvestmentBoard
    from backend.execution.paper_broker import PaperBroker
except ImportError:
    from core.risk_manager import RiskGuard
    from core.trade_logger import SubMillisecondLogger
    from core.investment_board import AgenticInvestmentBoard
    from execution.paper_broker import PaperBroker

logger = logging.getLogger("TradeExecutor")


class TradeExecutor:
    def __init__(
        self,
        exchange_client,
        risk_guard: RiskGuard,
        paper_broker: Optional[PaperBroker] = None,
        report_callback: Optional[Callable[[Dict[str, object]], object]] = None,
        execution_mode: str = "paper",
        live_trading_enabled: bool = False,
        min_order_notional_usd: float = 10.0,
        min_order_amount_btc: float = 0.0001,
    ):
        self.exchange = exchange_client
        self.risk = risk_guard
        self.paper_broker = paper_broker or PaperBroker(initial_balance=risk_guard.current_capital)
        self.report_callback = report_callback
        self.execution_mode = execution_mode
        self.live_trading_enabled = live_trading_enabled
        self.min_order_notional_usd = min_order_notional_usd
        self.min_order_amount_btc = min_order_amount_btc
        self.trade_logger = SubMillisecondLogger()
        self.investment_board = AgenticInvestmentBoard()
        self.simulated_order_margin = 1000.0
        self.tick_size = 0.1
        self.order_timeout_sec = 0.25
        self.max_reprice_attempts = 1
        self.latest_orderbook: Dict[str, object] = {"bids": [], "asks": []}
        self.order_reprice_counts: Dict[str, int] = {}
        self.order_timeout_deadlines: Dict[str, float] = {}
        self.execution_context: Dict[str, object] = {
            "execution_mode": self.execution_mode,
            "live_trading_enabled": self.live_trading_enabled,
            "deployment_profile": "conservative",
            "execution_regime": "baseline",
            "fill_ratio_per_tick": self.paper_broker.fill_ratio_per_tick,
            "order_timeout_sec": self.order_timeout_sec,
            "max_reprice_attempts": self.max_reprice_attempts,
            "min_order_notional_usd": self.min_order_notional_usd,
            "min_order_amount_btc": self.min_order_amount_btc,
        }

    async def execute_trade(
        self,
        signal_score: float,
        current_price: float,
        orderbook: dict,
        explanation: str,
        rationale: str = "",
    ) -> List[Dict[str, object]]:
        side = "buy" if signal_score > 0 else "sell"
        logger.info("Signal %.4f -> %s | %s", signal_score, side.upper(), explanation)

        if self.risk.check_kill_switch(0.0):
            return []

        if self.execution_mode == "live" and not self.live_trading_enabled:
            self.trade_logger.log_decision(
                time.time(),
                current_price,
                signal_score,
                "REJECTED_LIVE_KILL_SWITCH",
                0.0,
                "Live execution blocked because LIVE_TRADING_ENABLED is false",
                orderbook,
            )
            return []

        margin_required = self.risk.calculate_kelly_position_size(
            win_rate=0.55,
            win_loss_ratio=1.5,
            signal_confidence=signal_score,
        )
        margin_required = max(margin_required, self.simulated_order_margin * min(abs(signal_score), 1.0))

        min_notional = max(10.0, self.min_order_notional_usd)
        if margin_required < min_notional:
            logger.info("Signal ignored because target notional %.2f is below minimum %.2f.", margin_required, min_notional)
            self.trade_logger.log_decision(
                time.time(),
                current_price,
                signal_score,
                "REJECTED_MIN_NOTIONAL",
                margin_required,
                f"Target notional below minimum threshold {min_notional:.2f} USD",
                orderbook,
            )
            return []

        if not self.risk.check_pre_trade_limits(margin_required):
            self.trade_logger.log_decision(
                time.time(),
                current_price,
                signal_score,
                "REJECTED_FUNDS",
                margin_required,
                "Risk pre-trade limits exceeded",
                orderbook,
            )
            return []

        if not self.risk.check_fat_finger(current_price, current_price):
            self.trade_logger.log_decision(
                time.time(),
                current_price,
                signal_score,
                "REJECTED_FAT_FINGER",
                0.0,
                "Risk fat finger intercepted",
                orderbook,
            )
            return []

        board_decision = await self.investment_board.hold_meeting(
            {
                "signal_score": signal_score,
                "proposed_action": side.upper(),
                "volatility": 0.05,
                "current_drawdown": max(
                    (self.risk.initial_capital - self.risk.current_capital) / self.risk.initial_capital,
                    0.0,
                ),
                "ai_sentiment_score": 0.0,
                "explanation": explanation,
                "rationale": rationale,
            }
        )
        if board_decision.get("final_decision") == "VETO":
            self.trade_logger.log_decision(
                time.time(),
                current_price,
                signal_score,
                "REJECTED_BOARD_VETO",
                0.0,
                board_decision.get("meeting_minutes", "board veto"),
                orderbook,
            )
            return []

        if not orderbook.get("bids") or not orderbook.get("asks"):
            self.trade_logger.log_decision(
                time.time(),
                current_price,
                signal_score,
                "REJECTED_NO_ORDERBOOK",
                0.0,
                "Execution requires non-empty orderbook data",
                orderbook,
            )
            return []

        order_price = self._compute_limit_price(side=side, orderbook=orderbook, fallback_price=current_price)
        reference_price = self._mid_price(orderbook) or current_price
        if not (
            self.risk.check_fat_finger(order_price, reference_price)
            and self.risk.check_fat_finger(order_price, current_price)
        ):
            self.trade_logger.log_decision(
                time.time(),
                current_price,
                signal_score,
                "REJECTED_FAT_FINGER",
                0.0,
                "Order price deviates materially from live market references",
                orderbook,
            )
            return []

        target_amount = self._determine_target_amount(
            side=side,
            current_price=current_price,
            margin_required=margin_required,
        )
        if target_amount < self.min_order_amount_btc:
            self.trade_logger.log_decision(
                time.time(),
                current_price,
                signal_score,
                "REJECTED_MIN_ORDER_AMOUNT",
                margin_required,
                f"Target amount below minimum threshold {self.min_order_amount_btc:.8f} BTC",
                orderbook,
            )
            return []

        self.trade_logger.log_decision(
            timestamp=time.time(),
            price=current_price,
            signal_score=signal_score,
            action=side.upper(),
            order_size_usd=margin_required,
            rationale=rationale or explanation,
            orderbook_snapshot=orderbook,
        )

        reports = self.paper_broker.submit_limit_order(
            symbol="BTC/USDT",
            side=side,
            price=order_price,
            amount=target_amount,
            orderbook=orderbook,
            post_only=True,
        )

        for report in reports:
            if report.get("event_type") == "accepted":
                self._register_order_lifecycle(report["order"]["order_id"], reprice_count=0)

        await self._publish_reports(
            reports,
            current_price=current_price,
            signal_score=signal_score,
            explanation=explanation,
            rationale=rationale,
        )

        return reports

    def _determine_target_amount(self, *, side: str, current_price: float, margin_required: float) -> float:
        target_amount = margin_required / current_price
        net_position = float(self.paper_broker.position.get("net_amount", 0.0))
        if side == "sell" and net_position > 0:
            return net_position
        if side == "buy" and net_position < 0:
            return abs(net_position)
        return target_amount

    def _compute_limit_price(self, *, side: str, orderbook: dict, fallback_price: float) -> float:
        bids = orderbook.get("bids", [])
        asks = orderbook.get("asks", [])
        best_bid = float(bids[0][0]) if bids else fallback_price
        best_ask = float(asks[0][0]) if asks else fallback_price
        if side == "buy":
            return best_bid if best_bid < best_ask else max(fallback_price - self.tick_size, self.tick_size)
        return best_ask if best_ask > best_bid else max(fallback_price + self.tick_size, self.tick_size)

    async def reconcile_open_orders(
        self,
        *,
        orderbook: dict,
        current_price: Optional[float] = None,
    ) -> List[Dict[str, object]]:
        self.latest_orderbook = orderbook or {"bids": [], "asks": []}
        fallback_price = current_price if current_price is not None else self._mid_price(self.latest_orderbook)
        extra_reports: List[Dict[str, object]] = []
        for order in self.paper_broker.get_open_orders():
            active_order = order
            timeout_reports = self.paper_broker.process_orderbook_update(active_order.order_id, self.latest_orderbook, post_only=True)
            extra_reports.extend(timeout_reports)

            active_order = self.paper_broker.get_order(active_order.order_id)
            if not active_order or active_order.status not in {"OPEN", "PARTIALLY_FILLED"}:
                continue
            if timeout_reports:
                self.order_timeout_deadlines[active_order.order_id] = time.time() + self.order_timeout_sec

            timeout_deadline = self.order_timeout_deadlines.get(
                active_order.order_id,
                active_order.updated_at + self.order_timeout_sec,
            )
            if time.time() < timeout_deadline:
                continue

            reprice_count = self.order_reprice_counts.get(active_order.order_id, 0)
            if reprice_count >= self.max_reprice_attempts:
                cancel_reports = self.paper_broker.cancel_order(active_order.order_id, reason="timeout_cancel")
                extra_reports.extend(cancel_reports)
                self._clear_order_lifecycle(active_order.order_id)
                continue

            replacement_price = self._compute_limit_price(
                side=active_order.side,
                orderbook=self.latest_orderbook,
                fallback_price=fallback_price,
            )
            replace_reports = self.paper_broker.cancel_replace_order(
                order_id=active_order.order_id,
                new_price=replacement_price,
                orderbook=self.latest_orderbook,
                post_only=True,
                reason="timeout_reprice",
            )
            extra_reports.extend(replace_reports)
            self._clear_order_lifecycle(active_order.order_id)
            for report in replace_reports:
                if report.get("event_type") == "accepted":
                    self._register_order_lifecycle(report["order"]["order_id"], reprice_count=reprice_count + 1)

        if extra_reports:
            await self._publish_reports(
                extra_reports,
                current_price=fallback_price,
                signal_score=0.0,
                explanation="orderbook_reconcile",
                rationale="continuous_orderbook_reconcile",
            )
        return extra_reports

    async def _publish_reports(
        self,
        reports: List[Dict[str, object]],
        *,
        current_price: float,
        signal_score: float,
        explanation: str,
        rationale: str,
    ) -> None:
        mtm = self.paper_broker.mark_to_market(current_price)
        self.risk.current_capital = mtm["equity"]
        for report in reports:
            order_id = report.get("order", {}).get("order_id")
            status = report.get("order", {}).get("status")
            if order_id:
                lifecycle = self._build_lifecycle_snapshot(order_id)
                if lifecycle:
                    report["lifecycle"] = lifecycle
                if status in {"FILLED", "CANCELED", "REJECTED"}:
                    self._clear_order_lifecycle(order_id)
            report["signal_score"] = report.get("signal_score", signal_score)
            report["explanation"] = report.get("explanation", explanation)
            report["rationale"] = report.get("rationale", rationale)
            report["deployment_profile"] = report.get(
                "deployment_profile", self.execution_context.get("deployment_profile")
            )
            report["execution_regime"] = report.get(
                "execution_regime", self.execution_context.get("execution_regime")
            )
            report["execution_context"] = dict(self.execution_context)
            report["execution_context"]["execution_mode"] = report["execution_context"].get(
                "execution_mode", self.execution_mode
            )
            report["execution_context"]["live_trading_enabled"] = report["execution_context"].get(
                "live_trading_enabled", self.live_trading_enabled
            )
            report["execution_context"]["min_order_notional_usd"] = report["execution_context"].get(
                "min_order_notional_usd", self.min_order_notional_usd
            )
            report["execution_context"]["min_order_amount_btc"] = report["execution_context"].get(
                "min_order_amount_btc", self.min_order_amount_btc
            )
            report["execution_context"]["deployment_profile"] = report["deployment_profile"]
            report["execution_context"]["execution_regime"] = report["execution_regime"]
            report["mark_to_market"] = mtm
            self.trade_logger.log_execution_report(report)
            if self.report_callback:
                callback_result = self.report_callback(report)
                if inspect.isawaitable(callback_result):
                    await callback_result

    @staticmethod
    def _mid_price(orderbook: dict) -> float:
        bids = orderbook.get("bids", [])
        asks = orderbook.get("asks", [])
        if bids and asks:
            return (float(bids[0][0]) + float(asks[0][0])) / 2.0
        if bids:
            return float(bids[0][0])
        if asks:
            return float(asks[0][0])
        return 0.0

    def restore_order_lifecycle(self, lifecycle_state: Dict[str, Dict[str, float]]) -> None:
        self.order_reprice_counts = {}
        self.order_timeout_deadlines = {}
        for order_id, state in lifecycle_state.items():
            if self.paper_broker.get_order(order_id) is None:
                continue
            self.order_reprice_counts[order_id] = int(state.get("reprice_count", 0))
            self.order_timeout_deadlines[order_id] = float(
                state.get("timeout_deadline", time.time() + self.order_timeout_sec)
            )

    def _register_order_lifecycle(self, order_id: str, reprice_count: int) -> None:
        self.order_reprice_counts[order_id] = reprice_count
        self.order_timeout_deadlines[order_id] = time.time() + self.order_timeout_sec

    def _clear_order_lifecycle(self, order_id: str) -> None:
        self.order_reprice_counts.pop(order_id, None)
        self.order_timeout_deadlines.pop(order_id, None)

    def _build_lifecycle_snapshot(self, order_id: str) -> Optional[Dict[str, float]]:
        if order_id not in self.order_reprice_counts and order_id not in self.order_timeout_deadlines:
            return None
        return {
            "reprice_count": int(self.order_reprice_counts.get(order_id, 0)),
            "timeout_deadline": float(self.order_timeout_deadlines.get(order_id, time.time() + self.order_timeout_sec)),
        }
