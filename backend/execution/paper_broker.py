from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class OrderStatus(str, Enum):
    NEW = "NEW"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"


@dataclass
class Fill:
    price: float
    amount: float
    fee: float
    liquidity: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class Order:
    order_id: str
    client_order_id: str
    symbol: str
    side: str
    price: float
    amount: float
    order_type: str
    status: str
    filled_amount: float = 0.0
    remaining_amount: float = 0.0
    avg_fill_price: float = 0.0
    reason: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    fills: List[Fill] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["fills"] = [asdict(fill) for fill in self.fills]
        return payload


class PaperBroker:
    def __init__(
        self,
        initial_balance: float = 100000.0,
        maker_fee_rate: float = 0.0002,
        taker_fee_rate: float = 0.0004,
        fill_ratio_per_tick: float = 0.35,
    ):
        self.initial_balance = initial_balance
        self.cash_balance = initial_balance
        self.maker_fee_rate = maker_fee_rate
        self.taker_fee_rate = taker_fee_rate
        self.fill_ratio_per_tick = fill_ratio_per_tick
        self.orders: Dict[str, Order] = {}
        self.position = {
            "symbol": "BTC/USDT",
            "net_amount": 0.0,
            "avg_entry_price": 0.0,
            "market_value": 0.0,
            "unrealized_pnl": 0.0,
            "realized_pnl": 0.0,
        }
        self.execution_reports: List[Dict[str, object]] = []

    def get_order(self, order_id: str) -> Optional[Order]:
        return self.orders.get(order_id)

    def get_open_orders(self) -> List[Order]:
        return [
            order
            for order in self.orders.values()
            if order.status in {OrderStatus.OPEN.value, OrderStatus.PARTIALLY_FILLED.value}
        ]

    def snapshot(self) -> Dict[str, object]:
        return {
            "initial_balance": self.initial_balance,
            "cash_balance": self.cash_balance,
            "maker_fee_rate": self.maker_fee_rate,
            "taker_fee_rate": self.taker_fee_rate,
            "fill_ratio_per_tick": self.fill_ratio_per_tick,
            "position": dict(self.position),
            "orders": {order_id: order.to_dict() for order_id, order in self.orders.items()},
        }

    def restore(self, snapshot: Dict[str, object]) -> None:
        self.initial_balance = float(snapshot.get("initial_balance", self.initial_balance))
        self.cash_balance = float(snapshot.get("cash_balance", self.cash_balance))
        self.maker_fee_rate = float(snapshot.get("maker_fee_rate", self.maker_fee_rate))
        self.taker_fee_rate = float(snapshot.get("taker_fee_rate", self.taker_fee_rate))
        self.fill_ratio_per_tick = float(snapshot.get("fill_ratio_per_tick", self.fill_ratio_per_tick))

        restored_position = snapshot.get("position", {})
        self.position = {
            "symbol": restored_position.get("symbol", "BTC/USDT"),
            "net_amount": float(restored_position.get("net_amount", 0.0)),
            "avg_entry_price": float(restored_position.get("avg_entry_price", 0.0)),
            "market_value": float(restored_position.get("market_value", 0.0)),
            "unrealized_pnl": float(restored_position.get("unrealized_pnl", 0.0)),
            "realized_pnl": float(restored_position.get("realized_pnl", 0.0)),
        }

        self.orders = {}
        for order_id, order_payload in snapshot.get("orders", {}).items():
            fills = [
                Fill(
                    price=float(fill["price"]),
                    amount=float(fill["amount"]),
                    fee=float(fill["fee"]),
                    liquidity=fill["liquidity"],
                    timestamp=float(fill.get("timestamp", time.time())),
                )
                for fill in order_payload.get("fills", [])
            ]
            self.orders[order_id] = Order(
                order_id=order_payload["order_id"],
                client_order_id=order_payload["client_order_id"],
                symbol=order_payload["symbol"],
                side=order_payload["side"],
                price=float(order_payload["price"]),
                amount=float(order_payload["amount"]),
                order_type=order_payload["order_type"],
                status=order_payload["status"],
                filled_amount=float(order_payload.get("filled_amount", 0.0)),
                remaining_amount=float(order_payload.get("remaining_amount", 0.0)),
                avg_fill_price=float(order_payload.get("avg_fill_price", 0.0)),
                reason=order_payload.get("reason", ""),
                created_at=float(order_payload.get("created_at", time.time())),
                updated_at=float(order_payload.get("updated_at", time.time())),
                fills=fills,
            )

    def submit_limit_order(
        self,
        *,
        symbol: str,
        side: str,
        price: float,
        amount: float,
        orderbook: dict,
        post_only: bool = True,
        client_order_id: Optional[str] = None,
    ) -> List[Dict[str, object]]:
        if amount <= 0 or price <= 0:
            return [self._build_rejected_report(reason="invalid_order", side=side, symbol=symbol, price=price, amount=amount)]

        order = Order(
            order_id=self._new_order_id(),
            client_order_id=client_order_id or self._new_client_order_id(),
            symbol=symbol,
            side=side,
            price=float(price),
            amount=float(amount),
            order_type="limit",
            status=OrderStatus.NEW.value,
            remaining_amount=float(amount),
        )
        self.orders[order.order_id] = order

        reports = [self._update_status(order, OrderStatus.NEW, event_type="accepted")]
        reports.extend(self._process_limit_order(order, orderbook=orderbook, post_only=post_only))
        return reports

    def process_orderbook_update(self, order_id: str, orderbook: dict, post_only: bool = True) -> List[Dict[str, object]]:
        order = self.orders.get(order_id)
        if not order or order.status not in {OrderStatus.OPEN.value, OrderStatus.PARTIALLY_FILLED.value}:
            return []
        return self._process_limit_order(order, orderbook=orderbook, post_only=post_only)

    def cancel_order(self, order_id: str, reason: str = "user_cancel") -> List[Dict[str, object]]:
        order = self.orders.get(order_id)
        if not order or order.status in {OrderStatus.FILLED.value, OrderStatus.CANCELED.value, OrderStatus.REJECTED.value}:
            return []
        return [self._update_status(order, OrderStatus.CANCELED, event_type="canceled", reason=reason)]

    def cancel_replace_order(
        self,
        *,
        order_id: str,
        new_price: float,
        orderbook: dict,
        post_only: bool = True,
        reason: str = "reprice",
    ) -> List[Dict[str, object]]:
        order = self.orders.get(order_id)
        if not order or order.status not in {OrderStatus.OPEN.value, OrderStatus.PARTIALLY_FILLED.value}:
            return []

        reports = self.cancel_order(order_id, reason=reason)
        remaining_amount = max(order.remaining_amount, 0.0)
        if remaining_amount <= 1e-8:
            return reports

        reports.extend(
            self.submit_limit_order(
                symbol=order.symbol,
                side=order.side,
                price=new_price,
                amount=remaining_amount,
                orderbook=orderbook,
                post_only=post_only,
                client_order_id=order.client_order_id,
            )
        )
        return reports

    def mark_to_market(self, current_price: float) -> Dict[str, object]:
        net_amount = self.position["net_amount"]
        avg_entry_price = self.position["avg_entry_price"]
        market_value = net_amount * current_price
        unrealized = (current_price - avg_entry_price) * net_amount if net_amount else 0.0

        self.position["market_value"] = market_value
        self.position["unrealized_pnl"] = unrealized
        equity = self.cash_balance + market_value

        return {
            "cash_balance": round(self.cash_balance, 8),
            "equity": round(equity, 8),
            "market_value": round(market_value, 8),
            "unrealized_pnl": round(unrealized, 8),
            "realized_pnl": round(self.position["realized_pnl"], 8),
            "net_amount": round(net_amount, 8),
            "avg_entry_price": round(avg_entry_price, 8),
        }

    def _process_limit_order(self, order: Order, *, orderbook: dict, post_only: bool) -> List[Dict[str, object]]:
        reports: List[Dict[str, object]] = []
        if order.status in {OrderStatus.FILLED.value, OrderStatus.CANCELED.value, OrderStatus.REJECTED.value}:
            return reports

        best_bid = float(orderbook.get("bids", [[order.price, 0.0]])[0][0]) if orderbook.get("bids") else order.price
        best_ask = float(orderbook.get("asks", [[order.price, 0.0]])[0][0]) if orderbook.get("asks") else order.price

        crosses_spread = (order.side == "buy" and order.price >= best_ask) or (order.side == "sell" and order.price <= best_bid)
        if post_only and crosses_spread:
            next_status = OrderStatus.REJECTED if order.filled_amount <= 0 else OrderStatus.CANCELED
            event_type = "rejected" if order.filled_amount <= 0 else "canceled"
            reports.append(self._update_status(order, next_status, event_type=event_type, reason="post_only_would_cross"))
            return reports

        if order.status not in {OrderStatus.OPEN.value, OrderStatus.PARTIALLY_FILLED.value}:
            reports.append(self._update_status(order, OrderStatus.OPEN, event_type="open"))

        top_book = orderbook.get("asks" if order.side == "buy" else "bids", [])
        top_volume = float(top_book[0][1]) if top_book else 0.0
        if top_volume <= 0:
            return reports

        fill_amount = min(order.remaining_amount, max(top_volume * self.fill_ratio_per_tick, 0.0))
        if fill_amount <= 0:
            return reports

        liquidity = "maker"
        fill_price = order.price
        fee_rate = self.maker_fee_rate
        fee = fill_amount * fill_price * fee_rate
        fill = Fill(price=fill_price, amount=fill_amount, fee=fee, liquidity=liquidity)
        order.fills.append(fill)
        order.filled_amount += fill_amount
        order.remaining_amount = max(order.amount - order.filled_amount, 0.0)
        order.avg_fill_price = self._weighted_average_fill_price(order)
        self._apply_fill_to_account(order.side, fill_price, fill_amount, fee)

        status = OrderStatus.FILLED if order.remaining_amount <= 1e-8 else OrderStatus.PARTIALLY_FILLED
        reports.append(
            self._update_status(
                order,
                status,
                event_type="fill",
                fill=fill,
            )
        )
        return reports

    def _apply_fill_to_account(self, side: str, fill_price: float, fill_amount: float, fee: float) -> None:
        signed_amount = fill_amount if side == "buy" else -fill_amount
        previous_amount = self.position["net_amount"]
        previous_avg = self.position["avg_entry_price"]

        self.cash_balance -= signed_amount * fill_price
        self.cash_balance -= fee

        if previous_amount == 0 or previous_amount * signed_amount > 0:
            new_amount = previous_amount + signed_amount
            total_cost = previous_avg * abs(previous_amount) + fill_price * abs(signed_amount)
            self.position["avg_entry_price"] = total_cost / abs(new_amount) if new_amount else 0.0
            self.position["net_amount"] = new_amount
            return

        closing_amount = min(abs(previous_amount), abs(signed_amount))
        direction = 1 if previous_amount > 0 else -1
        realized = (fill_price - previous_avg) * closing_amount * direction
        self.position["realized_pnl"] += realized

        remaining_amount = previous_amount + signed_amount
        self.position["net_amount"] = remaining_amount
        if remaining_amount == 0:
            self.position["avg_entry_price"] = 0.0
        elif previous_amount * remaining_amount < 0:
            self.position["avg_entry_price"] = fill_price

    def _update_status(
        self,
        order: Order,
        status: OrderStatus,
        *,
        event_type: str,
        reason: str = "",
        fill: Optional[Fill] = None,
    ) -> Dict[str, object]:
        order.status = status.value
        order.updated_at = time.time()
        if reason:
            order.reason = reason

        report = {
            "event_type": event_type,
            "timestamp": order.updated_at,
            "order": order.to_dict(),
            "position": self.mark_to_market(order.avg_fill_price or order.price),
            "reason": order.reason,
        }
        if fill is not None:
            report["fill"] = asdict(fill)

        self.execution_reports.append(report)
        return report

    def _build_rejected_report(self, *, reason: str, side: str, symbol: str, price: float, amount: float) -> Dict[str, object]:
        order = Order(
            order_id=self._new_order_id(),
            client_order_id=self._new_client_order_id(),
            symbol=symbol,
            side=side,
            price=float(price),
            amount=float(amount),
            order_type="limit",
            status=OrderStatus.REJECTED.value,
            reason=reason,
            remaining_amount=float(amount),
        )
        return {
            "event_type": "rejected",
            "timestamp": order.created_at,
            "order": order.to_dict(),
            "position": self.mark_to_market(order.price),
            "reason": reason,
        }

    @staticmethod
    def _weighted_average_fill_price(order: Order) -> float:
        total_amount = sum(fill.amount for fill in order.fills)
        if total_amount <= 0:
            return 0.0
        total_notional = sum(fill.amount * fill.price for fill in order.fills)
        return total_notional / total_amount

    @staticmethod
    def _new_order_id() -> str:
        return f"paper_{uuid.uuid4().hex[:16]}"

    @staticmethod
    def _new_client_order_id() -> str:
        return f"cid_{uuid.uuid4().hex[:20]}"
