import asyncio
import json
import logging
import os

import asyncpg
import redis.asyncio as redis

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | STORAGE | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("ServiceStorage")


class StorageNode:
    def __init__(self):
        self.redis_url = os.getenv("REDIS_URL", "mock://localhost:6379/0")
        self.db_url = os.getenv("DATABASE_URL", "postgres://nexus_quant:secure_password@localhost:5432/nexus_history")
        self._running = False
        self.pool = None
        self.klines_fallback_file = os.path.join(os.path.dirname(__file__), "klines_history.csv")
        self.ledger_fallback_file = os.getenv(
            "EXECUTION_LEDGER_PATH",
            os.path.join(os.path.dirname(__file__), "execution_ledger.jsonl"),
        )

        if self.redis_url.startswith("mock://"):
            from unittest.mock import AsyncMock

            self.redis_client = AsyncMock()
        else:
            self.redis_client = redis.from_url(self.redis_url)

    async def _init_db(self):
        try:
            self.pool = await asyncpg.create_pool(self.db_url)
            async with self.pool.acquire() as conn:
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS klines (
                        time TIMESTAMPTZ NOT NULL,
                        symbol TEXT NOT NULL,
                        open DOUBLE PRECISION,
                        high DOUBLE PRECISION,
                        low DOUBLE PRECISION,
                        close DOUBLE PRECISION,
                        volume DOUBLE PRECISION,
                        ticks INTEGER
                    );
                    """
                )
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS execution_reports (
                        event_id BIGSERIAL PRIMARY KEY,
                        time TIMESTAMPTZ NOT NULL,
                        order_id TEXT NOT NULL,
                        client_order_id TEXT,
                        event_type TEXT NOT NULL,
                        status TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        side TEXT NOT NULL,
                        order_price DOUBLE PRECISION,
                        order_amount DOUBLE PRECISION,
                        filled_amount DOUBLE PRECISION,
                        remaining_amount DOUBLE PRECISION,
                        avg_fill_price DOUBLE PRECISION,
                        fill_price DOUBLE PRECISION,
                        fill_amount DOUBLE PRECISION,
                        fee DOUBLE PRECISION,
                        liquidity TEXT,
                        reason TEXT,
                        signal_score DOUBLE PRECISION,
                        explanation TEXT,
                        rationale TEXT,
                        cash_balance DOUBLE PRECISION,
                        equity DOUBLE PRECISION,
                        market_value DOUBLE PRECISION,
                        unrealized_pnl DOUBLE PRECISION,
                        realized_pnl DOUBLE PRECISION,
                        net_amount DOUBLE PRECISION,
                        avg_entry_price DOUBLE PRECISION,
                        payload JSONB NOT NULL
                    );
                    """
                )
                try:
                    await conn.execute("SELECT create_hypertable('klines', 'time', if_not_exists => TRUE);")
                except Exception:
                    pass
                try:
                    await conn.execute("SELECT create_hypertable('execution_reports', 'time', if_not_exists => TRUE);")
                except Exception:
                    pass
            logger.info("TimescaleDB schema verified.")
        except Exception as e:
            logger.warning("TimescaleDB not reachable: %s. Falling back to local ledger files.", e)
            self.pool = None

    async def _process_market_data_loop(self):
        logger.info("Storage Node subscribing to ingestion streams...")
        pubsub = self.redis_client.pubsub()
        await pubsub.subscribe("nexus:ingestion:market_data")

        self._ensure_kline_fallback_header()
        async for message in pubsub.listen():
            if message["type"] != "message":
                continue
            try:
                payload = json.loads(message["data"])
                await self._persist_market_data(payload)
            except Exception as e:
                logger.error("Market data storage error: %s", e)

    async def _process_execution_reports_loop(self):
        logger.info("Storage Node subscribing to execution reports...")
        pubsub = self.redis_client.pubsub()
        await pubsub.subscribe("nexus:execution:reports")

        self._ensure_ledger_fallback_file()
        async for message in pubsub.listen():
            if message["type"] != "message":
                continue
            try:
                report = json.loads(message["data"])
                await self._persist_execution_report(report)
            except Exception as e:
                logger.error("Execution report storage error: %s", e)

    async def _persist_market_data(self, payload: dict):
        ohlcv = payload.get("ohlcv", {})
        if not ohlcv:
            return

        ts = ohlcv.get("timestamp_ms", 0) / 1000.0
        if self.pool:
            async with self.pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO klines (time, symbol, open, high, low, close, volume, ticks)
                    VALUES (to_timestamp($1), $2, $3, $4, $5, $6, $7, $8)
                    """,
                    ts,
                    "BTC/USDT",
                    ohlcv["open"],
                    ohlcv["high"],
                    ohlcv["low"],
                    ohlcv["close"],
                    ohlcv["volume"],
                    ohlcv["ticks"],
                )
            return

        with open(self.klines_fallback_file, "a", encoding="utf-8") as f:
            line = f"{ts},BTC/USDT,{ohlcv['open']},{ohlcv['high']},{ohlcv['low']},{ohlcv['close']},{ohlcv['volume']},{ohlcv['ticks']}\n"
            f.write(line)

    async def _persist_execution_report(self, report: dict):
        if self.pool:
            await self._insert_execution_report_db(report)
            return
        self._append_execution_report_file(report)

    async def _insert_execution_report_db(self, report: dict):
        order = report.get("order", {})
        fill = report.get("fill", {})
        position = report.get("position", {})

        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO execution_reports (
                    time, order_id, client_order_id, event_type, status, symbol, side,
                    order_price, order_amount, filled_amount, remaining_amount, avg_fill_price,
                    fill_price, fill_amount, fee, liquidity, reason,
                    signal_score, explanation, rationale,
                    cash_balance, equity, market_value, unrealized_pnl, realized_pnl, net_amount, avg_entry_price,
                    payload
                )
                VALUES (
                    to_timestamp($1), $2, $3, $4, $5, $6, $7,
                    $8, $9, $10, $11, $12,
                    $13, $14, $15, $16, $17,
                    $18, $19, $20,
                    $21, $22, $23, $24, $25, $26, $27,
                    $28::jsonb
                )
                """,
                report.get("timestamp", 0.0),
                order.get("order_id"),
                order.get("client_order_id"),
                report.get("event_type"),
                order.get("status"),
                order.get("symbol"),
                order.get("side"),
                order.get("price"),
                order.get("amount"),
                order.get("filled_amount"),
                order.get("remaining_amount"),
                order.get("avg_fill_price"),
                fill.get("price"),
                fill.get("amount"),
                fill.get("fee"),
                fill.get("liquidity"),
                report.get("reason"),
                report.get("signal_score"),
                report.get("explanation"),
                report.get("rationale"),
                position.get("cash_balance"),
                position.get("equity"),
                position.get("market_value"),
                position.get("unrealized_pnl"),
                position.get("realized_pnl"),
                position.get("net_amount"),
                position.get("avg_entry_price"),
                json.dumps(report),
            )

    def _append_execution_report_file(self, report: dict):
        self._ensure_ledger_fallback_file()
        with open(self.ledger_fallback_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(self._build_ledger_entry(report)) + "\n")

    def _build_ledger_entry(self, report: dict) -> dict:
        order = report.get("order", {})
        fill = report.get("fill", {})
        position = report.get("position", {})
        execution_context = report.get("execution_context", {})
        return {
            "timestamp": report.get("timestamp"),
            "event_type": report.get("event_type"),
            "order_id": order.get("order_id"),
            "client_order_id": order.get("client_order_id"),
            "status": order.get("status"),
            "symbol": order.get("symbol"),
            "side": order.get("side"),
            "order_price": order.get("price"),
            "order_amount": order.get("amount"),
            "filled_amount": order.get("filled_amount"),
            "remaining_amount": order.get("remaining_amount"),
            "avg_fill_price": order.get("avg_fill_price"),
            "fill_price": fill.get("price"),
            "fill_amount": fill.get("amount"),
            "fee": fill.get("fee"),
            "liquidity": fill.get("liquidity"),
            "reason": report.get("reason"),
            "signal_score": report.get("signal_score"),
            "explanation": report.get("explanation"),
            "rationale": report.get("rationale"),
            "execution_mode": report.get("execution_mode") or execution_context.get("execution_mode"),
            "live_trading_enabled": report.get("live_trading_enabled", execution_context.get("live_trading_enabled")),
            "deployment_profile": report.get("deployment_profile"),
            "execution_regime": report.get("execution_regime"),
            "fill_ratio_per_tick": execution_context.get("fill_ratio_per_tick"),
            "order_timeout_sec": execution_context.get("order_timeout_sec"),
            "max_reprice_attempts": execution_context.get("max_reprice_attempts"),
            "min_order_notional_usd": execution_context.get("min_order_notional_usd"),
            "min_order_amount_btc": execution_context.get("min_order_amount_btc"),
            "champion_candidate_mode": execution_context.get("champion_candidate_mode"),
            "champion_candidate_active": execution_context.get("champion_candidate_active"),
            "champion_candidate_id": execution_context.get("champion_candidate_id"),
            "champion_strategy_type": execution_context.get("champion_strategy_type"),
            "champion_best_preferred_regime": execution_context.get("champion_best_preferred_regime"),
            "champion_global_status": execution_context.get("champion_global_status"),
            "champion_family_fit_status": execution_context.get("champion_family_fit_status"),
            "execution_context": execution_context,
            "position": position,
            "payload": report,
        }

    def _ensure_kline_fallback_header(self):
        if os.path.exists(self.klines_fallback_file):
            return
        with open(self.klines_fallback_file, "w", encoding="utf-8") as f:
            f.write("time,symbol,open,high,low,close,volume,ticks\n")

    def _ensure_ledger_fallback_file(self):
        if not os.path.exists(self.ledger_fallback_file):
            with open(self.ledger_fallback_file, "a", encoding="utf-8"):
                pass

    async def start(self):
        self._running = True
        logger.info("Starting Storage Microservice...")
        await self._init_db()
        await asyncio.gather(
            self._process_market_data_loop(),
            self._process_execution_reports_loop(),
        )


if __name__ == "__main__":
    node = StorageNode()
    try:
        asyncio.run(node.start())
    except KeyboardInterrupt:
        logger.info("Storage Node shutting down.")
