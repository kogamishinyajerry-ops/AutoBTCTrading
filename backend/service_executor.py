import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Optional

import aiohttp
import redis.asyncio as redis

from core.executor import TradeExecutor
from core.risk_manager import RiskGuard
from execution.paper_broker import PaperBroker
from execution.ledger_replay import restore_broker_from_ledger, restore_executor_lifecycle_from_ledger

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | EXECUTOR | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("ServiceExecutor")


class ExecutionNode:
    def __init__(self):
        self.redis_url = os.getenv("REDIS_URL", "mock://localhost:6379/0")
        self.execution_mode = os.getenv("EXECUTION_MODE", "paper")
        self.live_trading_enabled = os.getenv("LIVE_TRADING_ENABLED", "false").lower() == "true"
        self.min_order_notional_usd = float(os.getenv("MIN_ORDER_NOTIONAL_USD", "10"))
        self.min_order_amount_btc = float(os.getenv("MIN_ORDER_AMOUNT_BTC", "0.0001"))
        default_ledger_name = {
            "shadow": os.path.join("reports", "daily", "shadow_execution_ledger.jsonl"),
            "live": os.path.join("reports", "daily", "live_execution_ledger.jsonl"),
        }.get(self.execution_mode, "execution_ledger.jsonl")
        self.ledger_path = os.getenv(
            "EXECUTION_LEDGER_PATH",
            os.path.join(os.path.dirname(__file__), default_ledger_name),
        )
        self.replay_grid_report_path = os.getenv(
            "REPLAY_GRID_REPORT_PATH",
            os.path.join(os.path.dirname(__file__), "reports", "daily", "latest_replay_grid_report.json"),
        )
        self.runtime_alert_log_path = os.getenv(
            "RUNTIME_ALERT_LOG_PATH",
            os.path.join(os.path.dirname(__file__), "logs", "runtime_alerts.jsonl"),
        )
        self.champion_candidate_path = os.getenv(
            "CHAMPION_CANDIDATE_PATH",
            os.path.join(os.path.dirname(__file__), "model_registry", "current_champion_candidate.json"),
        )
        self.deployment_profile = os.getenv("DEPLOYMENT_PROFILE", "conservative")
        self.execution_regime = os.getenv("EXECUTION_REGIME", "baseline")
        self.champion_deployment_mode = os.getenv("CHAMPION_DEPLOYMENT_MODE", "disabled")
        self.champion_use_preferred_regime = os.getenv("CHAMPION_USE_PREFERRED_REGIME", "false").lower() == "true"
        self.champion_candidate: Optional[dict] = self._load_champion_candidate()
        self.champion_baseline_probe_warmup_sec = float(os.getenv("CHAMPION_BASELINE_PROBE_WARMUP_SEC", "120"))
        self.champion_baseline_probe_duration_sec = float(os.getenv("CHAMPION_BASELINE_PROBE_DURATION_SEC", "90"))
        self._champion_validation_started_at = time.time()
        self._champion_baseline_probe_started_at: Optional[float] = None
        self._champion_baseline_probe_completed = False
        self.baseline_alert_streak_threshold = int(os.getenv("BASELINE_ALERT_STREAK_THRESHOLD", "1"))
        self.baseline_alert_cooldown_sec = float(os.getenv("BASELINE_ALERT_COOLDOWN_SEC", "60"))
        self._baseline_degradation_streak = 0
        self._last_baseline_alert_signature: Optional[str] = None
        self._last_baseline_alert_ts = 0.0
        self._running = False
        if self.redis_url.startswith("mock://"):
            from unittest.mock import AsyncMock

            self.redis_client = AsyncMock()
        else:
            self.redis_client = redis.from_url(self.redis_url)

        self.risk_guard = RiskGuard()
        self.paper_broker = PaperBroker(initial_balance=self.risk_guard.current_capital)
        self._restore_paper_account_state()
        self.executor = TradeExecutor(
            exchange_client=None,
            risk_guard=self.risk_guard,
            paper_broker=self.paper_broker,
            report_callback=self._publish_execution_report,
            execution_mode=self.execution_mode,
            live_trading_enabled=self.live_trading_enabled,
            min_order_notional_usd=self.min_order_notional_usd,
            min_order_amount_btc=self.min_order_amount_btc,
        )
        self._sync_execution_context()
        self._apply_replay_recommendation(profile=self.deployment_profile, regime=self.execution_regime)
        self._apply_champion_candidate_policy()
        self._restore_open_order_monitoring_state()
        self.is_halted = False
        self.risk_guard.alert_callback = self.send_telegram_alert

    def _sync_execution_context(self) -> None:
        champion_context = self._build_champion_execution_context()
        self.executor.execution_context = {
            "execution_mode": self.execution_mode,
            "live_trading_enabled": self.live_trading_enabled,
            "deployment_profile": self.deployment_profile,
            "execution_regime": self.execution_regime,
            "fill_ratio_per_tick": self.paper_broker.fill_ratio_per_tick,
            "order_timeout_sec": self.executor.order_timeout_sec,
            "max_reprice_attempts": self.executor.max_reprice_attempts,
            "min_order_notional_usd": self.min_order_notional_usd,
            "min_order_amount_btc": self.min_order_amount_btc,
            **champion_context,
        }

    def _load_champion_candidate(self) -> Optional[dict]:
        if not os.path.exists(self.champion_candidate_path):
            return None
        try:
            with open(self.champion_candidate_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception as e:
            logger.error("Failed to load champion candidate snapshot: %s", e)
            return None

    def _build_champion_execution_context(self) -> dict:
        if not self.champion_candidate:
            return {
                "champion_candidate_mode": self.champion_deployment_mode,
                "champion_candidate_active": False,
            }
        snapshot = self.champion_candidate.get("validation_snapshot") or {}
        family_summary = snapshot.get("family_summary") or {}
        candidate_context = self.champion_candidate.get("candidate_context") or {}
        return {
            "champion_candidate_mode": self.champion_deployment_mode,
            "champion_candidate_active": self.champion_deployment_mode != "disabled",
            "champion_candidate_id": self.champion_candidate.get("candidate_id"),
            "champion_promotion_stage": self.champion_candidate.get("promotion_stage"),
            "champion_strategy_type": candidate_context.get("best_strategy"),
            "champion_best_preferred_regime": family_summary.get("best_preferred_regime"),
            "champion_global_status": snapshot.get("global_status", snapshot.get("status")),
            "champion_family_fit_status": snapshot.get("family_fit_status", snapshot.get("status")),
            "champion_baseline_probe_active": self._champion_baseline_probe_started_at is not None
            and not self._champion_baseline_probe_completed,
            "champion_baseline_probe_completed": self._champion_baseline_probe_completed,
        }

    def _maybe_apply_champion_baseline_probe(self) -> bool:
        if self.champion_deployment_mode != "validation_only" or not self.champion_candidate:
            return False
        if not self.champion_use_preferred_regime:
            return False
        if self.champion_baseline_probe_duration_sec <= 0:
            return False

        now = time.time()
        if self._champion_baseline_probe_completed:
            return False

        if self._champion_baseline_probe_started_at is not None:
            if now - self._champion_baseline_probe_started_at < self.champion_baseline_probe_duration_sec:
                if self.execution_regime != "baseline":
                    profile = str(self.champion_candidate.get("deployment_profile", self.deployment_profile))
                    self._apply_replay_recommendation(profile=profile, regime="baseline")
                return True
            self._champion_baseline_probe_started_at = None
            self._champion_baseline_probe_completed = True
            return False

        if now - self._champion_validation_started_at >= self.champion_baseline_probe_warmup_sec:
            self._champion_baseline_probe_started_at = now
            profile = str(self.champion_candidate.get("deployment_profile", self.deployment_profile))
            self._apply_replay_recommendation(profile=profile, regime="baseline")
            logger.info(
                "Starting champion baseline probe for %.1fs after %.1fs warmup.",
                self.champion_baseline_probe_duration_sec,
                self.champion_baseline_probe_warmup_sec,
            )
            return True
        return False

    def _apply_champion_candidate_policy(self) -> None:
        if self.champion_deployment_mode != "validation_only" or not self.champion_candidate:
            self._sync_execution_context()
            return
        snapshot = self.champion_candidate.get("validation_snapshot") or {}
        if snapshot.get("global_status", snapshot.get("status")) != "passed":
            self._sync_execution_context()
            return
        if self._maybe_apply_champion_baseline_probe():
            self._sync_execution_context()
            return
        if self.champion_use_preferred_regime:
            family_summary = snapshot.get("family_summary") or {}
            preferred_regime = family_summary.get("best_preferred_regime")
            profile = str(self.champion_candidate.get("deployment_profile", self.deployment_profile))
            if preferred_regime:
                self._apply_replay_recommendation(profile=profile, regime=str(preferred_regime))
        self._sync_execution_context()

    def _load_replay_grid_report(self) -> dict:
        if not os.path.exists(self.replay_grid_report_path):
            logger.warning("Replay grid report not found at %s", self.replay_grid_report_path)
            return {}
        try:
            with open(self.replay_grid_report_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error("Failed to load replay grid report: %s", e)
            return {}

    def _lookup_replay_recommendation(self, *, profile: str, regime: str) -> Optional[dict]:
        payload = self._load_replay_grid_report()
        recommendations = payload.get("recommendations") or {}
        for item in recommendations.get(profile, []):
            if item.get("regime") == regime:
                return item
        return None

    def _apply_replay_recommendation(self, *, profile: str, regime: str) -> bool:
        recommendation = self._lookup_replay_recommendation(profile=profile, regime=regime)
        if not recommendation:
            logger.warning(
                "No replay recommendation found for profile=%s regime=%s at %s",
                profile,
                regime,
                self.replay_grid_report_path,
            )
            return False

        params = recommendation.get("recommended_parameters") or {}
        if "fill_ratio_per_tick" in params:
            self.paper_broker.fill_ratio_per_tick = float(params["fill_ratio_per_tick"])
        if "order_timeout_sec" in params:
            self.executor.order_timeout_sec = float(params["order_timeout_sec"])
        if "max_reprice_attempts" in params:
            self.executor.max_reprice_attempts = int(params["max_reprice_attempts"])

        self.deployment_profile = profile
        self.execution_regime = regime
        self._sync_execution_context()
        logger.info(
            "Applied replay recommendation profile=%s regime=%s | fill_ratio=%.2f timeout=%.2f reprices=%d",
            profile,
            regime,
            self.paper_broker.fill_ratio_per_tick,
            self.executor.order_timeout_sec,
            self.executor.max_reprice_attempts,
        )
        return True

    def _apply_execution_config(self, config: dict) -> None:
        profile = str(config.get("deployment_profile", self.deployment_profile))
        regime = str(config.get("execution_regime", self.execution_regime))

        if "replay_grid_report_path" in config:
            self.replay_grid_report_path = str(config["replay_grid_report_path"])
        if "champion_candidate_path" in config:
            self.champion_candidate_path = str(config["champion_candidate_path"])
            self.champion_candidate = self._load_champion_candidate()
        if "executionMode" in config:
            self.execution_mode = str(config["executionMode"])
            self.executor.execution_mode = self.execution_mode
        if "liveTradingEnabled" in config:
            self.live_trading_enabled = bool(config["liveTradingEnabled"])
            self.executor.live_trading_enabled = self.live_trading_enabled
        if "championDeploymentMode" in config:
            self.champion_deployment_mode = str(config["championDeploymentMode"])
        if "championUsePreferredRegime" in config:
            self.champion_use_preferred_regime = bool(config["championUsePreferredRegime"])

        if (
            "deployment_profile" in config
            or "execution_regime" in config
            or "replay_grid_report_path" in config
        ):
            self._apply_replay_recommendation(profile=profile, regime=regime)

        if "fillRatioPerTick" in config:
            self.paper_broker.fill_ratio_per_tick = float(config["fillRatioPerTick"])
            logger.info("Updated paper broker fill ratio to %.2f", self.paper_broker.fill_ratio_per_tick)
        if "orderTimeoutSec" in config:
            self.executor.order_timeout_sec = float(config["orderTimeoutSec"])
            logger.info("Updated order timeout to %.3f sec", self.executor.order_timeout_sec)
        if "maxRepriceAttempts" in config:
            self.executor.max_reprice_attempts = int(config["maxRepriceAttempts"])
            logger.info("Updated max reprice attempts to %d", self.executor.max_reprice_attempts)
        if "minOrderNotionalUsd" in config:
            self.min_order_notional_usd = float(config["minOrderNotionalUsd"])
            self.executor.min_order_notional_usd = self.min_order_notional_usd
            logger.info("Updated minimum order notional to %.2f USD", self.min_order_notional_usd)
        if "minOrderAmountBtc" in config:
            self.min_order_amount_btc = float(config["minOrderAmountBtc"])
            self.executor.min_order_amount_btc = self.min_order_amount_btc
            logger.info("Updated minimum order amount to %.8f BTC", self.min_order_amount_btc)
        self._apply_champion_candidate_policy()
        self._sync_execution_context()

    def _restore_paper_account_state(self):
        if not os.path.exists(self.ledger_path):
            return
        self.paper_broker = restore_broker_from_ledger(self.ledger_path, self.paper_broker)
        mark = self.paper_broker.mark_to_market(self.paper_broker.position["avg_entry_price"] or 0.0)
        self.risk_guard.current_capital = mark["equity"]
        logger.info(
            "Restored paper account from ledger: equity=%.2f net_amount=%.6f",
            mark["equity"],
            mark["net_amount"],
        )

    def _restore_open_order_monitoring_state(self):
        if not os.path.exists(self.ledger_path):
            return
        lifecycle_state = restore_executor_lifecycle_from_ledger(self.ledger_path)
        self.executor.restore_order_lifecycle(lifecycle_state)
        if lifecycle_state:
            logger.info("Restored %d open-order lifecycle entries from ledger.", len(lifecycle_state))

    async def send_telegram_alert(self, message: str):
        token = os.environ.get("TELEGRAM_BOT_TOKEN")
        chat_id = os.environ.get("TELEGRAM_CHAT_ID")
        if not token or not chat_id:
            return

        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {"chat_id": chat_id, "text": f"[NEXUS-BTC ALERT]\n\n{message}"}
        try:
            async with aiohttp.ClientSession() as session:
                await session.post(url, json=payload, timeout=5)
        except Exception as e:
            logger.error("Telegram push failed: %s", e)

    def _append_runtime_alert_log(self, event: dict) -> None:
        try:
            log_dir = os.path.dirname(self.runtime_alert_log_path)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            with open(self.runtime_alert_log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event) + "\n")
        except Exception as e:
            logger.error("Failed to append runtime alert log: %s", e)

    async def _publish_execution_report(self, report: dict):
        try:
            await self.redis_client.publish("nexus:execution:reports", json.dumps(report))
            await self._maybe_send_baseline_execution_alert(report)
        except Exception as e:
            logger.error("Failed to publish execution report: %s", e)

    async def _maybe_send_baseline_execution_alert(self, report: dict) -> None:
        context = report.get("execution_context") or {}
        profile = report.get("deployment_profile") or context.get("deployment_profile")
        regime = report.get("execution_regime") or context.get("execution_regime")
        lifecycle = report.get("lifecycle") or {}
        reason = report.get("reason") or ""
        reprice_count = int(lifecycle.get("reprice_count", 0))
        is_degraded = (
            profile == "conservative"
            and regime == "baseline"
            and (reason == "timeout_reprice" or reprice_count > 0)
        )

        if not is_degraded:
            if profile == "conservative" and regime == "baseline":
                self._baseline_degradation_streak = 0
                self._last_baseline_alert_signature = None
            return

        self._baseline_degradation_streak += 1
        if self._baseline_degradation_streak < self.baseline_alert_streak_threshold:
            return

        signature = "|".join(
            [
                str(report.get("order_id") or report.get("payload", {}).get("order", {}).get("order_id") or "unknown"),
                str(reason),
                str(reprice_count),
            ]
        )
        if signature == self._last_baseline_alert_signature:
            return
        now_ts = time.time()
        if self._last_baseline_alert_ts > 0.0 and (now_ts - self._last_baseline_alert_ts) < self.baseline_alert_cooldown_sec:
            return

        self._last_baseline_alert_signature = signature
        self._last_baseline_alert_ts = now_ts
        alert_event = {
            "ts": now_ts,
            "dt": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
            "type": "runtime_baseline_alert",
            "deployment_profile": profile,
            "execution_regime": regime,
            "order_id": report.get("order_id") or report.get("payload", {}).get("order", {}).get("order_id"),
            "reason": reason or "n/a",
            "reprice_count": reprice_count,
            "baseline_alert_streak_threshold": self.baseline_alert_streak_threshold,
            "baseline_alert_cooldown_sec": self.baseline_alert_cooldown_sec,
            "execution_context": context,
        }
        self._append_runtime_alert_log(alert_event)
        message = "\n".join(
            [
                "Immediate baseline execution alert",
                "Conservative baseline degraded to reprice-active path during runtime.",
                f"Order ID: {report.get('order_id') or report.get('payload', {}).get('order', {}).get('order_id')}",
                f"Reason: {reason or 'n/a'}",
                f"Reprice Count: {reprice_count}",
                f"Alert Cooldown Sec: {self.baseline_alert_cooldown_sec}",
                f"Fill Ratio: {context.get('fill_ratio_per_tick')}",
                f"Order Timeout Sec: {context.get('order_timeout_sec')}",
                f"Max Reprice Attempts: {context.get('max_reprice_attempts')}",
            ]
        )
        await self.send_telegram_alert(message)

    async def _subscribe_brain_signals(self):
        logger.info("Execution Node listening for AI Brain signals...")
        pubsub = self.redis_client.pubsub()
        await pubsub.subscribe("nexus:brain:signals")

        async for message in pubsub.listen():
            if message["type"] != "message":
                continue
            try:
                if self.is_halted:
                    continue

                decision = json.loads(message["data"])
                self.risk_guard.update_heartbeat()
                await self.executor.execute_trade(
                    signal_score=decision["signal_score"],
                    current_price=decision["current_price"],
                    orderbook=decision.get("orderbook", {}),
                    explanation=decision.get("explanation", ""),
                    rationale=decision.get("rationale") or decision.get("ai_rationale", ""),
                )
            except Exception as e:
                logger.error("Execution failed: %s", e)

    async def _subscribe_brain_config(self):
        pubsub = self.redis_client.pubsub()
        await pubsub.subscribe("nexus:brain:config")

        async for message in pubsub.listen():
            if message["type"] != "message":
                continue
            try:
                config = json.loads(message["data"])
                self._apply_execution_config(config)
                if "leverage" in config:
                    self.executor.simulated_order_margin = float(config["leverage"]) * 1000
                    logger.info("Updated simulated order margin to %.2f USDT", self.executor.simulated_order_margin)
                if "emergency_halt" in config:
                    self.is_halted = bool(config["emergency_halt"])
                    if self.is_halted:
                        asyncio.create_task(self.send_telegram_alert("Emergency halt triggered from UI."))
                if "maxLoss" in config:
                    self.risk_guard.max_loss_usd = float(config["maxLoss"])
            except Exception as e:
                logger.error("Config parse error: %s", e)

    async def _subscribe_orderbook(self):
        logger.info("Execution Node listening for live orderbook updates...")
        pubsub = self.redis_client.pubsub()
        await pubsub.subscribe("nexus:ingestion:orderbook")

        async for message in pubsub.listen():
            if message["type"] != "message":
                continue
            try:
                orderbook = json.loads(message["data"])
                await self.executor.reconcile_open_orders(orderbook=orderbook)
            except Exception as e:
                logger.error("Orderbook reconcile failed: %s", e)

    async def start(self):
        self._running = True
        logger.info("Starting Execution Microservice...")
        await asyncio.gather(
            self._subscribe_brain_signals(),
            self._subscribe_brain_config(),
            self._subscribe_orderbook(),
        )


if __name__ == "__main__":
    node = ExecutionNode()
    try:
        asyncio.run(node.start())
    except KeyboardInterrupt:
        logger.info("Execution Node shutting down.")
