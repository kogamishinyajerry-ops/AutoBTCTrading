import argparse
import asyncio
import logging
import json
import os
from datetime import datetime, timezone
import redis.asyncio as redis

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | EVOLUTION | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("ServiceEvolution")

class EvolutionNode:
    """
    Microservice #5: Continual ML Evolution Worker
    Wakes up periodically, optimizes weights using Walk-Forward CV, and pushes hot-reloads to the Brain.
    """
    def __init__(self):
        self.redis_url = os.getenv("REDIS_URL", "mock://localhost:6379/0")
        self.candidate_channel = os.getenv("EVOLUTION_CANDIDATE_CHANNEL", "nexus:evolution:candidates")
        self.auto_promote = os.getenv("EVOLUTION_AUTO_PROMOTE", "false").lower() == "true"
        self.candidate_registry_path = os.getenv(
            "EVOLUTION_CANDIDATE_REGISTRY_PATH",
            os.path.join(os.path.dirname(__file__), "model_registry", "challenger_candidates.jsonl"),
        )
        self._running = False
        
        # Local mock handling
        if not hasattr(self, 'redis_client'):
            if self.redis_url.startswith("mock://"):
                from unittest.mock import AsyncMock
                self.redis_client = AsyncMock()
            else:
                self.redis_client = redis.from_url(self.redis_url)

    def _build_challenger_candidate(
        self,
        *,
        best_params: dict,
        dataset_rows: int,
        source: str,
    ) -> dict:
        created_at = datetime.now(timezone.utc).isoformat()
        best_strategy = best_params.get("strategy_type", "ema_cross")
        parameters = {
            "strategy_type": best_strategy,
            "fast_window": best_params.get("fast_window", 20),
            "slow_window": best_params.get("slow_window", 60),
            "oibWeight": 65,
            "emaWeight": 35,
        }
        for key in ["rsi_window", "rsi_overbought", "signal_window", "bb_alpha", "vwap_threshold", "breakout_window", "exit_window"]:
            if key in best_params:
                parameters[key] = best_params[key]
        return {
            "candidate_id": f"challenger-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
            "created_at": created_at,
            "source": source,
            "status": "challenger",
            "best_strategy": best_strategy,
            "training_rows": dataset_rows,
            "parameters": parameters,
            "promotion": {
                "auto_promote": self.auto_promote,
                "target_channel": "nexus:brain:config" if self.auto_promote else None,
            },
        }

    def _strategy_family_rotation(self) -> list[str]:
        return ["ema_cross", "macd", "bollinger_reversion", "vwap_reversion", "donchian_breakout"]

    async def generate_challenger_batch(self, batch_count: int, diversify_families: bool = False) -> list[dict]:
        results = []
        family_rotation = self._strategy_family_rotation() if diversify_families else []
        for index in range(batch_count):
            strategy_choices = None
            source = "service_evolution"
            if family_rotation:
                family = family_rotation[index % len(family_rotation)]
                strategy_choices = [family]
                source = f"service_evolution:{family}"
            candidate = await self.run_evolution_cycle(strategy_choices=strategy_choices, source=source)
            if candidate:
                results.append(candidate)
        return results

    def _append_candidate_registry(self, candidate: dict) -> None:
        registry_dir = os.path.dirname(self.candidate_registry_path)
        if registry_dir:
            os.makedirs(registry_dir, exist_ok=True)
        with open(self.candidate_registry_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(candidate) + "\n")

    async def run_evolution_cycle(self, strategy_choices: list[str] | None = None, source: str = "service_evolution") -> dict | None:
        logger.info("Commencing automated walk-forward cross validation...")
        try:
            import sys

            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from research.ai_trainer import AIOptimizer
            from research.backtester import VectorizedBacktester

            ai = AIOptimizer()
            bt = VectorizedBacktester()

            real_df = ai.load_real_data()
            if real_df is not None and len(real_df) > 1000:
                bt.df = real_df
                logger.info("Using real data lake rows=%s for evolution.", len(real_df))
            else:
                bt.load_mock_data(size=500_000)
                logger.info("Insufficient real data; using mock data for this cycle.")

            best_params, study = ai.optimize_strategy_params(bt, trials=30, strategy_choices=strategy_choices)
            logger.info("Evolution complete. Best params: %s", best_params)
            ai.train_lightgbm_model(bt.df)

            candidate = self._build_challenger_candidate(
                best_params=best_params,
                dataset_rows=len(bt.df),
                source=source,
            )
            candidate["optimization"] = {
                "best_value": getattr(study, "best_value", None),
                "trials": len(getattr(study, "trials", []) or []),
                "strategy_choices": strategy_choices or self._strategy_family_rotation(),
            }
            self._append_candidate_registry(candidate)
            await self.redis_client.publish(self.candidate_channel, json.dumps(candidate))
            logger.info("Published challenger candidate to %s: %s", self.candidate_channel, candidate["candidate_id"])

            if self.auto_promote:
                await self.redis_client.publish(
                    "nexus:brain:config",
                    json.dumps(candidate["parameters"]),
                )
                logger.warning("[AUTO PROMOTE] Broadcasted challenger candidate to live brain: %s", candidate["candidate_id"])

            return candidate
        except Exception as exc:
            logger.error("Evolution cycle failed: %s", exc, exc_info=True)
            return None

    async def _evolution_loop(self):
        """Periodic automated tuning pipeline"""
        logger.info("🧬 Evolution Node active. Awaiting evolution cycle...")
        
        while self._running:
            # Wake up every 6 hours to re-train the models on the Data Lake
            await asyncio.sleep(21600)  # 6H (accelerated for faster learning loops)
            
            logger.info("🔥 Commencing Automated Walk-Forward Cross Validation...")
            try:
                import sys, os
                sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                from research.ai_trainer import AIOptimizer
                from research.backtester import VectorizedBacktester
                
                ai = AIOptimizer()
                bt = VectorizedBacktester()
                
                # 1. Try to load real accumulated paper trading data
                real_df = ai.load_real_data()
                if real_df is not None and len(real_df) > 1000:
                    bt.df = real_df
                    logger.info(f"🎯 Using real Data Lake ({len(real_df)} rows) for evolution.")
                else:
                    bt.load_mock_data(size=500_000)
                    logger.info("⚠️ Insufficient real data, using mock data for this cycle.")
                
                # 2. Multi-strategy Optuna optimization
                best_params, study = ai.optimize_strategy_params(bt, trials=30)
                
                logger.info(f"✅ Evolution complete. Best params: {best_params}")
                
                # 3. Train LightGBM on the same data
                ai.train_lightgbm_model(bt.df)
                
                # 4. Register a challenger candidate first; promotion stays explicit by default.
                candidate = self._build_challenger_candidate(
                    best_params=best_params,
                    dataset_rows=len(bt.df),
                    source="service_evolution",
                )
                self._append_candidate_registry(candidate)
                await self.redis_client.publish(self.candidate_channel, json.dumps(candidate))
                logger.info("Published challenger candidate to %s: %s", self.candidate_channel, candidate["candidate_id"])

                if self.auto_promote:
                    await self.redis_client.publish(
                        "nexus:brain:config",
                        json.dumps(candidate["parameters"]),
                    )
                    logger.warning("⚡ [AUTO PROMOTE] Broadcasted challenger candidate to live brain: %s", candidate["candidate_id"])
                
            except Exception as e:
                logger.error(f"❌ Evolution cycle failed: {e}", exc_info=True)

    async def start(self):
        self._running = True
        logger.info("🚀 Starting Evolution Microservice...")
        
        await asyncio.gather(
            self._evolution_loop()
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run evolution continuously or generate one challenger immediately.")
    parser.add_argument("--once", action="store_true", help="Run a single evolution cycle immediately and exit.")
    parser.add_argument("--batch-count", type=int, default=0, help="Generate N challenger candidates sequentially and exit.")
    parser.add_argument("--diversify-families", action="store_true", help="Rotate strategy families across the batch instead of reusing one open search space.")
    args = parser.parse_args()

    node = EvolutionNode()
    try:
        if args.batch_count > 0:
            result = asyncio.run(node.generate_challenger_batch(args.batch_count, diversify_families=args.diversify_families))
            print(json.dumps(result, indent=2, sort_keys=True))
        elif args.once:
            result = asyncio.run(node.run_evolution_cycle())
            if result:
                print(json.dumps(result, indent=2, sort_keys=True))
        else:
            asyncio.run(node.start())
    except KeyboardInterrupt:
        logger.info("Evolution Node shutting down.")
