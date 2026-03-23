import asyncio
import logging
import json
import os
import sys
import time
import websockets
import redis.asyncio as redis
import ccxt.pro as ccxt
import pandas as pd
import numpy as np
from stable_baselines3 import PPO

# Add project root to path
import pathlib
ROOT_DIR = pathlib.Path(__file__).parent.parent.resolve()
sys.path.append(str(ROOT_DIR))

from backend.rl.env_v12 import AutoBTCTradingEnvV12
from research.temporal_extractor_v11 import MultiAxisAttentionExtractorV11
from backend.execution.regime_policy import RegimeSwitchController, infer_execution_regime

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | BRAIN-V12 | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("ServiceBrainV12")

class BrainNode:
    def __init__(self):
        self.redis_url = os.getenv("REDIS_URL", "mock://localhost:6379/0")
        self.ws_clients = set()
        self._running = False
        
        # Load V12 Sniper Model
        model_path = "d:/ydj/AutoBTCTrading/data/models/ppo_v12_sniper_production.zip"
        if not os.path.exists(model_path):
            logger.error(f"❌ V12 Sniper model not found at {model_path}!")
            sys.exit(1)
            
        logger.info(f"⏳ Loading V12 Sniper Neural Weights from {model_path}...")
        self.model = PPO.load(model_path)
        logger.info("✅ V12 Model Loaded Successfully.")
        
        # We need a temporal buffer. We will instantiate it upon first connection.
        self.env = None
        self.obs = None
        self.last_timestamp_ms = 0
        self.execution_regime = os.getenv("EXECUTION_REGIME", "baseline")
        self.deployment_profile = os.getenv("DEPLOYMENT_PROFILE", "conservative")
        self.champion_candidate_path = os.getenv(
            "CHAMPION_CANDIDATE_PATH",
            os.path.join(os.path.dirname(__file__), "model_registry", "current_champion_candidate.json"),
        )
        self.champion_deployment_mode = os.getenv("CHAMPION_DEPLOYMENT_MODE", "disabled")
        self.champion_use_preferred_regime = os.getenv("CHAMPION_USE_PREFERRED_REGIME", "false").lower() == "true"
        self.champion_candidate = self._load_champion_candidate()
        self.regime_cooldown_sec = float(os.getenv("EXECUTION_REGIME_COOLDOWN_SEC", "60"))
        self.regime_confirm_ticks = int(os.getenv("EXECUTION_REGIME_CONFIRM_TICKS", "3"))
        self.regime_switch_controller = RegimeSwitchController(
            initial_regime=self.execution_regime,
            cooldown_sec=self.regime_cooldown_sec,
            confirm_ticks=self.regime_confirm_ticks,
        )
        
        # Local mock handling
        if not hasattr(self, 'redis_client'):
            if self.redis_url.startswith("mock://"):
                from unittest.mock import AsyncMock
                self.redis_client = AsyncMock()
            else:
                self.redis_client = redis.from_url(self.redis_url)

    def _load_champion_candidate(self):
        if not os.path.exists(self.champion_candidate_path):
            return None
        try:
            with open(self.champion_candidate_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception as e:
            logger.error("Failed to load champion candidate snapshot: %s", e)
            return None

    def _build_champion_config_payload(self) -> dict:
        if self.champion_deployment_mode != "validation_only" or not self.champion_candidate:
            return {
                "championDeploymentMode": self.champion_deployment_mode,
                "championUsePreferredRegime": self.champion_use_preferred_regime,
            }
        snapshot = self.champion_candidate.get("validation_snapshot") or {}
        family_summary = snapshot.get("family_summary") or {}
        candidate_context = self.champion_candidate.get("candidate_context") or {}
        payload = {
            "championDeploymentMode": self.champion_deployment_mode,
            "championUsePreferredRegime": self.champion_use_preferred_regime,
            "champion_candidate_path": self.champion_candidate_path,
            "championCandidateId": self.champion_candidate.get("candidate_id"),
            "championStrategyType": candidate_context.get("best_strategy"),
            "championPreferredRegime": family_summary.get("best_preferred_regime"),
            "championGlobalStatus": snapshot.get("global_status", snapshot.get("status")),
            "championFamilyFitStatus": snapshot.get("family_fit_status", snapshot.get("status")),
        }
        if self.champion_candidate.get("deployment_profile"):
            payload["deployment_profile"] = self.champion_candidate["deployment_profile"]
        return payload

    def _trim_runtime_frame(self, df: pd.DataFrame, keep_rows: int = 512) -> tuple[pd.DataFrame, int]:
        if len(df) <= keep_rows:
            return df, 0
        trimmed_df = df.tail(keep_rows).reset_index(drop=True)
        dropped_count = len(df) - len(trimmed_df)
        return trimmed_df, dropped_count

    async def _warmup_temporal_buffer(self):
        """Fetch historical data to fill the V12 30-step attention mechanism using LOCAL DATA LAKE"""
        logger.info("⏳ Warming up V12 Temporal Buffer from local PARQUET Data Lake...")
        try:
            parquet_path = "d:/ydj/AutoBTCTrading/data/historical_1m_dataset.parquet"
            if not os.path.exists(parquet_path):
                raise FileNotFoundError(f"Parquet data lake not found at {parquet_path}")
            
            df = pd.read_parquet(parquet_path).tail(100).reset_index(drop=True)
            
            # Initialize the isolated environment to handle the sequence sliding window natively
            self.env = AutoBTCTradingEnvV12(df, initial_balance=100000.0)
            self.obs, _ = self.env.reset()
            
            # Fast forward to the end
            self.env.current_step = len(df) - 1
            self.obs = self.env._next_observation()
            self.last_timestamp_ms = df['timestamp'].iloc[-1]
            
            logger.info(f"✅ V12 Temporal Sequence Armed via Local Data! Shape: {self.obs.shape}")
        except Exception as e:
            logger.error(f"❌ Failed to warmup V12 buffer from local data: {e}")
            # Fallback to empty env if data missing (last resort)
            self.env = AutoBTCTradingEnvV12(pd.DataFrame(), initial_balance=100000.0)
            raise e

    async def _process_stream_loop(self):
        """Consume data from Ingestion, process with V12 Brain, publish to Executor"""
        logger.info("🧠 Brain Node subscribing to ingestion streams...")
        
        # Warmup buffer synchronously before we start listening
        await self._warmup_temporal_buffer()
        
        pubsub = self.redis_client.pubsub()
        await pubsub.subscribe("nexus:ingestion:market_data")
        
        async for message in pubsub.listen():
            if message["type"] == "message":
                try:
                    payload = json.loads(message["data"])
                    ohlcv = payload.get("ohlcv", {})
                    ob = payload.get("orderbook", {})
                    
                    current_ts = ohlcv.get("timestamp_ms", 0)
                    
                    row = pd.Series({
                        'timestamp': current_ts,
                        'open': ohlcv.get('open', 0),
                        'high': ohlcv.get('high', 0),
                        'low': ohlcv.get('low', 0),
                        'close': ohlcv.get('close', 0),
                        'volume': ohlcv.get('volume', 0)
                    })
                    
                    self.env.df.loc[len(self.env.df)] = row
                    self.env.df, dropped = self._trim_runtime_frame(self.env.df)
                    self.env.current_step -= dropped
                    
                    candidate_execution_regime = infer_execution_regime(self.env.df["close"].tail(32).tolist())
                    regime_transition = self.regime_switch_controller.update(
                        candidate_execution_regime,
                        now_ts=time.time(),
                    )
                    if regime_transition.changed:
                        self.execution_regime = regime_transition.active_regime
                        await self.redis_client.publish(
                            "nexus:brain:config",
                            json.dumps(
                                {
                                    "execution_regime": self.execution_regime,
                                    "deployment_profile": self.deployment_profile,
                                    "source": "brain_regime_policy",
                                    "timestamp": time.time(),
                                    "regime_cooldown_sec": self.regime_cooldown_sec,
                                    "regime_confirm_ticks": self.regime_confirm_ticks,
                                    **self._build_champion_config_payload(),
                                }
                            ),
                        )
                        logger.info(
                            "Published execution regime update: profile=%s regime=%s cooldown=%.1fs confirm_ticks=%s",
                            self.deployment_profile,
                            self.execution_regime,
                            self.regime_cooldown_sec,
                            self.regime_confirm_ticks,
                        )
                    
                    # Inference
                    action, _ = self.model.predict(self.obs, deterministic=True)
                    self.obs, reward, _, _, info = self.env.step(action)
                    
                    confidence = float(action.item()) if hasattr(action, 'item') else float(action[0])
                    
                    # Extract Genetic Signals (last 4 factors derived in env)
                    current_sigs = self.env.signal_buffer[-1]
                    genetic_sig = float(np.mean(current_sigs[11:15]))
                    
                    # Check Trailing Stop Lock Action
                    trailing_active = False
                    if abs(self.env.position) > 0 and self.env.max_unrealized_roi >= 0.015:
                        trailing_active = True
                        
                    rationale = f"V12 Genetic Output Output: {confidence:+.2f} | Sniper Lock: {'ON' if trailing_active else 'OFF'}"
                    
                    decision_payload = {
                        "schema_version": "1.0.0",
                        "type": "tick",
                        "signal_score": confidence,
                        "current_price": ohlcv.get("close", 0),
                        "orderbook": ob,
                        "explanation": f"V12 PPO Action: {confidence:+.2f}",
                        "rationale": rationale,
                        "timestamp": time.time(),
                        "ohlcv": ohlcv,
                        "model_version": "ppo_v12_sniper_production",
                        "feature_version": "env_v12_runtime",
                        "telemetry": {
                            "genetic_sig": genetic_sig,
                            "trailing_stop_active": trailing_active,
                            "peak_roi": self.env.max_unrealized_roi,
                            "reward": reward
                        }
                    }
                    
                    # Publish to Redis for Executor Node and Gateway
                    await self.redis_client.publish("nexus:brain:signals", json.dumps(decision_payload))
                        
                except Exception as e:
                    import traceback
                    logger.error(f"Error processing packet in V12 Brain: {e}")
                    traceback.print_exc()

    async def start(self):
        self._running = True
        logger.info("🚀 Starting Brain Microservice (V12 Sniper Edition)...")
        await self._process_stream_loop()

if __name__ == "__main__":
    node = BrainNode()
    try:
        asyncio.run(node.start())
    except KeyboardInterrupt:
        logger.info("Brain Node shutting down.")
