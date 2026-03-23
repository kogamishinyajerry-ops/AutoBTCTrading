"""
RL Meta-Layer - Unified RL Research and Training Pipeline

This module provides a unified interface for all RL models (v8-v12).
It standardizes:
- Data preprocessing with DataProcessor
- Environment registration with EnvRegistry
- Model training with RLTrainer (PPO/A2C/SAC)
- Model versioning and management

Reference:
https://github.com/AI4Finance-Foundation/FinRL
"""

import logging
import os
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Type, Union

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | RL_META | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("RLMetaLayer")


# ============================================================================
# RL Configuration
# ============================================================================

class AlgorithmType(str, Enum):
    """Supported RL algorithms."""
    PPO = "PPO"
    A2C = "A2C"
    SAC = "SAC"
    DDPG = "DDPG"
    TD3 = "TD3"


class ModelVersion(str, Enum):
    """Model version status."""
    DRAFT = "DRAFT"
    TRAINING = "TRAINING"
    VALIDATED = "VALIDATED"
    PRODUCTION = "PRODUCTION"
    DEPRECATED = "DEPRECATED"


@dataclass
class TrainingConfig:
    """
    Unified training configuration.

    Attributes:
        algorithm: RL algorithm to use (PPO/A2C/SAC)
        total_timesteps: Total training timesteps
        learning_rate: Learning rate
        batch_size: Training batch size
        n_epochs: Number of training epochs
        gamma: Discount factor
        ent_coef: Entropy coefficient (for PPO)
        n_steps: Steps per update
        seed: Random seed
        tensorboard_log: TensorBoard log directory
        checkpoint_freq: Checkpoint save frequency
        enable_auto_save: Auto-save best model
    """
    algorithm: AlgorithmType = AlgorithmType.PPO
    total_timesteps: int = 1000000
    learning_rate: float = 3e-4
    batch_size: int = 256
    n_epochs: int = 10
    gamma: float = 0.99
    ent_coef: float = 0.02
    n_steps: int = 2048
    seed: int = 0
    tensorboard_log: str = ""
    checkpoint_freq: int = 50000
    enable_auto_save: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "algorithm": self.algorithm.value,
            "total_timesteps": self.total_timesteps,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "gamma": self.gamma,
            "ent_coef": self.ent_coef,
            "n_steps": self.n_steps,
            "seed": self.seed,
            "tensorboard_log": self.tensorboard_log,
            "checkpoint_freq": self.checkpoint_freq,
            "enable_auto_save": self.enable_auto_save,
        }


@dataclass
class ModelMetadata:
    """
    Metadata for a trained RL model.

    Attributes:
        model_id: Unique model identifier (e.g., "ppo_v12_sniper")
        model_type: Algorithm type
        version: Model version (e.g., "v12")
        created_at: Creation timestamp
        trained_at: Training completion timestamp
        total_timesteps: Number of training timesteps
        final_reward: Final average reward
        hyperparameters: Training hyperparameters
        checkpoint_path: Path to saved model
        performance_metrics: Additional performance metrics
    """
    model_id: str
    model_type: AlgorithmType
    version: str = ""
    created_at: datetime = None
    trained_at: datetime = None
    total_timesteps: int = 0
    final_reward: float = 0.0
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    checkpoint_path: Optional[str] = None
    performance_metrics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "model_id": self.model_id,
            "model_type": self.model_type.value,
            "version": self.version,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "trained_at": self.trained_at.isoformat() if self.trained_at else None,
            "total_timesteps": self.total_timesteps,
            "final_reward": self.final_reward,
            "hyperparameters": self.hyperparameters,
            "checkpoint_path": self.checkpoint_path,
            "performance_metrics": self.performance_metrics,
        }


# ============================================================================
# Data Processor
# ============================================================================

class DataProcessor(ABC):
    """
    Abstract base class for data preprocessing.

    Concrete implementations should handle:
    - Loading data from various sources (Parquet, CSV, API)
    - Feature engineering
    - Train/Validation splitting
    - Sequence generation for RNN-based models
    """

    @abstractmethod
    def load_data(self, source: str, **kwargs) -> pd.DataFrame:
        """
        Load data from source.

        Args:
            source: Data source (file path, API URL, etc.)
            **kwargs: Additional parameters

        Returns:
            DataFrame with OHLCV data
        """
        pass

    @abstractmethod
    def preprocess(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess data for training.

        Args:
            dataframe: Raw data

        Returns:
            Processed data ready for training
        """
        pass

    @abstractmethod
    def split_train_val(
        self,
        dataframe: pd.DataFrame,
        val_ratio: float = 0.2
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into training and validation sets.

        Args:
            dataframe: Processed data
            val_ratio: Validation ratio (default: 0.2)

        Returns:
            Training DataFrame, Validation DataFrame
        """
        pass


class DefaultDataProcessor(DataProcessor):
    """Default implementation for data processing."""

    def load_data(self, source: str, **kwargs) -> pd.DataFrame:
        """Load data from Parquet file."""
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {source}")

        logger.info(f"Loading data from {source}")
        return pd.read_parquet(source)

    def preprocess(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Basic preprocessing: handle missing values, sort."""
        logger.info(f"Preprocessing {len(dataframe)} rows")

        # Remove duplicates
        dataframe = dataframe.drop_duplicates()

        # Handle missing values
        dataframe = dataframe.fillna(method='ffill')

        # Sort by timestamp
        if 'timestamp' in dataframe.columns:
            dataframe = dataframe.sort_values('timestamp')

        # Reset index
        return dataframe.reset_index(drop=True)

    def split_train_val(
        self,
        dataframe: pd.DataFrame,
        val_ratio: float = 0.2
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split data by time (not random) for time-series data."""
        n = len(dataframe)
        val_size = int(n * val_ratio)
        train_size = n - val_size

        train_df = dataframe.iloc[:train_size]
        val_df = dataframe.iloc[train_size:]

        logger.info(f"Split: train={train_size}, val={val_size}")

        return train_df, val_df


# ============================================================================
# Environment Registry
# ============================================================================

_env_registry: Dict[str, Type] = {}


class EnvRegistry:
    """
    Central registry for all RL environments.

    Environments are registered with a unique name and can be
    created on demand.
    """

    def __init__(self):
        self._envs: Dict[str, Any] = {}
        self._register_builtin_envs()

    def register(self, name: str, env_class: Type) -> None:
        """
        Register an environment class.

        Args:
            name: Unique environment name
            env_class: Environment class
        """
        if name in self._envs:
            logger.warning(f"Environment '{name}' already registered, overwriting")

        self._envs[name] = env_class
        _env_registry[name] = env_class
        logger.info(f"Registered environment: {name}")

    def get(self, name: str, **kwargs) -> Optional[Any]:
        """
        Get an environment instance.

        Args:
            name: Environment name
            **kwargs: Arguments to pass to environment constructor

        Returns:
            Environment instance or None if not found
        """
        env_class = self._envs.get(name)
        if env_class is None:
            logger.error(f"Environment not found: {name}")
            return None

        try:
            return env_class(**kwargs)
        except Exception as e:
            logger.error(f"Failed to create environment {name}: {e}")
            return None

    def list_envs(self) -> List[str]:
        """Get list of registered environment names."""
        return list(self._envs.keys())

    def _register_builtin_envs(self) -> None:
        """Register built-in environments."""
        # V8-V12 environments will be registered when imported
        try:
            from backend.rl.env_v12 import AutoBTCTradingEnvV12
            self.register("env_v12", AutoBTCTradingEnvV12)
        except ImportError:
            logger.warning("env_v12 not available, skipping registration")


# Global registry instance
_env_registry = EnvRegistry()


def get_env_registry() -> EnvRegistry:
    """Get the global environment registry."""
    return _env_registry


# ============================================================================
# RL Trainer
# ============================================================================

class RLTrainer(ABC):
    """
    Abstract base class for RL training.

    Concrete implementations should handle specific algorithms:
    - PPO (Proximal Policy Optimization)
    - A2C (Advantage Actor-Critic)
    - SAC (Soft Actor-Critic)
    """

    @abstractmethod
    def train(
        self,
        env: Any,
        config: TrainingConfig,
        checkpoint_dir: str
    ) -> Optional[str]:
        """
        Train an RL model.

        Args:
            env: Training environment
            config: Training configuration
            checkpoint_dir: Directory to save checkpoints

        Returns:
            Path to saved model or None if failed
        """
        pass

    @abstractmethod
    def evaluate(self, env: Any, model_path: str) -> Dict[str, float]:
        """
        Evaluate a trained model.

        Args:
            env: Evaluation environment
            model_path: Path to trained model

        Returns:
            Dictionary of evaluation metrics
        """
        pass


class PPOTrainer(RLTrainer):
    """
    PPO training implementation using Stable-Baselines3.
    """

    def __init__(self):
        self._model = None

    def train(
        self,
        env: Any,
        config: TrainingConfig,
        checkpoint_dir: str
    ) -> Optional[str]:
        """
        Train PPO model.

        Args:
            env: Training environment
            config: Training configuration
            checkpoint_dir: Directory to save checkpoints

        Returns:
            Path to saved model
        """
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import SubprocVecEnv
        from stable_baselines3.common.callbacks import CheckpointCallback

        logger.info(f"Starting PPO training for {config.total_timesteps} timesteps")

        # Create vectorized environment
        vec_env = SubprocVecEnv([lambda: env for _ in range(8)])

        # Create checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=config.checkpoint_freq,
            save_path=checkpoint_dir,
            name_prefix="ppo_model"
        )

        # Initialize model
        self._model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=config.learning_rate,
            n_steps=config.n_steps,
            batch_size=config.batch_size,
            n_epochs=config.n_epochs,
            gamma=config.gamma,
            ent_coef=config.ent_coef,
            verbose=1,
            tensorboard_log=config.tensorboard_log
        )

        # Train
        start_time = time.time()
        self._model.learn(
            total_timesteps=config.total_timesteps,
            callback=checkpoint_callback
        )
        elapsed = time.time() - start_time

        logger.info(f"PPO training completed in {elapsed:.1f}s")

        # Save final model
        final_path = os.path.join(checkpoint_dir, "ppo_final.zip")
        self._model.save(final_path)

        logger.info(f"Saved final model to {final_path}")
        return final_path

    def evaluate(self, env: Any, model_path: str) -> Dict[str, float]:
        """
        Evaluate trained PPO model.

        Args:
            env: Evaluation environment
            model_path: Path to trained model

        Returns:
            Evaluation metrics
        """
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv

        logger.info(f"Evaluating model: {model_path}")

        # Load model
        model = PPO.load(model_path, env=env)

        # Evaluate
        eval_env = DummyVecEnv([env])
        obs, _ = eval_env.reset()
        total_reward = 0.0
        steps = 0
        max_steps = 1000

        while steps < max_steps:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, _info = eval_env.step(action)
            total_reward += reward
            steps += 1
            if done:
                break

        avg_reward = total_reward / steps

        logger.info(f"Evaluation: avg_reward={avg_reward:.4f}, steps={steps}")

        return {
            "avg_reward": avg_reward,
            "total_reward": total_reward,
            "steps": steps,
            "final_portfolio": _info.get("episode", {}).get("final", {}).get("net_worth", 0.0)
        }


class A2CTrainer(RLTrainer):
    """
    A2C training implementation using Stable-Baselines3.
    """

    def train(
        self,
        env: Any,
        config: TrainingConfig,
        checkpoint_dir: str
    ) -> Optional[str]:
        """Train A2C model."""
        from stable_baselines3 import A2C
        from stable_baselines3.common.vec_env import SubprocVecEnv

        logger.info(f"Starting A2C training for {config.total_timesteps} timesteps")

        vec_env = SubprocVecEnv([lambda: env for _ in range(8)])

        self._model = A2C(
            "MlpPolicy",
            vec_env,
            learning_rate=config.learning_rate,
            verbose=1,
            tensorboard_log=config.tensorboard_log
        )

        self._model.learn(total_timesteps=config.total_timesteps)

        final_path = os.path.join(checkpoint_dir, "a2c_final.zip")
        self._model.save(final_path)

        return final_path

    def evaluate(self, env: Any, model_path: str) -> Dict[str, float]:
        """Evaluate trained A2C model."""
        # A2C evaluation implementation
        return {"avg_reward": 0.0}


class SACTrainer(RLTrainer):
    """
    SAC training implementation using Stable-Baselines3.
    """

    def train(
        self,
        env: Any,
        config: TrainingConfig,
        checkpoint_dir: str
    ) -> Optional[str]:
        """Train SAC model."""
        from stable_baselines3 import SAC
        from stable_baselines3.common.vec_env import SubprocVecEnv

        logger.info(f"Starting SAC training for {config.total_timesteps} timesteps")

        vec_env = SubprocVecEnv([lambda: env for _ in range(4)])

        self._model = SAC(
            "MlpPolicy",
            vec_env,
            learning_rate=config.learning_rate,
            verbose=1,
            tensorboard_log=config.tensorboard_log
        )

        self._model.learn(total_timesteps=config.total_timesteps)

        final_path = os.path.join(checkpoint_dir, "sac_final.zip")
        self._model.save(final_path)

        return final_path

    def evaluate(self, env: Any, model_path: str) -> Dict[str, float]:
        """Evaluate trained SAC model."""
        # SAC evaluation implementation
        return {"avg_reward": 0.0}


# ============================================================================
# Factory Functions
# ============================================================================

def create_trainer(algorithm: AlgorithmType) -> RLTrainer:
    """
    Factory function to create trainer instances.

    Args:
        algorithm: RL algorithm type

    Returns:
        Trainer instance
    """
    trainers = {
        AlgorithmType.PPO: PPOTrainer,
        AlgorithmType.A2C: A2CTrainer,
        AlgorithmType.SAC: SACTrainer,
    }

    trainer_class = trainers.get(algorithm)
    if trainer_class is None:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    logger.info(f"Created trainer for {algorithm.value}")
    return trainer_class()


def create_data_processor(processor_type: str = "default") -> DataProcessor:
    """
    Factory function to create data processors.

    Args:
        processor_type: Type of processor

    Returns:
        DataProcessor instance
    """
    processors = {
        "default": DefaultDataProcessor,
    }

    processor_class = processors.get(processor_type)
    if processor_class is None:
        logger.warning(f"Unknown processor type: {processor_type}, using default")

    return DefaultDataProcessor()


# ============================================================================
# Training Pipeline
# ============================================================================

class TrainingPipeline:
    """
    End-to-end training pipeline for RL models.

    Pipeline steps:
    1. Load and preprocess data
    2. Create environment
    3. Train model
    4. Save model with metadata
    """

    def __init__(
        self,
        data_processor: Optional[DataProcessor] = None,
        env_name: str = "env_v12",
        algorithm: AlgorithmType = AlgorithmType.PPO,
        config: Optional[TrainingConfig] = None
    ):
        """
        Initialize training pipeline.

        Args:
            data_processor: Optional data processor
            env_name: Environment name (must be registered)
            algorithm: RL algorithm
            config: Optional training config
        """
        self.data_processor = data_processor or create_data_processor()
        self.env_name = env_name
        self.algorithm = algorithm
        self.config = config or TrainingConfig()

        # Get environment registry
        self.env_registry = get_env_registry()

        # Get trainer
        self.trainer = create_trainer(algorithm)

        logger.info(f"TrainingPipeline initialized: env={env_name}, algo={algorithm.value}")

    def run(
        self,
        data_source: str,
        checkpoint_dir: str,
        model_id: str,
        model_version: str = "v12",
        **train_kwargs
    ) -> ModelMetadata:
        """
        Run complete training pipeline.

        Args:
            data_source: Path to training data
            checkpoint_dir: Directory to save checkpoints
            model_id: Unique model identifier
            model_version: Model version string
            **train_kwargs: Override training config

        Returns:
            ModelMetadata with training results
        """
        logger.info("=" * 60)
        logger.info(f"Training Pipeline: {model_id}")
        logger.info("=" * 60)

        # Step 1: Load and preprocess data
        logger.info("Step 1: Loading and preprocessing data...")
        raw_data = self.data_processor.load_data(data_source)
        processed_data = self.data_processor.preprocess(raw_data)

        # Step 2: Split train/val
        logger.info("Step 2: Splitting train/val sets...")
        train_df, val_df = self.data_processor.split_train_val(processed_data)

        # Step 3: Create environment
        logger.info(f"Step 3: Creating environment '{self.env_name}'...")
        env = self.env_registry.get(
            self.env_name,
            df=train_df
        )

        if env is None:
            raise ValueError(f"Environment '{self.env_name}' not registered")

        # Step 4: Train model
        logger.info("Step 4: Training model...")
        model_path = self.trainer.train(
            env=env,
            config=self.config,
            checkpoint_dir=checkpoint_dir
        )

        # Step 5: Evaluate model
        logger.info("Step 5: Evaluating model...")
        eval_metrics = self.trainer.evaluate(env, model_path)

        # Create metadata
        created_at = datetime.now()
        trained_at = datetime.now()

        metadata = ModelMetadata(
            model_id=model_id,
            model_type=self.algorithm,
            version=model_version,
            created_at=created_at,
            trained_at=trained_at,
            total_timesteps=self.config.total_timesteps,
            final_reward=eval_metrics.get("avg_reward", 0.0),
            hyperparameters=self.config.to_dict(),
            checkpoint_path=model_path,
            performance_metrics=eval_metrics
        )

        # Save metadata
        self._save_metadata(metadata, checkpoint_dir)

        logger.info("=" * 60)
        logger.info("Training Pipeline Complete")
        logger.info(f"Final Reward: {metadata.final_reward:.4f}")
        logger.info(f"Model saved to: {model_path}")
        logger.info("=" * 60)

        return metadata

    def _save_metadata(self, metadata: ModelMetadata, checkpoint_dir: str) -> None:
        """Save model metadata to JSON."""
        metadata_path = os.path.join(checkpoint_dir, "metadata.json")

        with open(metadata_path, "w") as f:
            json.dump(metadata.to_dict(), f, indent=2)

        logger.info(f"Saved metadata to {metadata_path}")


# ============================================================================
# Module Initialization
# ============================================================================

# Register built-in environments
def _init_meta_layer() -> None:
    """Initialize meta-layer module."""
    # Register V12 environment (will be imported when needed)
    # Other environments (v8-v11) can be registered here
    pass


if __name__ == "__main__":
    # Simple test of meta-layer
    import asyncio

    async def test_meta_layer():
        print("Testing RL Meta-Layer...")

        # Test DataProcessor
        print("\n--- Testing DataProcessor ---")
        processor = create_data_processor()
        print(f"Created: {type(processor).__name__}")

        # Test EnvRegistry
        print("\n--- Testing EnvRegistry ---")
        registry = get_env_registry()
        print(f"Environments: {registry.list_envs()}")

        # Test Trainer Factory
        print("\n--- Testing Trainer Factory ---")
        for algo in AlgorithmType:
            trainer = create_trainer(algo)
            print(f"  {algo.value}: {type(trainer).__name__}")

        # Test Config
        print("\n--- Testing TrainingConfig ---")
        config = TrainingConfig(
            algorithm=AlgorithmType.PPO,
            total_timesteps=10000,
            learning_rate=3e-4
        )
        print(f"Config: {config.to_dict()}")

        print("\nAll meta-layer tests passed!")

    asyncio.run(test_meta_layer())
