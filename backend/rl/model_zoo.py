"""
Model Zoo - Unified Model Management System

This module provides centralized management for all RL models.
It integrates with:
- model_registry/ directory for model persistence
- RLTrainer for model loading/saving
- ModelMetadata for version tracking

Reference:
https://github.com/AI4Finance-Foundation/FinRL
"""

import logging
import json
import os
import shutil
import time
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | MODEL_ZOO | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("ModelZoo")


# ============================================================================
# Model Zoo Constants
# ============================================================================

class ModelStatus(str, Enum):
    """Model status states."""
    DRAFT = "DRAFT"
    TRAINING = "TRAINING"
    VALIDATED = "VALIDATED"
    PRODUCTION = "PRODUCTION"
    DEPRECATED = "DEPRECATED"
    FAILED = "FAILED"


class ModelType(str, Enum):
    """Model types."""
    SNIPER_V8 = "sniper_v8"
    SNIPER_V10 = "sniper_v10"
    SNIPER_V11 = "sniper_v11"
    SNIPER_V12 = "sniper_v12"
    GENETIC_V2 = "genetic_v2"
    GENETIC_V3 = "genetic_v3"


class AlgorithmType(str, Enum):
    """Algorithm types for models."""
    PPO = "PPO"
    A2C = "A2C"
    SAC = "SAC"
    TD3 = "TD3"


# ============================================================================
# Model Registry Directory
# ============================================================================

_MODEL_REGISTRY_DIR = "model_registry"
_METADATA_FILE = "model_metadata.json"
_VERSIONS_FILE = "model_versions.json"


def get_registry_dir() -> str:
    """Get the model registry directory path."""
    # Try relative to this module first
    module_dir = os.path.dirname(os.path.abspath(__file__))
    registry_dir = os.path.join(module_dir, _MODEL_REGISTRY_DIR)

    # If doesn't exist, try backend/rl/registry
    if not os.path.exists(registry_dir):
        registry_dir = os.path.join(module_dir, "backend", "rl", _MODEL_REGISTRY_DIR)

    # Create if doesn't exist
    os.makedirs(registry_dir, exist_ok=True)

    return registry_dir


def get_metadata_path() -> str:
    """Get the metadata JSON file path."""
    return os.path.join(get_registry_dir(), _METADATA_FILE)


def get_versions_path() -> str:
    """Get the versions JSON file path."""
    return os.path.join(get_registry_dir(), _VERSIONS_FILE)


# ============================================================================
# Model Metadata
# ============================================================================

@dataclass
class ModelVersion:
    """
    Model version information.

    Attributes:
        version: Version identifier (e.g., "v12.0.0")
        created_at: Creation timestamp
        algorithm: Algorithm used
        hyperparameters: Training hyperparameters
        checkpoint_path: Path to model file
        model_size_mb: Model file size in MB
        performance: Performance metrics
    """
    version: str
    created_at: datetime = None
    algorithm: AlgorithmType = AlgorithmType.PPO
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    checkpoint_path: Optional[str] = None
    model_size_mb: float = 0.0
    performance: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "version": self.version,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "algorithm": self.algorithm.value,
            "hyperparameters": self.hyperparameters,
            "checkpoint_path": self.checkpoint_path,
            "model_size_mb": self.model_size_mb,
            "performance": self.performance,
        }


@dataclass
class ModelRecord:
    """
    Complete model record with all versions.

    Attributes:
        model_id: Unique model identifier
        model_type: Model type
        current_version: Current active version
        status: Model status
        versions: Dict[str, ModelVersion]  # version -> ModelVersion
        metadata: Additional metadata
    """
    model_id: str
    model_type: ModelType
    current_version: Optional[str] = None
    status: ModelStatus = ModelStatus.DRAFT
    versions: Dict[str, ModelVersion] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "model_id": self.model_id,
            "model_type": self.model_type.value,
            "current_version": self.current_version,
            "status": self.status.value,
            "versions": {
                v: mv.to_dict() for v, mv in self.versions.items()
            },
            "metadata": self.metadata,
        }


# ============================================================================
# Model Manager
# ============================================================================

class ModelManager:
    """
    Central manager for all RL models.

    Features:
    - Register models
    - Track versions
    - Load/save models
    - Select best model (Champion)
    - Model lifecycle management
    """

    def __init__(self, registry_dir: Optional[str] = None):
        """
        Initialize ModelManager.

        Args:
            registry_dir: Optional custom registry directory
        """
        self._registry_dir = registry_dir or get_registry_dir()
        self._metadata_path = get_metadata_path()
        self._models: Dict[str, ModelRecord] = {}
        self._load_metadata()

        logger.info(f"ModelManager initialized with registry: {self._registry_dir}")

    # ========================================================================
    # Metadata Management
    # ========================================================================

    def _load_metadata(self) -> None:
        """Load model metadata from JSON file."""
        if not os.path.exists(self._metadata_path):
            logger.warning(f"Metadata file not found: {self._metadata_path}")
            self._models = {}
            return

        try:
            with open(self._metadata_path, "r") as f:
                data = json.load(f)
                for model_id, record in data.items():
                    # Reconstruct ModelRecord
                    versions = {}
                    for ver_str, ver_data in record.get("versions", {}).items():
                        versions[ver_str] = ModelVersion(**ver_data)
                    self._models[model_id] = ModelRecord(
                        model_id=model_id,
                        model_type=ModelType(record.get("model_type", "sniper_v12")),
                        current_version=record.get("current_version"),
                        status=ModelStatus(record.get("status", "DRAFT")),
                        versions=versions,
                        metadata=record.get("metadata", {})
                    )

            logger.info(f"Loaded {len(self._models)} model records from metadata")

        except Exception as e:
            logger.error(f"Failed to load metadata: {e}")
            self._models = {}

    def _save_metadata(self) -> None:
        """Save model metadata to JSON file."""
        data = {
            model_id: record.to_dict()
            for model_id, record in self._models.items()
        }

        with open(self._metadata_path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved metadata to {self._metadata_path}")

    # ========================================================================
    # Model Registration
    # ========================================================================

    def register_model(
        self,
        model_id: str,
        model_type: ModelType,
        algorithm: AlgorithmType,
    ) -> None:
        """
        Register a new model.

        Args:
            model_id: Unique model identifier
            model_type: Model type
            algorithm: Algorithm used
        """
        if model_id in self._models:
            logger.warning(f"Model {model_id} already registered")
            return

        record = ModelRecord(
            model_id=model_id,
            model_type=model_type,
            current_version=None,
            status=ModelStatus.DRAFT,
            versions={},
            metadata={}
        )

        self._models[model_id] = record
        logger.info(f"Registered model: {model_id}")

    def add_version(
        self,
        model_id: str,
        version: str,
        checkpoint_path: str,
        hyperparameters: Optional[Dict[str, Any]] = None,
        performance: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Add a new version to a model.

        Args:
            model_id: Model identifier
            version: Version string
            checkpoint_path: Path to model checkpoint
            hyperparameters: Training hyperparameters
            performance: Performance metrics
        """
        if model_id not in self._models:
            logger.error(f"Model {model_id} not registered")
            raise ValueError(f"Model {model_id} not found")

        record = self._models[model_id]

        # Create version record
        model_version = ModelVersion(
            version=version,
            created_at=datetime.now(),
            algorithm=record.versions.get(list(record.versions.keys())[0]).algorithm if record.versions else AlgorithmType.PPO,
            hyperparameters=hyperparameters or {},
            checkpoint_path=checkpoint_path,
            performance=performance or {}
        )

        record.versions[version] = model_version

        # Update current version
        record.current_version = version

        self._save_metadata()
        logger.info(f"Added version {version} to model {model_id}")

    def set_current_version(self, model_id: str, version: str) -> None:
        """
        Set the current (production) version for a model.

        Args:
            model_id: Model identifier
            version: Version to set as current
        """
        if model_id not in self._models:
            logger.error(f"Model {model_id} not registered")
            raise ValueError(f"Model {model_id} not found")

        record = self._models[model_id]

        if version not in record.versions:
            logger.error(f"Version {version} not found for model {model_id}")
            raise ValueError(f"Version {version} not found")

        record.current_version = version

        self._save_metadata()
        logger.info(f"Set current version {version} for model {model_id}")

    def set_model_status(self, model_id: str, status: ModelStatus) -> None:
        """
        Set the status of a model.

        Args:
            model_id: Model identifier
            status: New model status
        """
        if model_id not in self._models:
            logger.error(f"Model {model_id} not registered")
            raise ValueError(f"Model {model_id} not found")

        record = self._models[model_id]
        record.status = status

        self._save_metadata()
        logger.info(f"Set status {status.value} for model {model_id}")

    # ========================================================================
    # Model Loading
    # ========================================================================

    def get_model_path(self, model_id: str, version: str) -> str:
        """
        Get the path to a model checkpoint.

        Args:
            model_id: Model identifier
            version: Model version

        Returns:
            Path to model checkpoint
        """
        if model_id not in self._models:
            raise ValueError(f"Model {model_id} not found")

        record = self._models[model_id]

        if version not in record.versions:
            raise ValueError(f"Version {version} not found for model {model_id}")

        version_data = record.versions[version]
        if version_data.checkpoint_path is None:
            raise ValueError(f"Checkpoint path not set for version {version}")

        return version_data.checkpoint_path

    def load_model(self, model_id: str, version: Optional[str] = None, algorithm: AlgorithmType = AlgorithmType.PPO):
        """
        Load a model using the appropriate trainer.

        Args:
            model_id: Model identifier
            version: Specific version (defaults to current)
            algorithm: Algorithm type (defaults to model's algorithm)

        Returns:
            Loaded model instance
        """
        from .meta_layer import create_trainer

        if model_id not in self._models:
            raise ValueError(f"Model {model_id} not found")

        record = self._models[model_id]

        # Use current version if not specified
        target_version = version or record.current_version

        if target_version not in record.versions:
            raise ValueError(f"Version {target_version} not found for model {model_id}")

        version_data = record.versions[target_version]

        if version_data.checkpoint_path is None:
            raise ValueError(f"Checkpoint path not set for version {target_version}")

        # Create a dummy environment for loading
        # The actual environment should be provided by the caller
        class DummyEnv:
            pass

        # Load the model
        # Note: For stable-baselines3, we use the PPO/A2C/SAC classes directly
        # This is simplified - in production, we'd use the meta_layer trainer
        trainer = create_trainer(algorithm)

        # Just return the checkpoint path for now
        # The caller should load the model appropriately
        logger.info(f"Model checkpoint available at: {version_data.checkpoint_path}")

        return version_data.checkpoint_path

    # ========================================================================
    # Model Evaluation
    # ========================================================================

    def evaluate_model(
        self,
        model_id: str,
        env: Any,
        version: Optional[str] = None,
        n_episodes: int = 100,
    ) -> Dict[str, float]:
        """
        Evaluate a model.

        Args:
            model_id: Model identifier
            version: Model version (defaults to current)
            env: Evaluation environment
            n_episodes: Number of evaluation episodes

        Returns:
            Dictionary of evaluation metrics
        """
        from .meta_layer import create_trainer

        if model_id not in self._models:
            raise ValueError(f"Model {model_id} not found")

        record = self._models[model_id]
        target_version = version or record.current_version

        if target_version not in record.versions:
            raise ValueError(f"Version {target_version} not found for model {model_id}")

        version_data = record.versions[target_version]

        if version_data.checkpoint_path is None:
            raise ValueError(f"Checkpoint path not set for version {target_version}")

        # Use the trainer's evaluate method
        trainer = create_trainer(record.versions[target_version].algorithm)

        return trainer.evaluate(env, version_data.checkpoint_path)

    # ========================================================================
    # Champion Selection
    # ========================================================================

    def select_champion(self, model_id: str, metric: str = "final_reward") -> str:
        """
        Select the best version as champion.

        Args:
            model_id: Model identifier
            metric: Metric to compare (default: final_reward)

        Returns:
            Version string of the champion
        """
        if model_id not in self._models:
            raise ValueError(f"Model {model_id} not found")

        record = self._models[model_id]

        if not record.versions:
            raise ValueError(f"No versions found for model {model_id}")

        best_version = None
        best_value = float('-inf')

        for version, version_data in record.versions.items():
            performance = version_data.performance
            if metric in performance:
                value = performance[metric]
                if value > best_value:
                    best_value = value
                    best_version = version

        if best_version is None:
            raise ValueError(f"No valid metric '{metric}' found")

        # Update champion
        self.set_current_version(model_id, best_version)

        logger.info(f"Selected champion: {model_id} v{best_version} with {metric}={best_value:.4f}")

        return best_version

    # ========================================================================
    # Utility Methods
    # ========================================================================

    def list_models(self) -> List[str]:
        """Get list of all registered model IDs."""
        return list(self._models.keys())

    def get_model_info(self, model_id: str) -> Optional[ModelRecord]:
        """Get complete model information."""
        return self._models.get(model_id)

    def get_all_models(self) -> Dict[str, ModelRecord]:
        """Get all model records."""
        return self._models.copy()

    def calculate_model_size(self, checkpoint_path: str) -> float:
        """Calculate model file size in MB."""
        if not os.path.exists(checkpoint_path):
            return 0.0

        size_bytes = os.path.getsize(checkpoint_path)
        size_mb = size_bytes / (1024 * 1024)

        return size_mb

    def export_metadata(self, output_path: str) -> None:
        """Export model metadata to a file."""
        import json

        data = {
            "exported_at": datetime.now().isoformat(),
            "models": {mid: record.to_dict() for mid, record in self._models.items()}
        }

        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Exported metadata to {output_path}")


# ============================================================================
# Global Model Manager Instance
# ============================================================================

_global_model_manager: Optional[ModelManager] = None


def get_model_manager(registry_dir: Optional[str] = None) -> ModelManager:
    """
    Get or create the global model manager.

    Args:
        registry_dir: Optional custom registry directory

    Returns:
        ModelManager instance
    """
    global _global_model_manager

    if _global_model_manager is None:
        _global_model_manager = ModelManager(registry_dir)

    return _global_model_manager


# ============================================================================
# Factory Functions for Common Workflows
# ============================================================================

def register_sniper_model(
    version: str,
    algorithm: AlgorithmType = AlgorithmType.PPO,
    **kwargs
) -> str:
    """
    Register a new Sniper model version.

    Args:
        version: Version string (e.g., "v12.1.0")
        algorithm: RL algorithm used
        **kwargs: Additional metadata

    Returns:
        Model ID
    """
    manager = get_model_manager()

    model_id = f"sniper_v12_{version.replace('.', '_')}"

    manager.register_model(
        model_id=model_id,
        model_type=ModelType.SNIPER_V12,
        algorithm=algorithm
    )

    return model_id


def get_production_model(model_id: str = "sniper_v12") -> Optional[str]:
    """
    Get the path to the current production model.

    Args:
        model_id: Model identifier (default: sniper_v12)

    Returns:
        Path to production model or None
    """
    manager = get_model_manager()

    # Try common production paths
    possible_paths = [
        f"data/models/ppo_{model_id}_production.zip",
        f"backend/data/models/ppo_{model_id}_production.zip",
        f"model_registry/ppo_{model_id}_production.zip",
        f"D:/ydj/AutoBTCTrading/data/models/ppo_{model_id}_production.zip",
    ]

    for path in possible_paths:
        if os.path.exists(path):
            logger.info(f"Found production model: {path}")
            return path

    logger.warning(f"Production model not found for {model_id}")
    return None


if __name__ == "__main__":
    # Simple test of model zoo
    import asyncio

    async def test_model_zoo():
        print("Testing Model Zoo...")

        # Create manager
        manager = get_model_manager()

        # Test model registration
        print("\n--- Testing Model Registration ---")
        model_id = register_sniper_model(
            version="v12.0.0",
            algorithm=AlgorithmType.PPO
        )
        print(f"Registered model: {model_id}")

        # Test model info retrieval
        info = manager.get_model_info(model_id)
        print(f"Model info: {info}")

        # Test version addition
        dummy_checkpoint = "test_checkpoint.zip"
        manager.add_version(
            model_id=model_id,
            version="v12.1.0",
            checkpoint_path=dummy_checkpoint,
            hyperparameters={"learning_rate": 3e-4},
            performance={"avg_reward": 0.5}
        )
        print(f"Added version v12.1.0")

        # Test champion selection
        champion = manager.select_champion(model_id)
        print(f"Champion: {champion}")

        print("\nAll Model Zoo tests passed!")

    asyncio.run(test_model_zoo())
