"""
RL Package - Reinforcement Learning Components

This package contains RL training infrastructure.
"""

# Import env module directly to avoid circular import
from backend.rl.env_v12 import AutoBTCTradingEnvV12

# Import meta_layer components
from backend.rl.meta_layer import (
    # Data Processing
    DataProcessor,
    DefaultDataProcessor,
    # Environment Registry
    EnvRegistry,
    get_env_registry,
    # Training Configuration
    AlgorithmType,
    TrainingConfig,
    # Model Metadata
    ModelMetadata,
    ModelVersion,
    # RL Trainer
    RLTrainer,
    PPOTrainer,
    A2CTrainer,
    SACTrainer,
    # Training Pipeline
    TrainingPipeline,
    # Factory Functions
    create_trainer,
    create_data_processor,
)

# Import model_zoo components
from backend.rl.model_zoo import (
    # Model Management
    ModelManager,
    get_model_manager,
    # Model Records
    ModelRecord,
    ModelVersion,
    ModelStatus,
    ModelType,
    AlgorithmType,
    # Factory Functions
    register_sniper_model,
    get_production_model,
)

__all__ = [
    # Environments
    "AutoBTCTradingEnvV12",
    # Data Processing
    "DataProcessor",
    "DefaultDataProcessor",
    "EnvRegistry",
    "get_env_registry",
    # Training Configuration
    "AlgorithmType",
    "TrainingConfig",
    # Model Metadata
    "ModelMetadata",
    "ModelVersion",
    # RL Trainer
    "RLTrainer",
    "PPOTrainer",
    "A2CTrainer",
    "SACTrainer",
    # Training Pipeline
    "TrainingPipeline",
    # Factory Functions
    "create_trainer",
    "create_data_processor",
    # Model Management
    "ModelManager",
    "get_model_manager",
    # Model Records
    "ModelRecord",
    "ModelVersion",
    "ModelStatus",
    "ModelType",
    "AlgorithmType",
    # Factory Functions
    "register_sniper_model",
    "get_production_model",
]
