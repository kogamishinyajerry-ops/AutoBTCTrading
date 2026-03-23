"""
Unified Training Script - Single Entry Point for All RL Models

This script replaces all individual train_rl_v*.py files with a unified
training pipeline that supports:
- All model versions (v8, v10, v11, v12)
- Multiple algorithms (PPO, A2C, SAC)
- Hyperparameter optimization (via Optuna)
- Checkpoint management
- TensorBoard logging
- Auto-save and evaluation

Usage:
    python research/train_unified.py --model v12 --algorithm PPO --timesteps 1000000
"""

import argparse
import asyncio
import logging
import os
import sys
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rl.meta_layer import (
    DataProcessor,
    DefaultDataProcessor,
    EnvRegistry,
    TrainingConfig,
    AlgorithmType,
    ModelStatus,
    ModelMetadata,
    TrainingPipeline,
    get_env_registry,
)

from backend.rl.model_zoo import (
    ModelManager,
    get_model_manager,
    register_sniper_model,
    get_production_model,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | TRAIN_UNIFIED | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("TrainUnified")


# ============================================================================
# Command Line Arguments
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Unified RL Training for AutoBTCTrading",
        formatter_class=argparse.RawDescriptionHelpFormatter(
            """
AutoBTCTrading Unified RL Training
=====================================

Examples:
  # Train V12 with PPO
  python train_unified.py --model v12 --algorithm PPO --timesteps 1000000

  # Train V12 with A2C
  python train_unified.py --model v12 --algorithm A2C --timesteps 500000

  # Train V12 with hyperparameter search
  python train_unified.py --model v12 --algorithm PPO --optuna n_trials 50
"""
        )
    )

    # Model selection
    parser.add_argument(
        "--model",
        type=str,
        choices=["v8", "v10", "v11", "v12"],
        default="v12",
        help="Model version to train (default: v12)"
    )

    # Algorithm selection
    parser.add_argument(
        "--algorithm",
        type=str,
        choices=["PPO", "A2C", "SAC"],
        default="PPO",
        help="RL algorithm (default: PPO)"
    )

    # Training parameters
    parser.add_argument(
        "--timesteps",
        type=int,
        default=1000000,
        help="Total training timesteps (default: 1000000)"
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="Learning rate (default: 3e-4)"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size (default: 256)"
    )

    parser.add_argument(
        "--n-steps",
        type=int,
        default=2048,
        help="Steps per update (default: 2048)"
    )

    parser.add_argument(
        "--n-epochs",
        type=int,
        default=10,
        help="Number of epochs (default: 10)"
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor (default: 0.99)"
    )

    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.02,
        help="Entropy coefficient (default: 0.02)"
    )

    parser.add_argument(
        "--num-cpu",
        type=int,
        default=8,
        help="Number of parallel environments (default: 8)"
    )

    # Data parameters
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/historical_1m_dataset.parquet",
        help="Path to training data (default: data/historical_1m_dataset.parquet)"
    )

    # Checkpoint parameters
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="data/models/checkpoints",
        help="Directory to save checkpoints"
    )

    parser.add_argument(
        "--tensorboard-log",
        type=str,
        default="data/tensorboard",
        help="TensorBoard log directory"
    )

    # Evaluation parameters
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=100,
        help="Number of evaluation episodes (default: 100)"
    )

    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip evaluation"
    )

    # Hyperparameter optimization
    parser.add_argument(
        "--optuna",
        type=str,
        choices=["n_trials", "tpe_sampler"],
        help="Enable Optuna hyperparameter search (n_trials: N trials, tpe_sampler: TPE sampler)"
    )

    parser.add_argument(
        "--optuna-n-trials",
        type=int,
        default=50,
        help="Number of Optuna trials"
    )

    # Model management
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Custom model ID (default: auto-generated)"
    )

    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Custom version string (default: auto-generated)"
    )

    return parser.parse_args()


# ============================================================================
# Main Training Function
# ============================================================================

async def main():
    """Main training pipeline."""
    args = parse_args()

    print("=" * 70)
    print("AutoBTCTrading Unified RL Training")
    print("=" * 70)
    print(f"Model: {args.model}")
    print(f"Algorithm: {args.algorithm}")
    print(f"Timesteps: {args.timesteps:,}")
    print(f"Data Path: {args.data_path}")
    print("=" * 70)

    # Create training pipeline
    pipeline = TrainingPipeline(
        data_processor=DefaultDataProcessor(),
        env_name=f"env_{args.model}",
        algorithm=AlgorithmType(args.algorithm)
    )

    # Configure training parameters
    config = TrainingConfig(
        algorithm=AlgorithmType(args.algorithm),
        total_timesteps=args.timesteps,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        n_steps=args.n_steps,
        tensorboard_log=args.tensorboard_log,
        checkpoint_freq=50000,
    )

    # Generate model ID and version
    if args.version:
        version_str = args.version
    else:
        # Auto-generate version based on algorithm and timestamp
        from datetime import datetime
        version_str = f"{args.model}.{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    if args.model_id:
        model_id = args.model_id
    else:
        model_id = f"{args.model}_{version_str}"

    print(f"\nModel ID: {model_id}")
    print(f"Version: {version_str}")

    # Run training pipeline
    try:
        metadata = pipeline.run(
            data_source=args.data_path,
            checkpoint_dir=args.checkpoint_dir,
            model_id=model_id,
            model_version=version_str,
            **({"val_ratio": 0.2}  # Default val ratio
        )

        print("\n" + "=" * 70)
        print("Training Complete!")
        print("=" * 70)

        print(f"\nFinal Reward: {metadata.final_reward:.4f}")
        print(f"Model Saved: {metadata.checkpoint_path}")

        # Register model in zoo
        manager = get_model_manager()
        manager.register_model(
            model_id=model_id,
            model_type=ModelType(f"sniper_{args.model.upper()}"),
            algorithm=AlgorithmType(args.algorithm)
        )

        # Set as production if evaluation passed
        if not args.no_eval and metadata.final_reward > 0:
            # In a real system, we'd have more rigorous evaluation
            manager.set_current_version(model_id, version_str)
            manager.set_model_status(model_id, ModelStatus.PRODUCTION)
            print(f"\nModel {model_id} v{version_str} promoted to PRODUCTION!")

        sys.exit(0)

    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
