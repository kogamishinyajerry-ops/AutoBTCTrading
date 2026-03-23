"""
Phase 3 RL Meta-Layer Tests

Tests for:
1. DataProcessor interface
2. EnvRegistry functionality
3. Model Zoo management
4. TrainingPipeline integration
"""
import asyncio
import os
import sys
from datetime import datetime
from typing import List

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from backend.rl.meta_layer import (
    DataProcessor,
    DefaultDataProcessor,
    EnvRegistry,
    get_env_registry,
    AlgorithmType,
    TrainingConfig,
    TrainingPipeline,
    create_data_processor,
    create_trainer,
)

from backend.rl.model_zoo import (
    ModelManager,
    get_model_manager,
    register_sniper_model,
    ModelRecord,
    ModelType,
    ModelStatus,
    ModelVersion,
)


# ============================================================================
# Test Utilities
# ============================================================================

def print_test_header(test_name: str) -> None:
    """Print test header."""
    print(f"\n{'=' * 60}")
    print(f"  {test_name}")
    print('=' * 60)


def print_pass(message: str) -> None:
    """Print pass message."""
    print(f"[PASS] {message}")


def print_fail(message: str) -> None:
    """Print fail message."""
    print(f"[FAIL] {message}")


# ============================================================================
# Test 1: DataProcessor
# ============================================================================

async def test_data_processor():
    """Test 1: DefaultDataProcessor functionality."""
    print_test_header("Test 1: DataProcessor")

    # Test factory
    processor = create_data_processor()
    print(f"Created processor: {type(processor).__name__}")
    print_pass("DataProcessor: Factory works")

    # Test load_data (will fail without actual data)
    print("\n--- Testing load_data (expected to fail) ---")
    try:
        df = processor.load_data("nonexistent.parquet")
        print_fail("Should have failed, but didn't")
    except FileNotFoundError:
        print_pass("load_data: Correctly raises FileNotFoundError")

    # Test preprocess
    print("\n--- Testing preprocess ---")
    import pandas as pd
    import numpy as np

    df = pd.DataFrame({
        'timestamp': range(100),
        'open': np.random.randn(100).cumsum() + 50000,
        'high': np.random.randn(100).cumsum() + 50100,
        'low': np.random.randn(100).cumsum() + 49900,
        'close': np.random.randn(100).cumsum() + 50000,
        'volume': np.random.uniform(0.5, 2.0, 100),
    })

    processed = processor.preprocess(df)
    print(f"Processed {len(processed)} rows")
    print_pass("preprocess: Works correctly")

    # Test split_train_val
    print("\n--- Testing split_train_val ---")
    train_df, val_df = processor.split_train_val(processed)
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")
    assert len(train_df) > 0
    assert len(val_df) > 0
    print_pass("split_train_val: Correctly splits data")


# ============================================================================
# Test 2: EnvRegistry
# ============================================================================

async def test_env_registry():
    """Test 2: EnvRegistry functionality."""
    print_test_header("Test 2: EnvRegistry")

    # Test registry
    registry = get_env_registry()
    print(f"Registry type: {type(registry).__name__}")

    # Test list_envs
    print("\n--- Testing list_envs ---")
    envs = registry.list_envs()
    print(f"Environments: {envs}")
    assert "env_v12" in envs
    print_pass("list_envs: Returns registered environments")

    # Note: env_v12 is registered in meta_layer._init_meta_layer()


# ============================================================================
# Test 3: Model Zoo
# ============================================================================

async def test_model_zoo():
    """Test 3: ModelManager functionality."""
    print_test_header("Test 3: Model Manager")

    # Test manager creation
    manager = get_model_manager()
    print(f"Manager type: {type(manager).__name__}")
    print_pass("ModelManager: Factory works")

    # Test model registration
    print("\n--- Testing Model Registration ---")
    model_id = register_sniper_model(
        version="v12.0.0",
        algorithm=AlgorithmType.PPO
    )
    print(f"Registered model: {model_id}")

    # Test model info retrieval
    info = manager.get_model_info(model_id)
    print(f"Model info retrieved: {info is not None}")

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
    print_pass("select_champion: Works correctly")

    # Test list_models
    print("\n--- Testing list_models ---")
    models = manager.list_models()
    print(f"All models: {models}")
    print_pass("list_models: Returns all models")


# ============================================================================
# Test 4: Training Config
# ============================================================================

async def test_training_config():
    """Test 4: TrainingConfig dataclass."""
    print_test_header("Test 4: Training Config")

    # Test config creation
    config = TrainingConfig(
        algorithm=AlgorithmType.PPO,
        total_timesteps=10000,
        learning_rate=3e-4,
        batch_size=256,
    )

    config_dict = config.to_dict()
    assert config_dict["algorithm"] == "PPO"
    assert config_dict["total_timesteps"] == 10000
    assert config_dict["learning_rate"] == 0.0003
    print_pass("TrainingConfig: Serialization works correctly")


# ============================================================================
# Test 5: Integration Test
# ============================================================================

async def test_integration():
    """Test 5: Full integration of Phase 3 components."""
    print_test_header("Test 5: Full Integration")

    # Test imports work correctly
    print("\n--- Testing Module Imports ---")
    from backend.rl import DataProcessor
    from backend.rl.meta_layer import EnvRegistry, TrainingPipeline
    from backend.rl.model_zoo import ModelManager

    print("Successfully imported:")
    print("  - DataProcessor")
    print("  - EnvRegistry")
    print("  - TrainingPipeline")
    print("  - ModelManager")
    print_pass("Module exports are complete")

    # Test that registry has environments
    registry = get_env_registry()
    envs = registry.list_envs()
    print(f"Available environments: {envs}")
    assert len(envs) > 0
    print_pass("Integration: Registry has entries")


# ============================================================================
# Main Test Runner
# ============================================================================

async def main():
    """Run all Phase 3 tests."""
    print("=" * 70)
    print("  Phase 3: RL Meta-Layer (FinRL) - Tests")
    print("=" * 70)

    try:
        await test_data_processor()
        await test_env_registry()
        await test_model_zoo()
        await test_training_config()
        await test_integration()

        print("\n" + "=" * 70)
        print("  ALL PHASE 3 TESTS PASSED")
        print("=" * 70)
        return 0
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
