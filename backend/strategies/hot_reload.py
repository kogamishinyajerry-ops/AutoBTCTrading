"""
Strategy Hot-Reload - Dynamic Strategy Loading System

This module provides a file watcher for automatic strategy reloading.
When a strategy file changes, the new version is loaded and
the change is notified via Redis.

Features:
- File system watching (using watchdog library)
- Strategy reload with error handling
- Redis notification for brain service
- Rollback support on load failure
"""

import asyncio
import hashlib
import importlib
import inspect
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d | %(levelname)s | HOT_RELOAD | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("HotReload")


# ============================================================================
# Hot-Reload Configuration
# ============================================================================

@dataclass
class ReloadConfig:
    """
    Configuration for hot reload system.

    Attributes:
        strategies_dir: Directory containing strategy files
        enable_redis_notification: Enable Redis notifications
        redis_url: Redis connection URL
        reload_cooldown_sec: Minimum time between reloads (default: 2s)
        enable_rollback: Rollback to previous version on error
        max_rollback_attempts: Max rollback attempts (default: 3)
    """
    strategies_dir: str = ""
    enable_redis_notification: bool = True
    redis_url: str = "redis://localhost:6379/0"
    reload_cooldown_sec: float = 2.0
    enable_rollback: bool = True
    max_rollback_attempts: int = 3


@dataclass
class ReloadEvent:
    """
    Event data for strategy reload.

    Attributes:
        strategy_name: Name of the strategy
        timestamp: When the reload occurred
        status: SUCCESS, FAILED, or ROLLBACK
        old_checksum: Previous file checksum
        new_checksum: New file checksum
        error_message: Error message if failed
        rollback_from: Version rolled back from (if applicable)
    """
    strategy_name: str
    timestamp: datetime = None
    status: str = "SUCCESS"
    old_checksum: str = ""
    new_checksum: str = ""
    error_message: str = ""
    rollback_from: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "strategy_name": self.strategy_name,
            "timestamp": self.timestamp.isoformat(),
            "status": self.status,
            "old_checksum": self.old_checksum,
            "new_checksum": self.new_checksum,
            "error_message": self.error_message,
            "rollback_from": self.rollback_from,
            "metadata": self.metadata,
        }


# ============================================================================
# Hot Reload Manager
# ============================================================================

class HotReloadManager:
    """
    Manager for strategy hot-reload functionality.

    This class:
    1. Monitors strategy files for changes
    2. Calculates checksums to detect changes
    3. Reloads strategy modules on change
    4. Notifies Redis of strategy changes
    5. Supports rollback on reload failure

    Usage:
        manager = HotReloadManager(config)
        manager.start()

        # Register callback for reload events
        @manager.on_reload
        async def handle_reload(event: ReloadEvent):
            print(f"Strategy {event.strategy_name} reloaded: {event.status}")
    """

    def __init__(self, config: Optional[ReloadConfig] = None):
        """
        Initialize HotReloadManager.

        Args:
            config: Reload configuration
        """
        self.config = config or ReloadConfig()
        self._running = False
        self._file_checksums: Dict[str, str] = {}
        self._previous_versions: Dict[str, Any] = {}
        self._rollback_counts: Dict[str, int] = {}
        self._last_reload_time: float = 0.0
        self._reload_callbacks: List[Callable] = []

        # Redis client for notifications
        self._redis_client = None

        logger.info(f"HotReloadManager initialized for dir: {self.config.strategies_dir}")

    # ========================================================================
    # Public Methods
    # ========================================================================

    async def start(self) -> None:
        """Start the hot reload monitoring loop."""
        if self._running:
            logger.warning("HotReloadManager is already running")
            return

        if not self.config.strategies_dir:
            logger.error("No strategies_dir specified")
            raise ValueError("strategies_dir must be specified")

        self._running = True

        # Initialize checksums
        await self._initialize_checksums()

        # Connect to Redis if notifications enabled
        if self.config.enable_redis_notification:
            await self._connect_redis()

        # Start monitoring loop
        logger.info("Hot reload monitoring started")
        asyncio.create_task(self._monitor_loop())

    async def stop(self) -> None:
        """Stop the hot reload monitoring."""
        self._running = False
        if self._redis_client:
            await self._redis_client.close()
        logger.info("Hot reload monitoring stopped")

    def on_reload(self, callback: Callable[[ReloadEvent], Any]) -> None:
        """
        Register a callback for reload events.

        Args:
            callback: Function to call when a strategy is reloaded
        """
        self._reload_callbacks.append(callback)

    async def force_reload(self, strategy_name: str) -> Optional[ReloadEvent]:
        """
        Force a reload of a specific strategy.

        Args:
            strategy_name: Name of the strategy to reload

        Returns:
            ReloadEvent with the result
        """
        logger.info(f"Forcing reload of strategy: {strategy_name}")
        return await self._reload_strategy(strategy_name)

    async def reload_all_strategies(self) -> List[ReloadEvent]:
        """
        Reload all strategies in the directory.

        Returns:
            List of ReloadEvents for each strategy
        """
        logger.info("Reloading all strategies")
        events = []

        for strategy_name in self._file_checksums.keys():
            event = await self._reload_strategy(strategy_name)
            events.append(event)

        return events

    # ========================================================================
    # Private Methods
    # ========================================================================

    async def _monitor_loop(self) -> None:
        """Main monitoring loop for file changes."""
        while self._running:
            try:
                # Check for file changes
                await self._check_file_changes()

                # Sleep for configured interval
                await asyncio.sleep(1.0)  # Check every second

            except Exception as e:
                logger.error(f"Error in monitor loop: {e}", exc_info=True)
                await asyncio.sleep(5.0)  # Back off on error

    async def _initialize_checksums(self) -> None:
        """Initialize checksums for all strategy files."""
        strategies_dir = Path(self.config.strategies_dir)
        if not strategies_dir.exists():
            logger.error(f"Strategies directory not found: {strategies_dir}")
            return

        for py_file in strategies_dir.glob("*.py"):
            if py_file.name.startswith("_"):
                continue  # Skip private files

            strategy_name = py_file.stem
            checksum = self._calculate_file_checksum(py_file)
            self._file_checksums[strategy_name] = checksum

            logger.debug(f"Initial checksum for {strategy_name}: {checksum[:8]}...")

    async def _check_file_changes(self) -> None:
        """Check for file changes and trigger reloads."""
        # Check cooldown
        now = time.time()
        if now - self._last_reload_time < self.config.reload_cooldown_sec:
            return

        # Scan for changes
        changed_files = []

        strategies_dir = Path(self.config.strategies_dir)
        for py_file in strategies_dir.glob("*.py"):
            if py_file.name.startswith("_"):
                continue

            strategy_name = py_file.stem
            current_checksum = self._calculate_file_checksum(py_file)

            if current_checksum != self._file_checksums.get(strategy_name):
                changed_files.append((strategy_name, py_file, current_checksum))

        # Reload changed strategies
        for strategy_name, py_file, new_checksum in changed_files:
            old_checksum = self._file_checksums.get(strategy_name, "")

            # Trigger reload
            event = await self._reload_strategy(
                strategy_name,
                old_checksum,
                new_checksum
            )

            # Update checksum on success
            if event.status == "SUCCESS":
                self._file_checksums[strategy_name] = new_checksum
                self._last_reload_time = time.time()

    async def _reload_strategy(
        self,
        strategy_name: str,
        old_checksum: str = "",
        new_checksum: str = ""
    ) -> ReloadEvent:
        """
        Reload a single strategy module.

        Args:
            strategy_name: Name of the strategy
            old_checksum: Previous checksum
            new_checksum: New checksum

        Returns:
            ReloadEvent with result
        """
        event = ReloadEvent(
            strategy_name=strategy_name,
            old_checksum=old_checksum,
            new_checksum=new_checksum,
        )

        module_name = f"strategies.{strategy_name}"

        try:
            # Save current version for rollback
            if self.config.enable_rollback:
                await self._save_version_for_rollback(module_name)

            # Reload the module
            if module_name in sys.modules:
                # Module already loaded, reload it
                module = sys.modules[module_name]
                importlib.reload(module)
                logger.info(f"Reloaded module: {module_name}")
            else:
                # Import the module
                importlib.import_module(module_name)
                logger.info(f"Imported module: {module_name}")

            event.status = "SUCCESS"
            event.metadata["reload_method"] = "importlib.reload"

        except Exception as e:
            logger.error(f"Failed to reload {strategy_name}: {e}", exc_info=True)

            # Attempt rollback
            if self.config.enable_rollback:
                rollback_success = await self._rollback_strategy(module_name)
                if rollback_success:
                    event.status = "ROLLBACK"
                    event.rollback_from = module_name
                    event.error_message = f"Rolled back due to error: {str(e)}"
                else:
                    event.status = "FAILED"
                    event.error_message = f"Failed to reload and rollback: {str(e)}"
            else:
                event.status = "FAILED"
                event.error_message = str(e)

        # Notify callbacks
        for callback in self._reload_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(event)
                else:
                    callback(event)
            except Exception as e:
                logger.error(f"Error in reload callback: {e}")

        # Notify Redis
        if self.config.enable_redis_notification and self._redis_client:
            await self._notify_redis(event)

        return event

    async def _save_version_for_rollback(self, module_name: str) -> None:
        """
        Save current module version for potential rollback.

        Args:
            module_name: Module name
        """
        if module_name not in sys.modules:
            return

        module = sys.modules[module_name]

        # Save the module's code objects
        saved_version = {
            "module": module,
            "classes": {},
            "functions": {},
        }

        # Save classes
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__ == module_name:
                saved_version["classes"][name] = obj

        # Save functions
        for name, obj in inspect.getmembers(module, inspect.isfunction):
            if obj.__module__ == module_name:
                saved_version["functions"][name] = obj

        self._previous_versions[module_name] = saved_version
        logger.debug(f"Saved version for rollback: {module_name}")

    async def _rollback_strategy(self, module_name: str) -> bool:
        """
        Rollback a strategy to its previous version.

        Args:
            module_name: Module name to rollback

        Returns:
            True if rollback successful, False otherwise
        """
        if module_name not in self._previous_versions:
            logger.warning(f"No previous version to rollback: {module_name}")
            return False

        rollback_count = self._rollback_counts.get(module_name, 0)
        if rollback_count >= self.config.max_rollback_attempts:
            logger.error(f"Max rollback attempts reached for {module_name}")
            return False

        saved_version = self._previous_versions[module_name]

        try:
            module = sys.modules[module_name]

            # Restore classes
            for name, obj in saved_version["classes"].items():
                setattr(module, name, obj)

            # Restore functions
            for name, obj in saved_version["functions"].items():
                setattr(module, name, obj)

            self._rollback_counts[module_name] = rollback_count + 1
            logger.info(f"Rolled back {module_name} (attempt {rollback_count + 1})")
            return True

        except Exception as e:
            logger.error(f"Rollback failed for {module_name}: {e}")
            return False

    async def _connect_redis(self) -> None:
        """Connect to Redis for notifications."""
        import redis.asyncio as redis

        redis_url = self.config.redis_url

        if redis_url.startswith("mock://"):
            from unittest.mock import AsyncMock
            self._redis_client = AsyncMock()
            logger.warning("Using mock Redis client for testing")
        else:
            self._redis_client = redis.from_url(redis_url)
            try:
                await self._redis_client.ping()
                logger.info("Connected to Redis for hot-reload notifications")
            except Exception as e:
                logger.error(f"Failed to connect to Redis: {e}")

    async def _notify_redis(self, event: ReloadEvent) -> None:
        """
        Notify Redis of strategy reload event.

        Args:
            event: Reload event to notify
        """
        try:
            payload = {
                "type": "strategy_reload",
                "timestamp": time.time(),
                "event": event.to_dict(),
            }

            await self._redis_client.publish(
                "nexus:brain:config",
                json.dumps(payload)
            )

            logger.debug(f"Notified Redis of reload: {event.strategy_name}")

        except Exception as e:
            logger.error(f"Failed to notify Redis: {e}")

    @staticmethod
    def _calculate_file_checksum(file_path: Path) -> str:
        """
        Calculate SHA-256 checksum of a file.

        Args:
            file_path: Path to the file

        Returns:
            Hexadecimal checksum string
        """
        sha256 = hashlib.sha256()

        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha256.update(chunk)

        return sha256.hexdigest()

    def get_strategy_list(self) -> List[str]:
        """
        Get list of available strategies.

        Returns:
            List of strategy names
        """
        return list(self._file_checksums.keys())

    def get_checksum(self, strategy_name: str) -> Optional[str]:
        """
        Get current checksum for a strategy.

        Args:
            strategy_name: Strategy name

        Returns:
            Checksum or None if not found
        """
        return self._file_checksums.get(strategy_name)


# ============================================================================
# Standalone File Watcher (Alternative to poll-based)
# ============================================================================

class FileWatcherHotReload(HotReloadManager):
    """
    Hot reload using watchdog for instant file change detection.

    This is an alternative implementation that uses the watchdog library
    for event-based file watching instead of polling.

    Requires: pip install watchdog
    """

    async def start(self) -> None:
        """Start watchdog-based monitoring."""
        if self._running:
            logger.warning("HotReloadManager is already running")
            return

        self._running = True

        # Initialize checksums
        await self._initialize_checksums()

        # Connect to Redis
        if self.config.enable_redis_notification:
            await self._connect_redis()

        # Start watchdog
        logger.info("Starting watchdog-based hot reload")
        asyncio.create_task(self._watchdog_loop())

    async def _watchdog_loop(self) -> None:
        """Watchdog monitoring loop."""
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler

            # Create handler
            handler = StrategyReloadHandler(self)

            # Start observer
            observer = Observer()
            observer.schedule(handler, self.config.strategies_dir, recursive=False)
            observer.start()

            logger.info(f"Watchdog monitoring: {self.config.strategies_dir}")

            # Keep running
            while self._running:
                await asyncio.sleep(1.0)

            observer.stop()
            observer.join()

        except ImportError:
            logger.warning("watchdog not installed, falling back to poll-based monitoring")
            # Fall back to parent class implementation
            await super().start()
        except Exception as e:
            logger.error(f"Error in watchdog loop: {e}", exc_info=True)


class StrategyReloadHandler:
    """
    FileSystemEventHandler for strategy file changes.

    This class handles watchdog events and triggers reloads.
    """

    def __init__(self, manager: HotReloadManager):
        """
        Initialize handler.

        Args:
            manager: HotReloadManager instance
        """
        self.manager = manager

    def on_modified(self, event):
        """
        Handle file modification event.

        Args:
            event: FileSystemEvent
        """
        if event.is_directory:
            return

        file_path = Path(event.src_path)
        if file_path.name.startswith("_"):
            return  # Skip private files

        strategy_name = file_path.stem

        # Trigger reload
        asyncio.create_task(self.manager._reload_strategy(strategy_name))

    def on_created(self, event):
        """Handle file creation event."""
        self.on_modified(event)

    def on_moved(self, event):
        """Handle file move event."""
        self.on_modified(event)


# ============================================================================
# Factory Function
# ============================================================================

def create_hot_reload_manager(
    strategies_dir: str,
    enable_redis: bool = True,
    redis_url: Optional[str] = None,
    **kwargs
) -> HotReloadManager:
    """
    Factory function to create HotReloadManager.

    Args:
        strategies_dir: Directory containing strategy files
        enable_redis: Enable Redis notifications
        redis_url: Optional Redis connection URL
        **kwargs: Additional configuration

    Returns:
        HotReloadManager instance
    """
    config = ReloadConfig(
        strategies_dir=strategies_dir,
        enable_redis_notification=enable_redis,
        redis_url=redis_url or "redis://localhost:6379/0",
        **kwargs
    )
    return HotReloadManager(config)


if __name__ == "__main__":
    # Test the hot reload manager
    import asyncio

    async def test_hot_reload():
        print("Creating Hot Reload Manager...")

        # Create manager (using project strategies directory)
        strategies_dir = "D:/ydj/AutoBTCTrading/backend/strategies"

        manager = create_hot_reload_manager(
            strategies_dir=strategies_dir,
            enable_redis=False,  # Disable Redis for local test
            reload_cooldown_sec=1.0
        )

        # Register callback
        @manager.on_reload
        async def on_reload_event(event: ReloadEvent):
            print(f"\n[RELOAD] {event.strategy_name}: {event.status}")
            print(f"  Old checksum: {event.old_checksum[:8]}...")
            print(f"  New checksum: {event.new_checksum[:8]}...")
            if event.error_message:
                print(f"  Error: {event.error_message}")

        # Start monitoring
        await manager.start()

        print(f"Monitoring strategies in: {strategies_dir}")
        print(f"Available strategies: {manager.get_strategy_list()}")
        print("\nModify a strategy file to test hot reload...")
        print("Press Ctrl+C to stop\n")

        # Keep running
        try:
            while True:
                await asyncio.sleep(1.0)
        except KeyboardInterrupt:
            print("\nStopping...")
            await manager.stop()

    asyncio.run(test_hot_reload())
