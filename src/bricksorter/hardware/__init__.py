"""Hardware controller backends (NXT, EV3, and Mock)."""

from __future__ import annotations

from bricksorter.config import HardwareConfig
from bricksorter.hardware.base import MotionController
from bricksorter.hardware.mock import MockMotionController


def create_controller(config: HardwareConfig, force_mock: bool = False) -> MotionController:
    """Instantiate the configured Mindstorms motion controller."""
    backend = "mock" if force_mock else config.backend.lower()
    if backend == "mock":
        return MockMotionController(config)
    if backend == "nxt":
        from bricksorter.hardware.nxt import NxtMotionController

        return NxtMotionController(config)
    if backend == "ev3":
        from bricksorter.hardware.ev3 import Ev3MotionController

        return Ev3MotionController(config)
    raise ValueError(f"Unsupported hardware backend '{backend}'. Expected 'nxt', 'ev3', or 'mock'.")


__all__ = ["MockMotionController", "MotionController", "create_controller"]
