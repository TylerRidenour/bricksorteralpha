"""Simulated Mindstorms controller for offline testing, dry runs, and unit tests."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from bricksorter.config import HardwareConfig
from bricksorter.hardware.base import MotionController

logger = logging.getLogger(__name__)


@dataclass
class MockHardwareState:
    connected: bool = False
    homed: bool = False
    chute_angle_deg: float = 0.0
    conveyor_total_deg: int = 0
    history: list[str] = field(default_factory=list)


class MockMotionController(MotionController):
    """In-memory controller that records every motor action without real hardware."""

    def __init__(self, config: HardwareConfig) -> None:
        self.config = config
        self.state = MockHardwareState()

    def connect(self) -> None:
        self.state.connected = True
        self.state.history.append("connect")
        logger.info("[MOCK] Connected (conveyor=Port %s, chute=Port %s)",
                    self.config.conveyor.port, self.config.chute.port)

    def disconnect(self) -> None:
        self.state.connected = False
        self.state.history.append("disconnect")
        logger.info("[MOCK] Disconnected")

    def home_chute(self) -> float:
        self.state.chute_angle_deg = 0.0
        self.state.homed = True
        self.state.history.append("home_chute")
        logger.info("[MOCK] Chute homed to 0.0 deg")
        return 0.0

    def move_chute_to_angle(self, target_angle_deg: float) -> float:
        self.state.chute_angle_deg = float(target_angle_deg)
        self.state.history.append(f"move_chute:{target_angle_deg:.1f}")
        logger.info("[MOCK] Chute moved to %.1f deg", target_angle_deg)
        return self.state.chute_angle_deg

    def move_chute_to_bin(self, bin_id: str) -> float:
        if bin_id not in self.config.chute.bins:
            raise KeyError(f"Unknown bin_id '{bin_id}'. Configured bins: {list(self.config.chute.bins)}")
        target = self.config.chute.bins[bin_id].angle_deg
        self.state.history.append(f"move_bin:{bin_id}")
        return self.move_chute_to_angle(target)

    def jog_chute(self, delta_deg: float) -> float:
        return self.move_chute_to_angle(self.state.chute_angle_deg + delta_deg)

    def get_chute_angle(self) -> float:
        return self.state.chute_angle_deg

    def advance_conveyor(self, degrees: int | None = None) -> None:
        step = self.config.conveyor.feed_degrees if degrees is None else degrees
        self.state.conveyor_total_deg += step
        self.state.history.append(f"advance_conveyor:{step}")
        logger.debug("[MOCK] Conveyor advanced %d deg", step)

    def dispense_brick(self, degrees: int | None = None) -> None:
        step = self.config.conveyor.drop_degrees if degrees is None else degrees
        self.state.conveyor_total_deg += step
        self.state.history.append(f"dispense_brick:{step}")
        logger.debug("[MOCK] Brick dispensed (%d deg)", step)

    def is_brick_triggered(self) -> bool | None:
        if self.config.sensors.brick_trigger_port is None:
            return None
        return True

    def emergency_stop(self) -> None:
        self.state.history.append("emergency_stop")
        logger.warning("[MOCK] Emergency stop triggered")
