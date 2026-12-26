"""Abstract motion controller interface for conveyor + rotating chute hardware."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType


class MotionController(ABC):
    """Common interface implemented by NXT, EV3, and Mock hardware controllers."""

    @abstractmethod
    def connect(self) -> None:
        """Open connection to the brick and initialize motor/sensor handles."""

    @abstractmethod
    def disconnect(self) -> None:
        """Stop all motors safely and close the connection."""

    @abstractmethod
    def home_chute(self) -> float:
        """Home the rotating chute to 0 degrees and return the resulting angle."""

    @abstractmethod
    def move_chute_to_angle(self, target_angle_deg: float) -> float:
        """Rotate chute to an absolute angle (degrees relative to home) and return actual angle."""

    @abstractmethod
    def move_chute_to_bin(self, bin_id: str) -> float:
        """Rotate chute to the configured angle for `bin_id`."""

    @abstractmethod
    def jog_chute(self, delta_deg: float) -> float:
        """Move chute by a relative angle (used during interactive bin calibration)."""

    @abstractmethod
    def get_chute_angle(self) -> float:
        """Read the chute motor tachometer position relative to home (degrees)."""

    @abstractmethod
    def advance_conveyor(self, degrees: int | None = None) -> None:
        """Step the conveyor forward to bring the next brick into the scan zone."""

    @abstractmethod
    def dispense_brick(self, degrees: int | None = None) -> None:
        """Push the classified brick off the conveyor into the positioned chute."""

    @abstractmethod
    def is_brick_triggered(self) -> bool | None:
        """Read optional brick-presence sensor (None if no trigger sensor is configured)."""

    @abstractmethod
    def emergency_stop(self) -> None:
        """Immediately halt all motors."""

    def __enter__(self) -> MotionController:
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.disconnect()
