"""LEGO Mindstorms EV3 real-time USB/Bluetooth controller using ev3-dc.

Included alongside NxtMotionController because EV3 sensors (Touch 45507, Color 45506,
IR 45509) only work natively on an EV3 intelligent brick. Switch `backend: "ev3"` in
config/hardware.yaml if your intelligent brick is an EV3.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from bricksorter.config import HardwareConfig
from bricksorter.hardware.base import MotionController

logger = logging.getLogger(__name__)


class Ev3MotionController(MotionController):
    """Controls Conveyor (Port A) and Rotating Chute (Port B) on a Mindstorms EV3 brick."""

    def __init__(self, config: HardwareConfig) -> None:
        self.config = config
        self._ev3: Any = None
        self._conveyor: Any = None
        self._chute: Any = None
        self._home_sensor: Any = None
        self._trigger_sensor: Any = None
        self._chute_zero_pos: int = 0

    def connect(self) -> None:
        try:
            import ev3_dc as ev3
        except ImportError as exc:
            raise RuntimeError(
                "ev3-dc is not installed. Run: pip install -e .[ev3]"
            ) from exc

        protocol = ev3.USB if self.config.connection.ev3_protocol == "USB" else ev3.BLUETOOTH
        kwargs: dict[str, Any] = {"protocol": protocol}
        if self.config.connection.ev3_host:
            kwargs["host"] = self.config.connection.ev3_host

        logger.info("Connecting to Mindstorms EV3 brick via %s...", self.config.connection.ev3_protocol)
        self._ev3 = ev3.EV3(**kwargs)

        port_map = {
            "A": ev3.PORT_A,
            "B": ev3.PORT_B,
            "C": ev3.PORT_C,
            "D": ev3.PORT_D,
        }
        sensor_map = {
            1: ev3.PORT_1,
            2: ev3.PORT_2,
            3: ev3.PORT_3,
            4: ev3.PORT_4,
        }

        conv_port = port_map[self.config.conveyor.port.upper()]
        chute_port = port_map[self.config.chute.port.upper()]

        self._conveyor = ev3.Motor(conv_port, ev3_obj=self._ev3)
        self._chute = ev3.Motor(chute_port, ev3_obj=self._ev3)

        if self.config.chute.home_sensor_port is not None:
            self._home_sensor = ev3.Touch(
                sensor_map[self.config.chute.home_sensor_port], ev3_obj=self._ev3
            )
            logger.info("EV3 chute home touch sensor bound to Port %d", self.config.chute.home_sensor_port)

        if self.config.sensors.brick_trigger_port is not None:
            sport = sensor_map[self.config.sensors.brick_trigger_port]
            stype = self.config.sensors.brick_trigger_type
            if stype == "ir_proximity":
                self._trigger_sensor = ev3.Infrared(sport, ev3_obj=self._ev3)
            else:
                self._trigger_sensor = ev3.Color(sport, ev3_obj=self._ev3)
            logger.info("EV3 brick trigger sensor (%s) bound to Port %d",
                        stype, self.config.sensors.brick_trigger_port)

        self._chute_zero_pos = self._read_raw_chute_pos()
        logger.info("Connected to EV3 brick successfully.")

    def disconnect(self) -> None:
        if self._ev3 is None:
            return
        try:
            self.emergency_stop()
        finally:
            try:
                self._ev3.__exit__(None, None, None)
            except Exception:
                logger.debug("Error closing EV3 connection", exc_info=True)
            self._ev3 = None
            logger.info("Disconnected from EV3 brick.")

    def _read_raw_chute_pos(self) -> int:
        raw = int(self._chute.position)
        return -raw if self.config.chute.invert else raw

    def get_chute_angle(self) -> float:
        return float(self._read_raw_chute_pos() - self._chute_zero_pos)

    def home_chute(self) -> float:
        if self._chute is None:
            raise RuntimeError("EV3 controller is not connected.")

        if self._home_sensor is None:
            logger.info("No home touch sensor configured; setting current chute position as 0.0 deg.")
            self._chute_zero_pos = self._read_raw_chute_pos()
            return 0.0

        logger.info("Homing EV3 chute toward Port %d touch sensor...", self.config.chute.home_sensor_port)
        direction = -1 if self.config.chute.home_power < 0 else 1
        if self.config.chute.invert:
            direction = -direction

        speed = abs(self.config.chute.home_power)
        deadline = time.monotonic() + self.config.chute.home_timeout_s
        try:
            if not self._home_sensor.touched:
                self._chute.start_move(speed=speed, direction=direction)
                while not self._home_sensor.touched:
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"EV3 chute homing timed out after {self.config.chute.home_timeout_s}s."
                        )
                    time.sleep(0.01)
            self._chute.stop(brake=True)
            time.sleep(0.1)
        except Exception:
            self._chute.stop(brake=False)
            raise

        backoff = abs(self.config.chute.home_backoff_deg)
        if backoff > 0:
            self._chute.start_move_by(backoff, speed=abs(self.config.chute.power), direction=-direction, brake=True)
            while self._chute.busy:
                time.sleep(0.01)

        self._chute_zero_pos = self._read_raw_chute_pos()
        logger.info("EV3 chute homed cleanly (zero pos=%d).", self._chute_zero_pos)
        return 0.0

    def move_chute_to_angle(self, target_angle_deg: float) -> float:
        if self._chute is None:
            raise RuntimeError("EV3 controller is not connected.")

        current = self.get_chute_angle()
        delta = float(target_angle_deg) - current
        if abs(delta) < 2.0:
            return current

        direction = 1 if delta > 0 else -1
        if self.config.chute.invert:
            direction = -direction

        self._chute.start_move_by(
            round(abs(delta)),
            speed=abs(self.config.chute.power),
            direction=direction,
            brake=True,
        )
        while self._chute.busy:
            time.sleep(0.01)
        time.sleep(self.config.chute.settle_seconds)
        return self.get_chute_angle()

    def move_chute_to_bin(self, bin_id: str) -> float:
        if bin_id not in self.config.chute.bins:
            raise KeyError(f"Unknown bin_id '{bin_id}'. Configured bins: {list(self.config.chute.bins)}")
        return self.move_chute_to_angle(self.config.chute.bins[bin_id].angle_deg)

    def jog_chute(self, delta_deg: float) -> float:
        return self.move_chute_to_angle(self.get_chute_angle() + delta_deg)

    def _run_conveyor_degrees(self, degrees: int) -> None:
        if self._conveyor is None:
            raise RuntimeError("EV3 controller is not connected.")
        direction = -1 if self.config.conveyor.invert else 1
        self._conveyor.start_move_by(
            abs(int(degrees)),
            speed=abs(self.config.conveyor.power),
            direction=direction,
            brake=True,
        )
        while self._conveyor.busy:
            time.sleep(0.01)
        time.sleep(self.config.conveyor.settle_seconds)

    def advance_conveyor(self, degrees: int | None = None) -> None:
        step = self.config.conveyor.feed_degrees if degrees is None else degrees
        self._run_conveyor_degrees(step)

    def dispense_brick(self, degrees: int | None = None) -> None:
        step = self.config.conveyor.drop_degrees if degrees is None else degrees
        self._run_conveyor_degrees(step)

    def is_brick_triggered(self) -> bool | None:
        if self._trigger_sensor is None:
            return None
        stype = self.config.sensors.brick_trigger_type
        threshold = self.config.sensors.brick_trigger_threshold
        if stype == "ir_proximity":
            return float(self._trigger_sensor.distance) <= threshold
        return float(self._trigger_sensor.reflected) >= threshold

    def emergency_stop(self) -> None:
        for motor in (self._conveyor, self._chute):
            if motor is not None:
                try:
                    motor.stop(brake=False)
                except Exception:
                    logger.debug("Ignoring error during EV3 motor stop", exc_info=True)
