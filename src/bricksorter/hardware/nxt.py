"""LEGO Mindstorms NXT real-time USB controller using nxt-python 3.x."""

from __future__ import annotations

import logging
import time
from typing import Any

from bricksorter.config import HardwareConfig
from bricksorter.hardware.base import MotionController

logger = logging.getLogger(__name__)


def _nxt_motor_port(nxt_motor_mod: Any, port_letter: str) -> Any:
    mapping = {
        "A": nxt_motor_mod.Port.A,
        "B": nxt_motor_mod.Port.B,
        "C": nxt_motor_mod.Port.C,
    }
    key = port_letter.upper()
    if key not in mapping:
        raise ValueError(f"Invalid NXT motor port '{port_letter}'. Must be A, B, or C.")
    return mapping[key]


def _nxt_sensor_port(nxt_sensor_mod: Any, port_num: int) -> Any:
    mapping = {
        1: nxt_sensor_mod.Port.S1,
        2: nxt_sensor_mod.Port.S2,
        3: nxt_sensor_mod.Port.S3,
        4: nxt_sensor_mod.Port.S4,
    }
    if port_num not in mapping:
        raise ValueError(f"Invalid NXT sensor port '{port_num}'. Must be 1-4.")
    return mapping[port_num]


class NxtMotionController(MotionController):
    """Controls Conveyor (Port A) and Rotating Chute (Port B) on a Mindstorms NXT brick.

    Note on sensors: Only genuine NXT sensors work natively on an NXT brick
    (EV3 Color and EV3 IR sensors use UART and are NOT compatible with NXT).
    EV3 Large/Medium motors DO work on NXT motor ports.
    """

    def __init__(self, config: HardwareConfig) -> None:
        self.config = config
        self._brick: Any = None
        self._conveyor_motor: Any = None
        self._chute_motor: Any = None
        self._home_sensor: Any = None
        self._trigger_sensor: Any = None
        self._chute_zero_tacho: int = 0

    def connect(self) -> None:
        try:
            import nxt.locator
            import nxt.motor
            import nxt.sensor
            import nxt.sensor.generic
        except ImportError as exc:
            raise RuntimeError(
                "nxt-python is not installed. Run: pip install -e .[nxt]"
            ) from exc

        logger.info("Connecting to Mindstorms NXT brick...")
        if self.config.connection.nxt_host:
            self._brick = nxt.locator.find(host=self.config.connection.nxt_host)
        else:
            self._brick = nxt.locator.find()

        self._conveyor_motor = self._brick.get_motor(
            _nxt_motor_port(nxt.motor, self.config.conveyor.port)
        )
        self._chute_motor = self._brick.get_motor(
            _nxt_motor_port(nxt.motor, self.config.chute.port)
        )

        if self.config.chute.home_sensor_port is not None:
            port = _nxt_sensor_port(nxt.sensor, self.config.chute.home_sensor_port)
            self._home_sensor = nxt.sensor.generic.Touch(self._brick, port)
            logger.info("NXT chute home touch sensor bound to Port S%d", self.config.chute.home_sensor_port)

        if self.config.sensors.brick_trigger_port is not None:
            port = _nxt_sensor_port(nxt.sensor, self.config.sensors.brick_trigger_port)
            stype = self.config.sensors.brick_trigger_type
            if stype == "ultrasonic":
                self._trigger_sensor = nxt.sensor.generic.Ultrasonic(self._brick, port)
            else:
                self._trigger_sensor = nxt.sensor.generic.Light(self._brick, port, illuminated=True)
            logger.info("NXT brick trigger sensor (%s) bound to Port S%d",
                        stype, self.config.sensors.brick_trigger_port)

        # Anchor current position as temporary zero until home_chute() runs
        self._chute_zero_tacho = self._read_raw_chute_tacho()
        logger.info("Connected to NXT brick successfully.")

    def disconnect(self) -> None:
        if self._brick is None:
            return
        try:
            self.emergency_stop()
        finally:
            try:
                self._brick.close()
            except Exception:
                logger.debug("Error closing NXT brick connection", exc_info=True)
            self._brick = None
            logger.info("Disconnected from NXT brick.")

    def _read_raw_chute_tacho(self) -> int:
        tacho = self._chute_motor.get_tacho()
        raw = int(tacho.tacho_count)
        return -raw if self.config.chute.invert else raw

    def get_chute_angle(self) -> float:
        return float(self._read_raw_chute_tacho() - self._chute_zero_tacho)

    def home_chute(self) -> float:
        if self._chute_motor is None:
            raise RuntimeError("NXT controller is not connected.")

        if self._home_sensor is None:
            logger.info("No home touch sensor configured; setting current chute position as 0.0 deg.")
            self._chute_zero_tacho = self._read_raw_chute_tacho()
            return 0.0

        logger.info("Homing chute toward Port S%d touch sensor...", self.config.chute.home_sensor_port)
        home_power = self.config.chute.home_power
        if self.config.chute.invert:
            home_power = -home_power

        deadline = time.monotonic() + self.config.chute.home_timeout_s
        try:
            if not self._home_sensor.is_pressed():
                self._chute_motor.run(power=home_power, regulated=True)
                while not self._home_sensor.is_pressed():
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"Chute homing timed out after {self.config.chute.home_timeout_s}s "
                            "without triggering touch sensor."
                        )
                    time.sleep(0.01)
            self._chute_motor.brake()
            time.sleep(0.1)
        except Exception:
            self._chute_motor.idle()
            raise

        # Back off slightly so the switch is released at logical 0 deg
        backoff = abs(self.config.chute.home_backoff_deg)
        if backoff > 0:
            backoff_dir = -1 if home_power > 0 else 1
            self._turn_motor_safely(self._chute_motor, backoff_dir * abs(self.config.chute.power), backoff)

        self._chute_zero_tacho = self._read_raw_chute_tacho()
        logger.info("Chute homed cleanly (zero tacho=%d).", self._chute_zero_tacho)
        return 0.0

    def _turn_motor_safely(self, motor: Any, signed_power: int, degrees: int, brake: bool = True) -> None:
        if degrees <= 0:
            return
        # Clamp power to NXT range while avoiding stalls on tiny moves
        power = max(-100, min(100, int(signed_power)))
        if abs(power) < 20:
            power = 20 if power >= 0 else -20
        try:
            motor.turn(power=power, tacho_units=int(degrees), brake=brake, emulate=True)
        finally:
            if not brake:
                motor.idle()

    def move_chute_to_angle(self, target_angle_deg: float) -> float:
        if self._chute_motor is None:
            raise RuntimeError("NXT controller is not connected.")

        current = self.get_chute_angle()
        delta = float(target_angle_deg) - current
        if abs(delta) < 3.0:
            return current

        direction = 1 if delta > 0 else -1
        if self.config.chute.invert:
            direction = -direction

        power = direction * abs(self.config.chute.power)
        self._turn_motor_safely(self._chute_motor, power, round(abs(delta)), brake=True)
        time.sleep(self.config.chute.settle_seconds)
        actual = self.get_chute_angle()
        logger.debug("Chute target=%.1f deg, actual=%.1f deg (error=%.1f deg)",
                     target_angle_deg, actual, actual - target_angle_deg)
        return actual

    def move_chute_to_bin(self, bin_id: str) -> float:
        if bin_id not in self.config.chute.bins:
            raise KeyError(f"Unknown bin_id '{bin_id}'. Configured bins: {list(self.config.chute.bins)}")
        return self.move_chute_to_angle(self.config.chute.bins[bin_id].angle_deg)

    def jog_chute(self, delta_deg: float) -> float:
        return self.move_chute_to_angle(self.get_chute_angle() + delta_deg)

    def _run_conveyor_degrees(self, degrees: int) -> None:
        if self._conveyor_motor is None:
            raise RuntimeError("NXT controller is not connected.")
        power = abs(self.config.conveyor.power)
        if self.config.conveyor.invert:
            power = -power
        self._turn_motor_safely(self._conveyor_motor, power, abs(int(degrees)), brake=True)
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
        val = float(self._trigger_sensor.get_sample())
        if stype == "ultrasonic":
            # Ultrasonic returns distance in cm; brick present when closer than threshold
            return val <= threshold
        # Reflected light: brick present when reflected reading differs above threshold
        return val >= threshold

    def emergency_stop(self) -> None:
        for motor in (self._conveyor_motor, self._chute_motor):
            if motor is not None:
                try:
                    motor.idle()
                except Exception:
                    logger.debug("Ignoring error during NXT motor idle", exc_info=True)
