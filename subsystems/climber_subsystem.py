"""Climber subsystem with angle limits, potentiometer checks, and hang lock."""

import math
from typing import Callable, Optional

import commands2
import rev
import wpilib
import wpilib.simulation

from constants import ClimbConstants


class ClimberAngleCommand(commands2.Command):
    """Drives the climber arm to target_angle within the travel limits."""

    def __init__(
        self,
        climber: "ClimberSubsystem",
        target_angle: float,
        require_engagement_for_hang: bool = False,
    ) -> None:
        super().__init__()
        self.climber = climber
        self.target_angle = target_angle
        self.require_engagement_for_hang = require_engagement_for_hang
        self.addRequirements(climber)
        self.outcome: str = "NONE"

    def initialize(self) -> None:
        if self.climber.is_motion_inhibited():
            self.climber.stop()
            self.outcome = "CANCELLED"
            return
        self.outcome = "RUNNING"
        self.climber.arm_at_target = False

    def execute(self) -> None:
        if self.climber.is_motion_inhibited():
            self.climber.stop()
            self.outcome = "CANCELLED"
            return

        if not self.climber.is_sensor_healthy():
            self.climber.on_sensor_or_engagement_loss()
            self.outcome = "SENSOR_FAULT"
            return

        clamped_target = self.climber.clamp_to_safe_envelope(self.target_angle)
        current = self.climber.get_angle()
        err = clamped_target - current

        if abs(err) <= 1.0:
            self.climber.stop()
            self.climber.arm_at_target = True
            if self.require_engagement_for_hang:
                # Angle alone never proves a hang! Require explicit engagement evidence
                if (
                    self.climber.is_sensor_healthy()
                    and self.climber.engagement_sensed is True
                ):
                    self.climber.establish_verified_hang()
                else:
                    self.climber.climb_verified = False
            self.outcome = "SUCCEEDED"
        elif err > 1.0:
            self.climber.set_climber(ClimbConstants.CLIMBER_MOTOR_UP_PERCENT)
        else:
            self.climber.set_climber(ClimbConstants.CLIMBER_MOTOR_DOWN_PERCENT)

    def isFinished(self) -> bool:
        return self.outcome in ("SUCCEEDED", "SENSOR_FAULT", "CANCELLED")

    def end(self, interrupted: bool) -> None:
        self.climber.stop()
        if not self.climber.is_sensor_healthy():
            self.climber.on_sensor_or_engagement_loss()
            self.outcome = "SENSOR_FAULT"
        elif interrupted and self.outcome == "RUNNING":
            self.climber.arm_at_target = False
            self.outcome = "CANCELLED"


class ClimberSubsystem(commands2.Subsystem):
    MAX_ANGLE_KEY = "ClimberMaxAngle"
    MIN_ANGLE_KEY = "ClimberMinAngle"
    RESET_ANGLE_KEY = "ClimberResetAngle"
    PREP_ANGLE_KEY = "ClimberPrepAngle"
    L1_CLIMB_ANGLE_KEY = "ClimberL1ClimbAngle"

    # Immutable mechanical limits: preferences may narrow these, NEVER widen them
    MECHANICAL_MIN_ANGLE_DEG = ClimbConstants.DEFAULT_MIN_ANGLE  # 10.6 deg
    MECHANICAL_MAX_ANGLE_DEG = ClimbConstants.DEFAULT_MAX_ANGLE  # 170.0 deg

    def __init__(
        self,
        motion_inhibited_supplier: Optional[Callable[[], bool]] = None,
    ) -> None:
        super().__init__()
        self._motion_inhibited_supplier = motion_inhibited_supplier or (lambda: False)
        self.motion_inhibited: bool = False

        self.last_set_power: float = 0.0
        self.stop_called: bool = False
        self.sensor_fault: bool = False
        self.arm_at_target: bool = False

        # Engagement/load sensing: None when no hardware load sensor is installed
        self.has_physical_engagement_sensor: bool = False
        self.engagement_sensed: Optional[bool] = None
        self._engagement_sensor_supplier: Optional[Callable[[], Optional[bool]]] = None

        # Separated live verification confidence vs. latched load-bearing state
        self.climb_verified: bool = False
        self.hang_latched: bool = False
        self.is_hanging: bool = False
        self.sim_step_count: int = 0

        self.max_angle = self.MECHANICAL_MAX_ANGLE_DEG
        self.min_angle = self.MECHANICAL_MIN_ANGLE_DEG
        self.reset_angle = ClimbConstants.DEFAULT_RESET_ANGLE
        self.prep_angle = ClimbConstants.DEFAULT_PREP_ANGLE
        self.l1_climb_angle = ClimbConstants.DEFAULT_L1_CLIMB_ANGLE

        # Hardware initialization
        self.climber_motor = rev.SparkMax(
            ClimbConstants.CLIMBER_MOTOR_ID, rev.SparkLowLevel.MotorType.kBrushed
        )

        climb_config = rev.SparkMaxConfig()
        climb_config.smartCurrentLimit(ClimbConstants.CLIMBER_MOTOR_CURRENT_LIMIT)
        climb_config.setIdleMode(rev.SparkBaseConfig.IdleMode.kBrake)
        self.climber_motor.configure(
            climb_config,
            rev.ResetMode.kResetSafeParameters,
            rev.PersistMode.kPersistParameters,
        )

        # Preferences
        wpilib.Preferences.initDouble(self.MAX_ANGLE_KEY, self.max_angle)
        wpilib.Preferences.initDouble(self.MIN_ANGLE_KEY, self.min_angle)
        wpilib.Preferences.initDouble(self.RESET_ANGLE_KEY, self.reset_angle)
        wpilib.Preferences.initDouble(self.PREP_ANGLE_KEY, self.prep_angle)
        wpilib.Preferences.initDouble(self.L1_CLIMB_ANGLE_KEY, self.l1_climb_angle)
        self.refresh_preferences()

        # Potentiometer (0 - 180 degrees)
        self.raw_potentiometer = wpilib.AnalogInput(
            ClimbConstants.CLIMBER_POTENTIOMETER_CHANNEL
        )
        self.potentiometer = wpilib.AnalogPotentiometer(self.raw_potentiometer, 180.0)

        # Simulation state: start climber at reset_angle (99 deg)
        self._sim_analog = wpilib.simulation.AnalogInputSim(self.raw_potentiometer)
        self._sim_angle_deg: float = self.reset_angle
        if wpilib.RobotBase.isSimulation():
            self._update_sim_voltage()

        wpilib.SmartDashboard.putNumber("Climber/Angle", self.get_angle())
        wpilib.SmartDashboard.putNumber("Climber/Prep Angle", self.prep_angle)
        wpilib.SmartDashboard.putNumber("Climber/Reset Angle", self.reset_angle)
        wpilib.SmartDashboard.putNumber("Climber/L1 Climb Angle", self.l1_climb_angle)

    def set_motion_inhibited_supplier(self, supplier: Callable[[], bool]) -> None:
        self._motion_inhibited_supplier = supplier

    def is_motion_inhibited(self) -> bool:
        return self.motion_inhibited or self._motion_inhibited_supplier()

    def _update_sim_voltage(self) -> None:
        if self.sensor_fault:
            self._sim_analog.setVoltage(0.0)
            return
        v5 = wpilib.RobotController.getVoltage5V()
        voltage = (self._sim_angle_deg / 180.0) * (v5 if v5 > 1.0 else 5.0)
        self._sim_analog.setVoltage(max(0.1, min(4.9, voltage)))

    def is_sensor_healthy(self) -> bool:
        if self.sensor_fault:
            return False
        v = self.raw_potentiometer.getVoltage()
        if not math.isfinite(v):
            return False
        if wpilib.RobotBase.isSimulation() and v == 0.0 and not self.sensor_fault:
            return True
        return (
            ClimbConstants.MIN_VALID_SENSOR_VOLTAGE
            <= v
            <= ClimbConstants.MAX_VALID_SENSOR_VOLTAGE
        )

    def set_engagement_sensor_supplier(
        self, supplier: Optional[Callable[[], Optional[bool]]]
    ) -> None:
        """Attach or clear an optional rung engagement sensor callback."""
        self._engagement_sensor_supplier = supplier
        self.has_physical_engagement_sensor = supplier is not None
        if supplier is not None:
            try:
                val = supplier()
            except Exception:
                val = None
            self.set_engagement_sensor_state(val if isinstance(val, bool) else None)
        else:
            self.set_engagement_sensor_state(None)

    def _poll_engagement_supplier(self) -> None:
        if self._engagement_sensor_supplier is not None:
            try:
                val = self._engagement_sensor_supplier()
            except Exception:
                val = None
            self.set_engagement_sensor_state(val if isinstance(val, bool) else None)

    def establish_verified_hang(self) -> bool:
        """Mark hang verified and latch hang state when both sensor and load are valid."""
        self._poll_engagement_supplier()
        if self.is_sensor_healthy() and self.engagement_sensed is True:
            self.climb_verified = True
            self.hang_latched = True
            self.is_hanging = True
            return True
        self.climb_verified = False
        return False

    def on_sensor_or_engagement_loss(self) -> None:
        """Stop climber and clear live climb_verified while keeping hang_latched active."""
        self.stop()
        if not self.is_sensor_healthy():
            self.arm_at_target = False
        self.climb_verified = False
        # Preserve latched hang interlock if already latched
        self.is_hanging = self.hang_latched

    def set_engagement_sensor_state(self, engaged: Optional[bool]) -> None:
        """Update rung engagement state (None if unavailable)."""
        self.engagement_sensed = engaged
        if engaged is True and self.is_sensor_healthy() and self.hang_latched:
            self.climb_verified = True
        elif not engaged:
            self.climb_verified = False
            self.is_hanging = self.hang_latched

    def release_hanging_interlock(self, robot_supported: bool = False) -> bool:
        """Release the latched hang lock once the robot is supported and unloaded."""
        self._poll_engagement_supplier()
        if (
            robot_supported
            and self.is_sensor_healthy()
            and self.engagement_sensed is False
        ):
            self.hang_latched = False
            self.is_hanging = False
            self.climb_verified = False
            return True
        return False

    def clear_hanging_lock(self, robot_supported: bool = False) -> bool:
        """Alias for release_hanging_interlock requiring explicit recovery evidence."""
        return self.release_hanging_interlock(robot_supported=robot_supported)

    def reset_for_simulation(self) -> None:
        """Full simulation scenario reset (pit/test reset only)."""
        self.stop()
        self.sensor_fault = False
        self.arm_at_target = False
        self.engagement_sensed = None
        self.climb_verified = False
        self.hang_latched = False
        self.is_hanging = False
        self._sim_angle_deg = self.reset_angle
        if wpilib.RobotBase.isSimulation():
            self._update_sim_voltage()

    def get_angle(self) -> float:
        return self.potentiometer.get()

    def clamp_to_safe_envelope(self, angle_deg: float) -> float:
        if not math.isfinite(angle_deg):
            return self.reset_angle
        low = max(self.MECHANICAL_MIN_ANGLE_DEG, self.min_angle)
        high = min(self.MECHANICAL_MAX_ANGLE_DEG, self.max_angle)
        return max(low, min(high, angle_deg))

    @staticmethod
    def _finite_or_default(val: float, default: float) -> float:
        return val if math.isfinite(val) else default

    def refresh_preferences(self) -> None:
        """Reload angle preferences clamped inside [10.6, 170.0] degrees."""
        raw_min = self._finite_or_default(
            wpilib.Preferences.getDouble(
                self.MIN_ANGLE_KEY, self.MECHANICAL_MIN_ANGLE_DEG
            ),
            self.MECHANICAL_MIN_ANGLE_DEG,
        )
        raw_max = self._finite_or_default(
            wpilib.Preferences.getDouble(
                self.MAX_ANGLE_KEY, self.MECHANICAL_MAX_ANGLE_DEG
            ),
            self.MECHANICAL_MAX_ANGLE_DEG,
        )

        clamped_min = max(
            self.MECHANICAL_MIN_ANGLE_DEG,
            min(self.MECHANICAL_MAX_ANGLE_DEG, raw_min),
        )
        clamped_max = max(
            self.MECHANICAL_MIN_ANGLE_DEG,
            min(self.MECHANICAL_MAX_ANGLE_DEG, raw_max),
        )

        if clamped_min >= clamped_max:
            self.min_angle = self.MECHANICAL_MIN_ANGLE_DEG
            self.max_angle = self.MECHANICAL_MAX_ANGLE_DEG
        else:
            self.min_angle = clamped_min
            self.max_angle = clamped_max

        raw_reset = self._finite_or_default(
            wpilib.Preferences.getDouble(
                self.RESET_ANGLE_KEY, ClimbConstants.DEFAULT_RESET_ANGLE
            ),
            ClimbConstants.DEFAULT_RESET_ANGLE,
        )
        raw_prep = self._finite_or_default(
            wpilib.Preferences.getDouble(
                self.PREP_ANGLE_KEY, ClimbConstants.DEFAULT_PREP_ANGLE
            ),
            ClimbConstants.DEFAULT_PREP_ANGLE,
        )
        raw_l1 = self._finite_or_default(
            wpilib.Preferences.getDouble(
                self.L1_CLIMB_ANGLE_KEY, ClimbConstants.DEFAULT_L1_CLIMB_ANGLE
            ),
            ClimbConstants.DEFAULT_L1_CLIMB_ANGLE,
        )

        self.reset_angle = self.clamp_to_safe_envelope(raw_reset)
        self.prep_angle = self.clamp_to_safe_envelope(raw_prep)
        self.l1_climb_angle = self.clamp_to_safe_envelope(raw_l1)

    def set_climber(self, power: float) -> None:
        """Apply climber motor output after checking sensor health, hang lock, and angle limits."""
        if self.is_motion_inhibited():
            self.stop()
            return

        if not math.isfinite(power) or not self.is_sensor_healthy():
            self.on_sensor_or_engagement_loss()
            return

        # Re-read and sanitize preferences so runtime preference edits cannot bypass limits
        self.refresh_preferences()

        # If hang is latched:
        # - Never allow downward/releasing power (< 0.0)
        # - If live verification was lost (e.g. engagement unknown/lost while hang_latched),
        #   block all climber motion until explicit supported recovery!
        if self.hang_latched or self.is_hanging:
            if power < 0.0 or not self.climb_verified:
                self.stop()
                return

        angle = self.get_angle()
        effective_max = min(self.MECHANICAL_MAX_ANGLE_DEG, self.max_angle)
        effective_min = max(self.MECHANICAL_MIN_ANGLE_DEG, self.min_angle)

        if power > 0.0 and angle >= effective_max:
            self.stop()
            return
        if power < 0.0 and angle <= effective_min:
            self.stop()
            return

        self.last_set_power = power
        self.climber_motor.set(power)

    def stop(self) -> None:
        self.climber_motor.set(0.0)
        self.last_set_power = 0.0
        self.stop_called = True

    def get_verification_status(self) -> str:
        if not self.is_sensor_healthy():
            if self.hang_latched:
                return "FAULT: Sensor Lost During Latched Hang (HANG INTERLOCK LATCHED)"
            return "FAULT: Potentiometer Sensor Out of Range"
        if self.hang_latched and not self.climb_verified:
            return "FAULT: Engagement Lost During Latched Hang (HANG INTERLOCK LATCHED)"
        if self.climb_verified and self.is_hanging:
            return "HANG VERIFIED (Sensor + Engagement Confirmed)"
        if self.arm_at_target:
            return "Arm at Target (Unverified - No Load/Engagement Sensor)"
        return "In Transit / Idle"

    def climb_up(self) -> None:
        self.set_climber(ClimbConstants.CLIMBER_MOTOR_UP_PERCENT)

    def climb_down(self) -> None:
        self.set_climber(ClimbConstants.CLIMBER_MOTOR_DOWN_PERCENT)

    def climb_up_command(self) -> commands2.Command:
        return commands2.cmd.runEnd(
            lambda: self.set_climber(ClimbConstants.CLIMBER_MOTOR_UP_PERCENT),
            self.stop,
            self,
        ).withName("ClimbUp")

    def climb_down_command(self) -> commands2.Command:
        return commands2.cmd.runEnd(
            lambda: self.set_climber(ClimbConstants.CLIMBER_MOTOR_DOWN_PERCENT),
            self.stop,
            self,
        ).withName("ClimbDown")

    def set_to_angle_command(
        self, target_angle: float, mark_hanging_on_complete: bool = False
    ) -> ClimberAngleCommand:
        cmd = ClimberAngleCommand(
            self,
            target_angle=target_angle,
            require_engagement_for_hang=mark_hanging_on_complete,
        )
        cmd.setName(f"ClimberToAngle({target_angle:.0f})")
        return cmd

    def prep_climber(self) -> ClimberAngleCommand:
        return self.set_to_angle_command(
            self.prep_angle, mark_hanging_on_complete=False
        )

    def auto_l1_climb(self) -> ClimberAngleCommand:
        return self.set_to_angle_command(
            self.l1_climb_angle, mark_hanging_on_complete=True
        )

    def reset_climber(self) -> ClimberAngleCommand:
        return self.set_to_angle_command(
            self.reset_angle, mark_hanging_on_complete=False
        )

    def periodic(self) -> None:
        self._poll_engagement_supplier()
        if self.is_motion_inhibited():
            if self.last_set_power != 0.0 or self.climber_motor.get() != 0.0:
                self.stop()
        elif not self.is_sensor_healthy():
            self.on_sensor_or_engagement_loss()
        else:
            if (
                self.engagement_sensed is True
                and abs(self.get_angle() - self.l1_climb_angle) <= 2.5
            ):
                self.establish_verified_hang()
            elif self.hang_latched and self.engagement_sensed is not True:
                self.climb_verified = False
                self.is_hanging = True
            if self.last_set_power != 0.0:
                self.set_climber(self.last_set_power)

        wpilib.SmartDashboard.putNumber("Climber/Angle", round(self.get_angle(), 1))
        wpilib.SmartDashboard.putNumber("Climber/MotorOutput", self.last_set_power)
        wpilib.SmartDashboard.putBoolean(
            "Climber/SensorHealthy", self.is_sensor_healthy()
        )
        wpilib.SmartDashboard.putBoolean("Climber/ArmAtTarget", self.arm_at_target)
        wpilib.SmartDashboard.putBoolean("Climber/IsHanging", self.is_hanging)
        wpilib.SmartDashboard.putBoolean("Climber/HangLatched", self.hang_latched)
        wpilib.SmartDashboard.putBoolean("Climber/ClimbVerified", self.climb_verified)
        wpilib.SmartDashboard.putString(
            "Climber/Status", self.get_verification_status()
        )

    def simulationPeriodic(self) -> None:
        self.sim_step_count += 1
        if self.is_motion_inhibited() or not self.is_sensor_healthy():
            self.stop()
            self._update_sim_voltage()
            return
        if self.last_set_power != 0.0:
            rate_deg_per_s = 32.0 if self.last_set_power > 0 else 45.0
            self._sim_angle_deg += self.last_set_power * rate_deg_per_s * 0.02
            self._sim_angle_deg = max(
                self.MECHANICAL_MIN_ANGLE_DEG,
                min(self.MECHANICAL_MAX_ANGLE_DEG, self._sim_angle_deg),
            )
        self._update_sim_voltage()
