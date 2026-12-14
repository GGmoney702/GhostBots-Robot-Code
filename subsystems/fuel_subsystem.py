"""Intake, indexer, and dual-wheel launcher subsystem."""

import math
from typing import Callable, Optional
import commands2
import rev
import wpilib
import wpilib.simulation
from wpimath.system.plant import DCMotor

from constants import FuelConstants


class FuelSubsystem(commands2.Subsystem):
    SIM_DT = 0.02
    FLYWHEEL_TIME_CONSTANT_S = 0.26
    MAX_HOPPER_CAPACITY = 3

    def __init__(
        self,
        motion_inhibited_supplier: Optional[Callable[[], bool]] = None,
    ) -> None:
        super().__init__()
        self._motion_inhibited_supplier = motion_inhibited_supplier or (lambda: False)
        self.motion_inhibited: bool = False

        self.left_launcher = rev.SparkMax(
            FuelConstants.LEFT_INTAKE_LAUNCHER_MOTOR_ID,
            rev.SparkLowLevel.MotorType.kBrushless,
        )
        self.right_launcher = rev.SparkMax(
            FuelConstants.RIGHT_INTAKE_LAUNCHER_MOTOR_ID,
            rev.SparkLowLevel.MotorType.kBrushless,
        )
        self.indexer = rev.SparkMax(
            FuelConstants.INDEXER_MOTOR_ID,
            rev.SparkLowLevel.MotorType.kBrushed,
        )

        self.left_pid = self.left_launcher.getClosedLoopController()
        self.right_pid = self.right_launcher.getClosedLoopController()

        self.left_encoder = self.left_launcher.getEncoder()
        self.right_encoder = self.right_launcher.getEncoder()

        # Indexer configuration
        feeder_config = rev.SparkMaxConfig()
        feeder_config.smartCurrentLimit(FuelConstants.INDEXER_MOTOR_CURRENT_LIMIT)
        feeder_config.inverted(False)
        self.indexer.configure(
            feeder_config,
            rev.ResetMode.kResetSafeParameters,
            rev.PersistMode.kPersistParameters,
        )

        # Launcher configuration + Velocity PID + Voltage Feedforward (V/RPM)
        # REV feedForward.kV is in Volts / RPM; P/I/D are duty-cycle / RPM (scaled by 12V).
        # Output range is [0.0, 1.0] for unidirectional coasting flywheel velocity control.
        self.kv_volts_per_rpm = FuelConstants.LAUNCHER_KV_VOLTS_PER_RPM
        self.kp_duty_per_rpm = FuelConstants.LAUNCHER_KP_DUTY_PER_RPM
        self.ki_duty_per_rpm = FuelConstants.LAUNCHER_KI_DUTY_PER_RPM
        self.kd_duty_per_rpm = FuelConstants.LAUNCHER_KD_DUTY_PER_RPM
        self.izone_rpm = FuelConstants.LAUNCHER_IZONE_RPM

        launcher_config = rev.SparkMaxConfig()
        launcher_config.closedLoop.P(self.kp_duty_per_rpm).I(self.ki_duty_per_rpm).D(
            self.kd_duty_per_rpm
        ).IZone(self.izone_rpm).outputRange(0.0, 1.0)
        launcher_config.closedLoop.feedForward.kV(self.kv_volts_per_rpm)
        launcher_config.smartCurrentLimit(FuelConstants.LAUNCHER_MOTOR_CURRENT_LIMIT)
        launcher_config.voltageCompensation(FuelConstants.NEO_MAX_VOLTAGE)
        launcher_config.setIdleMode(rev.SparkBaseConfig.IdleMode.kCoast)
        launcher_config.encoder.uvwAverageDepth(2).uvwMeasurementPeriod(10)

        launcher_config.inverted(True)
        self.right_launcher.configure(
            launcher_config,
            rev.ResetMode.kResetSafeParameters,
            rev.PersistMode.kPersistParameters,
        )

        launcher_config.inverted(False)
        self.left_launcher.configure(
            launcher_config,
            rev.ResetMode.kResetSafeParameters,
            rev.PersistMode.kPersistParameters,
        )

        # Simulation models & physical flywheel state
        self._left_sim = rev.SparkMaxSim(self.left_launcher, DCMotor.NEO(1))
        self._right_sim = rev.SparkMaxSim(self.right_launcher, DCMotor.NEO(1))
        self._indexer_sim = rev.SparkMaxSim(self.indexer, DCMotor.NEO550(1))

        self._target_rpm: float = 0.0
        self._sim_left_rpm: float = 0.0
        self._sim_right_rpm: float = 0.0
        self._left_integral_err: float = 0.0
        self._right_integral_err: float = 0.0
        self._left_prev_err: float = 0.0
        self._right_prev_err: float = 0.0
        self.last_left_applied_volts: float = 0.0
        self.last_right_applied_volts: float = 0.0
        self._stable_rpm_timer: float = 0.0
        self._feed_shot_timer: float = 0.0
        self.sim_step_count: int = 0
        self._is_intaking_active: bool = False
        self._is_ejecting_active: bool = False
        self._is_launching_feed_active: bool = False

        # Fault & Inventory tracking (Real vs. Simulated separation)
        self.shooter_weak_fault: bool = False
        self.has_physical_hopper_sensor: bool = False
        self._hardware_ball_count_supplier: Optional[Callable[[], Optional[int]]] = None
        self._hw_debounce_ticks: int = 2
        self._hw_candidate_count: Optional[int] = None
        self._hw_candidate_streak: int = 0
        self._hw_candidate_op: str = "IDLE"
        self._last_non_idle_op: str = "IDLE"
        self._last_launch_feed_time: float = -1000.0
        self._time_since_launch_feed_s: float = 1000.0
        self._polls_since_launch_feed: int = 1000
        self._last_confirmed_hw_count: Optional[int] = None
        self._hw_sensor_faulted: bool = False
        self._hopper_polled_in_periodic: bool = False

        if wpilib.RobotBase.isSimulation():
            self.estimated_balls: int = 2
            self.inventory_known: bool = True
            self.inventory_confidence: str = "SIMULATED_ONLY (Not Hardware Verified)"
        else:
            self.estimated_balls = 0
            self.inventory_known = False
            self.inventory_confidence = "UNAVAILABLE (No Physical Hopper Sensor)"

        self.shots_fired: int = 0
        self.confirmed_shot_count: int = 0
        self.balls_acquired: int = 0
        self.confirmed_pickup_count: int = 0
        self.balls_ejected: int = 0
        self._on_ball_launched_callback: Optional[Callable[[], None]] = None

        # Dashboard defaults
        wpilib.SmartDashboard.putNumber(
            "Intaking feeder roller value", FuelConstants.INDEXER_INTAKING_PERCENT
        )
        wpilib.SmartDashboard.putNumber(
            "Intaking intake roller value", FuelConstants.INTAKE_INTAKING_PERCENT
        )
        wpilib.SmartDashboard.putNumber(
            "Launching feeder roller value", FuelConstants.INDEXER_LAUNCHING_PERCENT
        )
        wpilib.SmartDashboard.putNumber(
            "Launching launcher RPM", FuelConstants.LAUNCHING_LAUNCHER_RPM
        )
        wpilib.SmartDashboard.putNumber(
            "Launching RPM tolerance", FuelConstants.LAUNCHING_RPM_TOLERANCE
        )

    def set_motion_inhibited_supplier(self, supplier: Callable[[], bool]) -> None:
        self._motion_inhibited_supplier = supplier

    def is_motion_inhibited(self) -> bool:
        return self.motion_inhibited or self._motion_inhibited_supplier()

    @classmethod
    def _parse_valid_hopper_count(cls, raw: object) -> Optional[int]:
        if raw is None or isinstance(raw, bool):
            return None
        if isinstance(raw, int):
            val = raw
        elif isinstance(raw, float):
            if not math.isfinite(raw) or int(raw) != raw:
                return None
            val = int(raw)
        else:
            return None
        if 0 <= val <= cls.MAX_HOPPER_CAPACITY:
            return val
        return None

    def register_hardware_hopper_sensor(
        self,
        count_supplier: Optional[Callable[[], Optional[int]]],
        debounce_ticks: int = 2,
    ) -> None:
        """
        Attach a physical beam-break/hopper sensor producer (default 2-tick debounce).
        Samples the initial state to establish a baseline without firing a false
        pickup event on startup, and applies configurable debounce on transitions.
        """
        self._hardware_ball_count_supplier = count_supplier
        self.has_physical_hopper_sensor = count_supplier is not None
        self._hw_debounce_ticks = max(1, int(debounce_ticks))
        self._hw_candidate_count = None
        self._hw_candidate_streak = 0
        self._hw_candidate_op = "IDLE"
        self._hw_sensor_faulted = False
        self._hopper_polled_in_periodic = False

        if count_supplier is None:
            self._last_confirmed_hw_count = None
            if wpilib.RobotBase.isSimulation():
                self.inventory_confidence = "SIMULATED_ONLY (Not Hardware Verified)"
            else:
                self.inventory_known = False
                self.inventory_confidence = "UNAVAILABLE (No Physical Hopper Sensor)"
            return

        try:
            initial_raw = count_supplier()
        except Exception:
            initial_raw = None

        parsed = self._parse_valid_hopper_count(initial_raw)
        if parsed is not None:
            self._last_confirmed_hw_count = parsed
            self._hw_candidate_count = parsed
            self._hw_candidate_streak = self._hw_debounce_ticks
            self.estimated_balls = parsed
            self.inventory_known = True
            self.inventory_confidence = "HARDWARE_SENSOR_VERIFIED"
        else:
            self._last_confirmed_hw_count = None
            self.inventory_known = False
            self.inventory_confidence = "SENSOR_UNAVAILABLE"

    def set_hardware_hopper_sensor(
        self,
        count_supplier: Optional[Callable[[], Optional[int]]],
        debounce_ticks: int = 2,
    ) -> None:
        """Alias for register_hardware_hopper_sensor (default 2-tick debounce)."""
        self.register_hardware_hopper_sensor(count_supplier, debounce_ticks)

    def set_hopper_count_supplier(
        self,
        count_supplier: Optional[Callable[[], Optional[int]]],
        debounce_ticks: int = 2,
    ) -> None:
        """Alias for register_hardware_hopper_sensor (default 2-tick debounce)."""
        self.register_hardware_hopper_sensor(count_supplier, debounce_ticks)

    def _current_hopper_op(self) -> str:
        """Return which mechanism action (LAUNCH, EJECT, INTAKE, IDLE) caused a new count change."""
        if self._is_launching_feed_active:
            return "LAUNCH"
        if self._is_ejecting_active:
            return "EJECT"
        if self._is_intaking_active:
            return "INTAKE"
        if self._target_rpm > 0.0 and self._last_non_idle_op == "LAUNCH":
            now_fpga = wpilib.Timer.getFPGATimestamp()
            fpga_age = now_fpga - self._last_launch_feed_time
            within_time = (
                0.0 <= fpga_age <= FuelConstants.LAUNCH_ATTRIBUTION_WINDOW_SECONDS
                and self._time_since_launch_feed_s
                <= FuelConstants.LAUNCH_ATTRIBUTION_WINDOW_SECONDS
            )
            within_polls = (
                self._polls_since_launch_feed
                <= FuelConstants.MAX_LAUNCH_ATTRIBUTION_POLLS
            )
            if within_time and within_polls:
                return "LAUNCH"
        return "IDLE"

    def poll_hopper_sensor(self) -> None:
        """Poll the hopper ball-count sensor with debounce and update pickup/shot counts."""
        if self._is_launching_feed_active:
            self._last_launch_feed_time = wpilib.Timer.getFPGATimestamp()
            self._time_since_launch_feed_s = 0.0
            self._polls_since_launch_feed = 0
        else:
            self._polls_since_launch_feed += 1

        if self._hardware_ball_count_supplier is None:
            return

        try:
            raw = self._hardware_ball_count_supplier()
        except Exception:
            raw = None

        parsed = self._parse_valid_hopper_count(raw)
        if parsed is None:
            self.inventory_known = False
            self.inventory_confidence = "SENSOR_UNAVAILABLE"
            self._hw_sensor_faulted = True
            self._hw_candidate_count = None
            self._hw_candidate_streak = 0
            self._hw_candidate_op = "IDLE"
            return

        if parsed == self._hw_candidate_count:
            self._hw_candidate_streak += 1
        else:
            self._hw_candidate_count = parsed
            self._hw_candidate_streak = 1
            self._hw_candidate_op = self._current_hopper_op()

        if self._hw_candidate_streak < self._hw_debounce_ticks:
            return

        latched_op = self._hw_candidate_op

        if self._last_confirmed_hw_count is None:
            # First valid reading after an initially unavailable sensor:
            # only count as a pickup if intake was active and count increased.
            if latched_op == "INTAKE" and parsed > self.estimated_balls:
                delta = parsed - self.estimated_balls
                self.balls_acquired += delta
                self.confirmed_pickup_count = self.balls_acquired
            self._last_confirmed_hw_count = parsed
        else:
            prev = self._last_confirmed_hw_count
            if self._hw_sensor_faulted:
                # Recovering from temporary sensor dropout: only count net increase
                # if intake was active, preventing dropout double-counting.
                if latched_op == "INTAKE" and parsed > prev:
                    delta = parsed - prev
                    self.balls_acquired += delta
                    self.confirmed_pickup_count = self.balls_acquired
            else:
                if parsed > prev:
                    # Enforce intake-correlation policy: idle increases update inventory
                    # without generating a pickup event.
                    if latched_op == "INTAKE":
                        delta = parsed - prev
                        self.balls_acquired += delta
                        self.confirmed_pickup_count = self.balls_acquired
                elif parsed < prev:
                    delta_dec = prev - parsed
                    if latched_op == "LAUNCH":
                        self.shots_fired += delta_dec
                        self.confirmed_shot_count = self.shots_fired
                        if not self._is_launching_feed_active:
                            self._last_non_idle_op = "IDLE"
                        if self._on_ball_launched_callback is not None:
                            for _ in range(delta_dec):
                                self._on_ball_launched_callback()
                    elif latched_op == "EJECT":
                        self.balls_ejected += delta_dec
            self._last_confirmed_hw_count = parsed

        self._hw_sensor_faulted = False
        self.estimated_balls = parsed
        self.inventory_known = True
        self.inventory_confidence = "HARDWARE_SENSOR_VERIFIED"

    def is_pickup_candidate_pending(self) -> bool:
        """
        Return True when the hardware hopper sensor has observed at least one
        increased-count sample latched during active intake that has not yet
        completed its debounce window.
        """
        if self._hardware_ball_count_supplier is None:
            return False
        baseline = (
            self._last_confirmed_hw_count
            if self._last_confirmed_hw_count is not None
            else self.estimated_balls
        )
        return (
            self._hw_candidate_count is not None
            and self._hw_candidate_count > baseline
            and self._hw_candidate_op == "INTAKE"
            and 0 < self._hw_candidate_streak < self._hw_debounce_ticks
        )

    def get_confirmed_pickup_count(self) -> int:
        """Return the unified confirmed-pickup event count."""
        return self.balls_acquired

    def get_confirmed_shot_count(self) -> int:
        """Return the unified confirmed-shot event count."""
        return self.shots_fired

    def set_on_ball_launched_callback(self, callback: Callable[[], None]) -> None:
        self._on_ball_launched_callback = callback

    def set_shooter_weak_fault(self, active: bool) -> None:
        self.shooter_weak_fault = active

    def record_ball_pickup(self) -> bool:
        """Confirm pickup via simulation overlap or explicit sensor event."""
        if self.estimated_balls < self.MAX_HOPPER_CAPACITY:
            self.estimated_balls += 1
            self.balls_acquired += 1
            self.confirmed_pickup_count = self.balls_acquired
            if self._last_confirmed_hw_count is not None:
                self._last_confirmed_hw_count = self.estimated_balls
            self.inventory_known = True
            return True
        return False

    def compute_closed_loop_voltage(
        self,
        target_rpm: float,
        measured_rpm: float,
        integral_err: float,
        prev_err: float,
        battery_v: float = FuelConstants.NEO_MAX_VOLTAGE,
    ) -> tuple[float, float, float]:
        """Compute clamped [0, battery_v] flywheel voltage for the sim velocity model."""
        if target_rpm <= 0.0 or not math.isfinite(target_rpm):
            return (0.0, 0.0, 0.0)

        err = target_rpm - measured_rpm
        if abs(err) <= self.izone_rpm:
            integral_err += err * self.SIM_DT
            # Anti-windup cap so integral duty never exceeds ±25% (3.0 V)
            if self.ki_duty_per_rpm > 0.0:
                max_int = 0.25 / self.ki_duty_per_rpm
                integral_err = max(-max_int, min(max_int, integral_err))
        else:
            integral_err = 0.0

        # Per-sample error difference in custom simulation velocity controller
        d_err = err - prev_err
        v_ff = self.kv_volts_per_rpm * target_rpm
        duty_pid = (
            (self.kp_duty_per_rpm * err)
            + (self.ki_duty_per_rpm * integral_err)
            + (self.kd_duty_per_rpm * d_err)
        )
        v_pid = FuelConstants.NEO_MAX_VOLTAGE * duty_pid
        # Unidirectional [0.0, battery_v] output range for positive velocity setpoints
        v_total = max(0.0, min(battery_v, v_ff + v_pid))
        return (v_total, integral_err, err)

    def set_intake_launcher_roller(self, power: float) -> None:
        if self.is_motion_inhibited() or not math.isfinite(power):
            self.stop()
            return
        self._target_rpm = 0.0
        self._stable_rpm_timer = 0.0
        self._left_integral_err = 0.0
        self._right_integral_err = 0.0
        self._is_intaking_active = power > 0.1
        self._is_ejecting_active = power < -0.1
        if self._is_intaking_active:
            self._is_launching_feed_active = False
            self._last_non_idle_op = "INTAKE"
        elif self._is_ejecting_active:
            self._is_launching_feed_active = False
            self._last_non_idle_op = "EJECT"
        else:
            self._last_non_idle_op = "IDLE"
        self.left_launcher.set(power)
        self.right_launcher.set(power)

    def set_shooter_rpm(self, rpm: float) -> None:
        if self.is_motion_inhibited() or not math.isfinite(rpm) or rpm <= 0.0:
            if rpm <= 0.0 or self.is_motion_inhibited():
                self.stop()
            return
        self._is_intaking_active = False
        self._is_ejecting_active = False
        if self._last_non_idle_op in ("EJECT", "INTAKE"):
            self._last_non_idle_op = "IDLE"
        if rpm != self._target_rpm:
            self._left_integral_err = 0.0
            self._right_integral_err = 0.0
            self._left_prev_err = rpm - self._sim_left_rpm
            self._right_prev_err = rpm - self._sim_right_rpm
        self._target_rpm = rpm
        self.left_pid.setSetpoint(rpm, rev.SparkBase.ControlType.kVelocity)
        self.right_pid.setSetpoint(rpm, rev.SparkBase.ControlType.kVelocity)

    def set_feeder_roller(self, power: float) -> None:
        if self.is_motion_inhibited() or not math.isfinite(power):
            self._is_launching_feed_active = False
            self.indexer.set(0.0)
            return
        self._is_launching_feed_active = (
            power > 0.1 and self._target_rpm > 0.0 and not self._is_ejecting_active
        )
        if self._is_launching_feed_active:
            self._last_non_idle_op = "LAUNCH"
            self._last_launch_feed_time = wpilib.Timer.getFPGATimestamp()
            self._time_since_launch_feed_s = 0.0
            self._polls_since_launch_feed = 0
        self.indexer.set(power)

    def intake(self) -> None:
        self.set_intake_launcher_roller(FuelConstants.INTAKE_INTAKING_PERCENT)
        self.set_feeder_roller(FuelConstants.INDEXER_INTAKING_PERCENT)

    def eject(self) -> None:
        self.set_intake_launcher_roller(-FuelConstants.INTAKE_INTAKING_PERCENT)
        self.set_feeder_roller(-FuelConstants.INDEXER_INTAKING_PERCENT)

    def stop(self) -> None:
        self._target_rpm = 0.0
        self._stable_rpm_timer = 0.0
        self._feed_shot_timer = 0.0
        self._left_integral_err = 0.0
        self._right_integral_err = 0.0
        self._left_prev_err = 0.0
        self._right_prev_err = 0.0
        self.last_left_applied_volts = 0.0
        self.last_right_applied_volts = 0.0
        self._is_intaking_active = False
        self._is_ejecting_active = False
        self._is_launching_feed_active = False
        self._last_non_idle_op = "IDLE"
        self._last_launch_feed_time = -1000.0
        self._time_since_launch_feed_s = 1000.0
        self._polls_since_launch_feed = 1000
        self.indexer.set(0.0)
        self.left_launcher.set(0.0)
        self.right_launcher.set(0.0)

    def get_left_rpm(self) -> float:
        if wpilib.RobotBase.isSimulation():
            return self._sim_left_rpm
        return self.left_encoder.getVelocity()

    def get_right_rpm(self) -> float:
        if wpilib.RobotBase.isSimulation():
            return self._sim_right_rpm
        return self.right_encoder.getVelocity()

    def launcher_at_rpm(self, target_rpm: float, tolerance: float) -> bool:
        left_rpm = self.get_left_rpm()
        right_rpm = self.get_right_rpm()
        left_err = abs(left_rpm - target_rpm)
        right_err = abs(right_rpm - target_rpm)
        at_target = left_err <= tolerance and right_err <= tolerance
        wpilib.SmartDashboard.putBoolean("Fuel/AtTargetRPM", at_target)
        return at_target

    def is_shooter_sustained_ready(
        self,
        target_rpm: float = FuelConstants.LAUNCHING_LAUNCHER_RPM,
        tolerance: float = FuelConstants.LAUNCHING_RPM_TOLERANCE,
    ) -> bool:
        """
        Requires both wheels to remain within tolerance of target_rpm for at least
        STABLE_RPM_HOLD_SECONDS (0.15s) before feeding.
        """
        return (
            self.launcher_at_rpm(target_rpm, tolerance)
            and self._stable_rpm_timer >= FuelConstants.STABLE_RPM_HOLD_SECONDS - 1e-6
        )

    def inject_shot_speed_drop(
        self, rpm_drop: float = FuelConstants.SHOT_RPM_DROP
    ) -> None:
        """
        Simulate the physical energy transfer when a ball is launched through the wheels.
        When a hardware hopper sensor is registered, inventory and shot counting are
        owned exclusively by debounced sensor transitions in poll_hopper_sensor().
        """
        self._sim_left_rpm = max(0.0, self._sim_left_rpm - rpm_drop)
        self._sim_right_rpm = max(0.0, self._sim_right_rpm - rpm_drop)
        self._left_prev_err = self._target_rpm - self._sim_left_rpm
        self._right_prev_err = self._target_rpm - self._sim_right_rpm
        self._stable_rpm_timer = 0.0
        if self._target_rpm > 0.0:
            self._last_non_idle_op = "LAUNCH"
            self._last_launch_feed_time = wpilib.Timer.getFPGATimestamp()
            self._time_since_launch_feed_s = 0.0
            self._polls_since_launch_feed = 0

        if self._hardware_ball_count_supplier is None:
            if self._on_ball_launched_callback is not None:
                self._on_ball_launched_callback()
            self.shots_fired += 1
            self.confirmed_shot_count = self.shots_fired
            if self.estimated_balls > 0:
                self.estimated_balls -= 1

    def shoot_at_speed_command(self) -> commands2.Command:
        def _build_command() -> commands2.Command:
            target_rpm = wpilib.SmartDashboard.getNumber(
                "Launching launcher RPM", FuelConstants.LAUNCHING_LAUNCHER_RPM
            )
            tolerance = wpilib.SmartDashboard.getNumber(
                "Launching RPM tolerance", FuelConstants.LAUNCHING_RPM_TOLERANCE
            )
            feeder_pct = wpilib.SmartDashboard.getNumber(
                "Launching feeder roller value", FuelConstants.INDEXER_LAUNCHING_PERCENT
            )

            def _feed_when_ready() -> None:
                if self.is_shooter_sustained_ready(target_rpm, tolerance):
                    self.set_feeder_roller(feeder_pct)
                else:
                    self.set_feeder_roller(0.0)

            return commands2.cmd.sequence(
                commands2.cmd.runOnce(lambda: self.set_shooter_rpm(target_rpm), self),
                commands2.cmd.waitUntil(
                    lambda: self.is_shooter_sustained_ready(target_rpm, tolerance)
                ),
                commands2.cmd.run(_feed_when_ready, self),
            )

        return (
            commands2.DeferredCommand(_build_command, self)
            .finallyDo(lambda _interrupted: self.stop())
            .withName("ShootAtRPM")
        )

    def periodic(self) -> None:
        if self.is_motion_inhibited():
            self.stop()

        if self._is_launching_feed_active:
            self._last_launch_feed_time = wpilib.Timer.getFPGATimestamp()
            self._time_since_launch_feed_s = 0.0
        else:
            self._time_since_launch_feed_s += self.SIM_DT

        # Poll real hardware hopper sensor if attached
        self.poll_hopper_sensor()
        self._hopper_polled_in_periodic = True

        if self._target_rpm > 0.0 and not self.is_motion_inhibited():
            if self.launcher_at_rpm(
                self._target_rpm, FuelConstants.LAUNCHING_RPM_TOLERANCE
            ):
                self._stable_rpm_timer += self.SIM_DT
            else:
                self._stable_rpm_timer = 0.0
        else:
            self._stable_rpm_timer = 0.0

        wpilib.SmartDashboard.putNumber("Fuel/Left RPM", round(self.get_left_rpm(), 0))
        wpilib.SmartDashboard.putNumber(
            "Fuel/Right RPM", round(self.get_right_rpm(), 0)
        )
        wpilib.SmartDashboard.putNumber(
            "Fuel/Indexer Output", round(self.indexer.getAppliedOutput(), 2)
        )
        wpilib.SmartDashboard.putNumber("Fuel/EstimatedBalls", self.estimated_balls)
        wpilib.SmartDashboard.putBoolean("Fuel/InventoryKnown", self.inventory_known)
        wpilib.SmartDashboard.putString(
            "Fuel/InventoryConfidence", self.inventory_confidence
        )
        wpilib.SmartDashboard.putBoolean(
            "Fuel/SustainedReady",
            self.is_shooter_sustained_ready(
                self._target_rpm
                if self._target_rpm > 0
                else FuelConstants.LAUNCHING_LAUNCHER_RPM
            ),
        )

    def simulationPeriodic(self) -> None:
        self.sim_step_count += 1
        if self.is_motion_inhibited():
            self.stop()

        battery_v = wpilib.simulation.RoboRioSim.getVInVoltage()
        if not math.isfinite(battery_v) or battery_v <= 0.0:
            battery_v = FuelConstants.NEO_MAX_VOLTAGE

        neo_max_rpm = FuelConstants.NEO_FREE_SPEED_RPM
        neo550_max_rpm = 11000.0

        # Compute closed-loop terminal voltage (in Volts) using the custom simulation velocity controller model
        if self._target_rpm > 0.0 and not self.is_motion_inhibited():
            left_v, self._left_integral_err, self._left_prev_err = (
                self.compute_closed_loop_voltage(
                    self._target_rpm,
                    self._sim_left_rpm,
                    self._left_integral_err,
                    self._left_prev_err,
                    battery_v,
                )
            )
            right_v, self._right_integral_err, self._right_prev_err = (
                self.compute_closed_loop_voltage(
                    self._target_rpm,
                    self._sim_right_rpm,
                    self._right_integral_err,
                    self._right_prev_err,
                    battery_v,
                )
            )
        else:
            left_v = self.left_launcher.get() * battery_v
            right_v = self.right_launcher.get() * battery_v

        # Apply weak-shooter fault if active (caps effective motor voltage at 55% -> ~3100 RPM max)
        fault_scale = 0.55 if self.shooter_weak_fault else 1.0
        left_v *= fault_scale
        right_v *= fault_scale

        self.last_left_applied_volts = left_v
        self.last_right_applied_volts = right_v

        steady_left_rpm = (left_v / FuelConstants.NEO_MAX_VOLTAGE) * neo_max_rpm
        steady_right_rpm = (right_v / FuelConstants.NEO_MAX_VOLTAGE) * neo_max_rpm

        alpha = self.SIM_DT / (self.FLYWHEEL_TIME_CONSTANT_S + self.SIM_DT)
        self._sim_left_rpm += (steady_left_rpm - self._sim_left_rpm) * alpha
        self._sim_right_rpm += (steady_right_rpm - self._sim_right_rpm) * alpha

        if abs(self._sim_left_rpm) < 5.0 and abs(left_v) < 0.1:
            self._sim_left_rpm = 0.0
        if abs(self._sim_right_rpm) < 5.0 and abs(right_v) < 0.1:
            self._sim_right_rpm = 0.0

        indexer_duty = 0.0 if self.is_motion_inhibited() else self.indexer.get()
        indexer_sim_rpm = indexer_duty * neo550_max_rpm

        # If feeder is running forward while shooter is spinning, model ball launch after 0.18s feed
        # when no external hardware hopper supplier is driving inventory transitions.
        if (
            self._hardware_ball_count_supplier is None
            and indexer_duty > 0.2
            and self._target_rpm > 0.0
        ):
            self._feed_shot_timer += self.SIM_DT
            if self._feed_shot_timer >= 0.18 - 1e-6:
                self._feed_shot_timer = 0.0
                if self.estimated_balls > 0:
                    self.inject_shot_speed_drop()
        else:
            self._feed_shot_timer = 0.0

        self._left_sim.iterate(self._sim_left_rpm, battery_v, self.SIM_DT)
        self._right_sim.iterate(self._sim_right_rpm, battery_v, self.SIM_DT)
        self._indexer_sim.iterate(indexer_sim_rpm, battery_v, self.SIM_DT)
