"""Container for robot subsystems, controller bindings, and sim field state."""

import math
from typing import List, Optional, Tuple

import commands2
from commands2.button import CommandXboxController
from pathplannerlib.auto import AutoBuilder, NamedCommands
import wpilib
import wpilib.simulation
from wpimath.filter import SlewRateLimiter

from commands.arcade_drive import ArcadeDrive
from commands.auto_routines import AutoRoutines
from commands.eject import Eject
from commands.intake import Intake
from commands.mission_planner import (
    AutonomousCycleCommand,
    CollectObservedBallCommand,
    NavGridPlanner,
    ValidatedAimAndShootCommand,
)
from constants import DriveConstants, FieldConstants, OperatorConstants
from match_status import MatchStatusPublisher
from subsystems.camera_subsystem import CameraSubsystem
from subsystems.climber_subsystem import ClimberSubsystem
from subsystems.control_supervisor import ControlSupervisor
from subsystems.drive_subsystem import DriveSubsystem
from subsystems.fuel_subsystem import FuelSubsystem


class RobotContainer:
    """Holds all robot subsystems, input bindings, and command helpers."""

    def __init__(self) -> None:
        # Subsystems
        self.camera_subsystem = CameraSubsystem()
        self.climber_subsystem = ClimberSubsystem()
        self.drive_subsystem = DriveSubsystem(
            vision_supplier=self.camera_subsystem.get_latest_vision_data,
            is_hanging_supplier=lambda: self.climber_subsystem.is_hanging,
        )
        self.fuel_subsystem = FuelSubsystem()

        # Controllers (Port 0: Driver, Port 1: Operator)
        if wpilib.RobotBase.isSimulation():
            for port in (
                OperatorConstants.DRIVER_CONTROLLER_PORT,
                OperatorConstants.OPERATOR_CONTROLLER_PORT,
            ):
                wpilib.simulation.DriverStationSim.setJoystickButtonCount(port, 12)
                wpilib.simulation.DriverStationSim.setJoystickAxisCount(port, 6)
                wpilib.simulation.DriverStationSim.setJoystickPOVCount(port, 1)
            wpilib.simulation.DriverStationSim.notifyNewData()

        self.driver_controller = CommandXboxController(
            OperatorConstants.DRIVER_CONTROLLER_PORT
        )
        self.operator_controller = CommandXboxController(
            OperatorConstants.OPERATOR_CONTROLLER_PORT
        )

        # Virtual input channel with per-control sequence watermarks & 250ms staleness timeout
        self._virtual_fwd: float = 0.0
        self._virtual_turn: float = 0.0
        self._virtual_input_timestamp: float = -1.0
        self._virtual_input_seq: int = -1
        self._drive_last_seq: int = -1
        self._client_session_id: Optional[str] = None
        self._retired_sessions: set[str] = set()
        self._known_sessions: set[str] = set()
        self._mech_last_seq: dict[str, int] = {}
        self._last_release_seq: dict[str, int] = {}
        self._last_hold_seq: dict[str, int] = {}
        self._last_release_all_seq: int = -1
        self.last_rejection_reason: str = "stale_sequence"

        # Manual hold commands with renewable 250ms server-side leases
        self._intake_hold_cmd = Intake(self.fuel_subsystem)
        self._eject_hold_cmd = Eject(self.fuel_subsystem)
        self._climb_up_hold_cmd = self.climber_subsystem.climb_up_command()
        self._climb_down_hold_cmd = self.climber_subsystem.climb_down_command()
        self._manual_hold_cmds = {
            "intake": self._intake_hold_cmd,
            "eject": self._eject_hold_cmd,
            "climb_up": self._climb_up_hold_cmd,
            "climb_down": self._climb_down_hold_cmd,
        }
        self._manual_hold_timestamps: dict[str, float] = {}

        # Control Supervisor (reads RAW driver intent BEFORE slew-rate smoothing)
        self.supervisor = ControlSupervisor(
            drive_subsystem=self.drive_subsystem,
            fuel_subsystem=self.fuel_subsystem,
            climber_subsystem=self.climber_subsystem,
            raw_fwd_supplier=self.get_raw_driver_forward,
            raw_turn_supplier=self.get_raw_driver_turn,
            clear_virtual_input_callback=self.clear_virtual_drive_input,
            release_all_holds_callback=self.release_all_manual_holds,
            expire_holds_callback=self.expire_stale_inputs_and_holds,
        )
        self._install_scheduler_exception_guard()

        # Slew-rate limiters for manual driving
        self.throttle_filter = SlewRateLimiter(2.5)
        self.turn_filter = SlewRateLimiter(2.0)

        # Default commands
        self.drive_subsystem.setDefaultCommand(
            ArcadeDrive(
                self.drive_subsystem,
                self._get_manual_arcade_forward,
                self._get_manual_arcade_turn,
            )
        )
        self.fuel_subsystem.setDefaultCommand(
            self.fuel_subsystem.run(self.fuel_subsystem.stop)
        )
        self.climber_subsystem.setDefaultCommand(
            self.climber_subsystem.run(self.climber_subsystem.stop)
        )

        # Ground-truth simulation balls (kept separate from robot's estimated state;
        # attached ONLY when running in simulation so hardware never sees canned balls)
        self.sim_balls: List[Tuple[int, float, float]] = []
        self.score_blue: int = 0
        self.score_red: int = 0
        self.inactive_hub_shots: int = 0
        if wpilib.RobotBase.isSimulation():
            self._spawn_default_sim_balls()
            self.camera_subsystem.set_simulation_world_suppliers(
                true_pose_supplier=self.drive_subsystem.get_true_sim_pose,
                true_balls_supplier=lambda: self.sim_balls,
            )
            self.fuel_subsystem.set_on_ball_launched_callback(
                self._on_sim_ball_launched
            )

        # Register NamedCommands for PathPlanner autonomous routines
        NamedCommands.registerCommand(
            "Shoot",
            ValidatedAimAndShootCommand(
                self.drive_subsystem, self.fuel_subsystem, self.supervisor, 3.5
            ),
        )
        NamedCommands.registerCommand(
            "Climb", self.climber_subsystem.auto_l1_climb().withTimeout(5.0)
        )

        # Autonomous chooser
        try:
            self.auto_chooser = AutoBuilder.buildAutoChooser()
        except Exception:
            self.auto_chooser = wpilib.SendableChooser()

        self.auto_routines = AutoRoutines(
            self.drive_subsystem,
            self.fuel_subsystem,
            self.climber_subsystem,
            self.supervisor,
        )
        # Default to Do Nothing so auto does not drive unexpectedly during testing.
        self.auto_chooser.setDefaultOption(
            "Do Nothing", self.auto_routines.do_nothing()
        )
        self.auto_chooser.addOption("do nothing", self.auto_routines.do_nothing())
        self.auto_chooser.addOption("Full Auto", self.auto_routines.full_auto())
        self.auto_chooser.addOption("full auto", self.auto_routines.full_auto())
        wpilib.SmartDashboard.putData("Auto Chooser", self.auto_chooser)
        wpilib.SmartDashboard.putString("Speed Multiplier", "100%")

        self.configure_bindings()

    # Virtual input & session tracking
    def _install_scheduler_exception_guard(self) -> None:
        """Wrap CommandScheduler.run() so exceptions stop motors and clear queued commands."""
        scheduler = commands2.CommandScheduler.getInstance()
        if not hasattr(scheduler, "_orig_unwrapped_run"):
            setattr(scheduler, "_orig_unwrapped_run", scheduler.run)
        orig_run = getattr(scheduler, "_orig_unwrapped_run")

        def _guarded_run() -> None:
            if self.supervisor.loop_fault_latched:
                self.release_all_manual_holds()
                self.clear_virtual_drive_input()
                self.supervisor.sanitize_scheduler(cancel_all_commands=True)
                self.drive_subsystem.stop()
                self.fuel_subsystem.stop()
                self.climber_subsystem.stop()
                return
            try:
                orig_run()
            except Exception as exc:
                self.release_all_manual_holds()
                self.clear_virtual_drive_input()
                self.supervisor.latch_control_loop_fault(str(exc))
                self.drive_subsystem.stop()
                self.fuel_subsystem.stop()
                self.climber_subsystem.stop()

        scheduler.run = _guarded_run  # type: ignore[method-assign]

    def register_client_session(self, session_id: Optional[str]) -> bool:
        """Register a new browser session and retire the old one."""
        if session_id is None or not str(session_id).strip():
            self.last_rejection_reason = "invalid_session"
            return False
        sid = str(session_id).strip()
        if sid in self._retired_sessions:
            self.last_rejection_reason = "superseded_session"
            return False
        if sid != self._client_session_id:
            if self._client_session_id is not None:
                self._retired_sessions.add(self._client_session_id)
            self.clear_virtual_drive_input()
            self.release_all_manual_holds()
            self._client_session_id = sid
            self._known_sessions.add(sid)
            self._virtual_input_seq = -1
            self._drive_last_seq = -1
            self._mech_last_seq.clear()
            self._last_release_seq.clear()
            self._last_hold_seq.clear()
            self._last_release_all_seq = -1
        return True

    def validate_session_ownership(self, session_id: Optional[str]) -> bool:
        """Check that a browser request belongs to the active session."""
        if session_id is None or not str(session_id).strip():
            self.last_rejection_reason = "unregistered_session"
            return False
        sid = str(session_id).strip()
        if sid in self._retired_sessions:
            self.last_rejection_reason = "superseded_session"
            return False
        if self._client_session_id is None or sid != self._client_session_id:
            if sid in self._known_sessions:
                self.last_rejection_reason = "superseded_session"
            else:
                self.last_rejection_reason = "unregistered_session"
            return False
        return True

    def _validate_session_for_packet(
        self, session_id: Optional[str], seq: Optional[int] = None
    ) -> bool:
        return self.validate_session_ownership(session_id)

    def set_virtual_drive_input(
        self,
        fwd: float,
        turn: float,
        seq: Optional[int] = None,
        timestamp: Optional[float] = None,
        session_id: Optional[str] = None,
        _trusted_internal: bool = True,
    ) -> bool:
        """Set virtual drive input."""
        if (
            not _trusted_internal
            or session_id is not None
            or self._client_session_id is not None
        ):
            if not self.validate_session_ownership(session_id):
                return False
        clamped_fwd = max(-1.0, min(1.0, float(fwd)))
        clamped_turn = max(-1.0, min(1.0, float(turn)))
        is_neutral = abs(clamped_fwd) <= 1e-6 and abs(clamped_turn) <= 1e-6

        if seq is not None:
            s = int(seq)
            if s <= self._drive_last_seq or (
                not is_neutral and s <= self._last_release_all_seq
            ):
                self.last_rejection_reason = "stale_sequence"
                return False
            self._drive_last_seq = s
            self._virtual_input_seq = max(self._virtual_input_seq, s)

        now = (
            wpilib.Timer.getFPGATimestamp()
            if timestamp is None
            else float(timestamp)
        )
        if (
            abs(clamped_fwd) > OperatorConstants.OVERRIDE_DEADBAND
            or abs(clamped_turn) > OperatorConstants.OVERRIDE_DEADBAND
        ):
            self.supervisor.notify_driver_input_received()
        self._virtual_fwd = clamped_fwd
        self._virtual_turn = clamped_turn
        self._virtual_input_timestamp = now
        return True

    def clear_virtual_drive_input(self) -> None:
        self._virtual_fwd = 0.0
        self._virtual_turn = 0.0
        self._virtual_input_timestamp = -1.0
        if hasattr(self, "throttle_filter"):
            self.throttle_filter.reset(0.0)
        if hasattr(self, "turn_filter"):
            self.turn_filter.reset(0.0)

    def set_manual_hold(
        self,
        mechanism: str,
        active: bool,
        timestamp: Optional[float] = None,
        session_id: Optional[str] = None,
        seq: Optional[int] = None,
    ) -> bool:
        """Start, renew, or release a manual mechanism hold with a 250ms lease."""
        if not self.validate_session_ownership(session_id):
            return False

        mech = str(mechanism).strip()
        target_cmd = self._manual_hold_cmds.get(mech)
        if target_cmd is None:
            self.last_rejection_reason = "unknown_mechanism"
            return False

        if not active:
            if seq is not None:
                s = int(seq)
                if (
                    s <= self._mech_last_seq.get(mech, -1)
                    or s < self._last_hold_seq.get(mech, -1)
                ):
                    self.last_rejection_reason = "stale_sequence"
                    return False
                self._mech_last_seq[mech] = s
                self._last_release_seq[mech] = s
                self._virtual_input_seq = max(self._virtual_input_seq, s)
            else:
                cur_m = self._mech_last_seq.get(mech, -1)
                self._last_release_seq[mech] = cur_m

            self._manual_hold_timestamps.pop(mech, None)
            if target_cmd.isScheduled():
                target_cmd.cancel()
            if mech in ("intake", "eject"):
                self.fuel_subsystem.stop()
            elif mech in ("climb_up", "climb_down"):
                self.climber_subsystem.stop()
            return True

        # Active hold or renewal (active=True): validate against per-mechanism & release_all barriers
        if seq is not None:
            s = int(seq)
            if (
                s <= self._mech_last_seq.get(mech, -1)
                or s <= self._last_release_seq.get(mech, -1)
                or s <= self._last_release_all_seq
            ):
                self.last_rejection_reason = "stale_sequence"
                return False
            self._mech_last_seq[mech] = s
            self._last_hold_seq[mech] = s
            self._virtual_input_seq = max(self._virtual_input_seq, s)

        if (
            self.supervisor.motion_inhibited
            or self.supervisor.loop_fault_latched
            or wpilib.DriverStation.isAutonomous()
        ):
            self._manual_hold_timestamps.pop(mech, None)
            if target_cmd.isScheduled():
                target_cmd.cancel()
            if mech in ("intake", "eject"):
                self.fuel_subsystem.stop()
            elif mech in ("climb_up", "climb_down"):
                self.climber_subsystem.stop()
            self.last_rejection_reason = (
                "autonomous_mode_active"
                if wpilib.DriverStation.isAutonomous()
                else "motion_inhibited"
            )
            return False

        now = (
            wpilib.Timer.getFPGATimestamp()
            if timestamp is None
            else float(timestamp)
        )
        self._manual_hold_timestamps[mech] = now
        if not target_cmd.isScheduled():
            target_cmd.schedule()
        return True

    def handle_sequenced_release_all(
        self,
        session_id: Optional[str] = None,
        seq: Optional[int] = None,
    ) -> bool:
        """Handle sequenced release all."""
        if not self.validate_session_ownership(session_id):
            return False
        if seq is not None:
            s = int(seq)
            if s <= self._last_release_all_seq:
                self.last_rejection_reason = "stale_sequence"
                return False
            self._last_release_all_seq = s
            self._drive_last_seq = max(self._drive_last_seq, s)
            self._virtual_input_seq = max(self._virtual_input_seq, s)
            for m in self._manual_hold_cmds:
                self._last_release_seq[m] = max(self._last_release_seq.get(m, -1), s)
                self._mech_last_seq[m] = max(self._mech_last_seq.get(m, -1), s)
        self.clear_virtual_drive_input()
        self.release_all_manual_holds()
        return True

    def is_mechanism_held(self, mechanism: str) -> bool:
        """Return True if a manual mechanism hold has an active lease or scheduled command."""
        mech = str(mechanism).strip()
        cmd = self._manual_hold_cmds.get(mech)
        return (mech in self._manual_hold_timestamps) or (
            cmd is not None and cmd.isScheduled()
        )

    def release_all_manual_holds(self) -> None:
        """Immediately cancel all held mechanism commands and clear their leases."""
        self._manual_hold_timestamps.clear()
        for _mech, cmd in self._manual_hold_cmds.items():
            if cmd.isScheduled():
                cmd.cancel()
        self.fuel_subsystem.stop()
        if not self.climber_subsystem.is_hanging:
            self.climber_subsystem.stop()

    def expire_stale_inputs_and_holds(self) -> None:
        """Expire virtual drive inputs and manual holds older than 250ms."""
        self._get_valid_virtual_input()
        if self.supervisor.motion_inhibited or self.supervisor.loop_fault_latched:
            self.release_all_manual_holds()
            return

        now = wpilib.Timer.getFPGATimestamp()
        for mech, ts in list(self._manual_hold_timestamps.items()):
            age = now - ts
            if age < -0.005 or age > OperatorConstants.MANUAL_HOLD_LEASE_SECONDS:
                self._manual_hold_timestamps.pop(mech, None)
                cmd = self._manual_hold_cmds.get(mech)
                if cmd is not None and cmd.isScheduled():
                    cmd.cancel()
                if mech in ("intake", "eject"):
                    self.fuel_subsystem.stop()
                elif mech in ("climb_up", "climb_down"):
                    self.climber_subsystem.stop()

    def _get_valid_virtual_input(self) -> Tuple[float, float]:
        if self._virtual_input_timestamp < 0.0:
            return (0.0, 0.0)
        age = wpilib.Timer.getFPGATimestamp() - self._virtual_input_timestamp
        if age < -0.005 or age > OperatorConstants.VIRTUAL_INPUT_TIMEOUT_SECONDS:
            # Automatically expire stale virtual requests to neutral
            self._virtual_fwd = 0.0
            self._virtual_turn = 0.0
            self._virtual_input_timestamp = -1.0
            return (0.0, 0.0)
        return (self._virtual_fwd, self._virtual_turn)

    def get_raw_driver_forward(self) -> float:
        if wpilib.DriverStation.isAutonomous():
            return 0.0
        vfwd, _ = self._get_valid_virtual_input()
        stick_fwd = -self.driver_controller.getLeftY()
        if abs(vfwd) > abs(stick_fwd):
            return vfwd
        return stick_fwd

    def get_raw_driver_turn(self) -> float:
        if wpilib.DriverStation.isAutonomous():
            return 0.0
        _, vturn = self._get_valid_virtual_input()
        stick_turn = -self.driver_controller.getRightX()
        if abs(vturn) > abs(stick_turn):
            return vturn
        return stick_turn

    def _get_manual_arcade_forward(self) -> float:
        if (
            self.supervisor.motion_inhibited
            or self.supervisor.loop_fault_latched
            or wpilib.DriverStation.isAutonomous()
        ):
            self.throttle_filter.reset(0.0)
            return 0.0
        raw = self.get_raw_driver_forward()
        if self.supervisor._awaiting_manual_output_verification:
            self.throttle_filter.reset(raw)
            return raw
        return self.throttle_filter.calculate(raw)

    def _get_manual_arcade_turn(self) -> float:
        if (
            self.supervisor.motion_inhibited
            or self.supervisor.loop_fault_latched
            or wpilib.DriverStation.isAutonomous()
        ):
            self.turn_filter.reset(0.0)
            return 0.0
        raw = self.get_raw_driver_turn()
        if self.supervisor._awaiting_manual_output_verification:
            self.turn_filter.reset(raw)
            return raw
        return self.turn_filter.calculate(raw)

    def request_collect_assist(self) -> None:
        cmd = CollectObservedBallCommand(
            self.drive_subsystem,
            self.fuel_subsystem,
            self.camera_subsystem,
            self.supervisor,
            timeout_seconds=4.5,
            is_substage=False,
        )
        self.supervisor.start_assisted_command(
            "Collect Fuel (Vision Assist)", cmd, is_multi_stage=False
        )

    def request_aim_and_shoot(self) -> None:
        cmd = ValidatedAimAndShootCommand(
            self.drive_subsystem,
            self.fuel_subsystem,
            self.supervisor,
            timeout_seconds=5.0,
            is_substage=False,
        )
        self.supervisor.start_assisted_command(
            "Aim & Shoot at Hub", cmd, is_multi_stage=False
        )

    def request_autonomous_cycle(self) -> None:
        cmd = AutonomousCycleCommand(
            self.drive_subsystem,
            self.fuel_subsystem,
            self.climber_subsystem,
            self.camera_subsystem,
            self.supervisor,
        )
        self.supervisor.start_autonomous_cycle(cmd)

    def request_cancel(self) -> None:
        """Cancel active autonomy/assistance and return control to human driver."""
        self.supervisor.cancel_active_assistance(
            reason="Assistance cancelled (Driver in control)"
        )

    def request_stop_and_disable(
        self, reason: str = "Stopped & inhibited by operator (Hold Safe)"
    ) -> None:
        """Stop all motion persistently, clear held virtual inputs, and inhibit motion."""
        self.supervisor.stop_and_disable_motion(reason=reason)

    def request_resume_manual(self) -> None:
        """Clear PAUSED / motion_inhibited state and return to Manual driving."""
        self.supervisor.resume_manual_control()

    def toggle_endgame_arm(self) -> None:
        self.supervisor.endgame_armed = not self.supervisor.endgame_armed

    def configure_bindings(self) -> None:
        wpilib.DataLogManager.start()
        wpilib.DataLogManager.log("Configuring consistent button bindings")

        # Gate all driver and operator controller triggers so non-neutral buttons or
        # triggers cannot schedule manual/assisted commands or interrupt Autonomous.
        not_auto = lambda: not wpilib.DriverStation.isAutonomous()

        # Driver Controller (Port 0)
        self.driver_controller.start().and_(not_auto).onTrue(
            commands2.cmd.runOnce(
                self.drive_subsystem.toggle_drive_mode, self.drive_subsystem
            )
        )
        self.driver_controller.leftBumper().and_(not_auto).onTrue(
            commands2.cmd.runOnce(
                self.drive_subsystem.toggle_half_speed, self.drive_subsystem
            )
        )
        self.driver_controller.rightBumper().and_(not_auto).onTrue(
            commands2.cmd.runOnce(self.request_autonomous_cycle)
        )
        self.driver_controller.back().and_(not_auto).onTrue(
            commands2.cmd.runOnce(self.request_cancel)
        )
        self.driver_controller.leftTrigger().and_(not_auto).onTrue(
            commands2.cmd.runOnce(self.request_aim_and_shoot)
        )
        self.driver_controller.rightTrigger().and_(not_auto).onTrue(
            commands2.cmd.runOnce(
                self.drive_subsystem.reset_gyro, self.drive_subsystem
            )
        )

        # Speed presets
        self.driver_controller.a().and_(not_auto).onTrue(
            self.drive_subsystem.set_max_speed(1.0)
        )
        self.driver_controller.x().and_(not_auto).onTrue(
            self.drive_subsystem.set_max_speed(0.75)
        )
        self.driver_controller.y().and_(not_auto).onTrue(
            self.drive_subsystem.set_max_speed(0.50)
        )
        self.driver_controller.b().and_(not_auto).onTrue(
            self.drive_subsystem.set_max_speed(0.25)
        )

        # Operator Controller (Port 1)
        self.operator_controller.leftTrigger().and_(not_auto).whileTrue(
            Intake(self.fuel_subsystem)
        )
        self.operator_controller.rightTrigger().and_(not_auto).whileTrue(
            self.fuel_subsystem.shoot_at_speed_command()
        )
        self.operator_controller.a().and_(not_auto).onTrue(
            commands2.cmd.runOnce(self.request_collect_assist)
        )
        self.operator_controller.b().and_(not_auto).onTrue(
            commands2.cmd.runOnce(self.toggle_endgame_arm)
        )
        self.operator_controller.x().and_(not_auto).whileTrue(
            Eject(self.fuel_subsystem)
        )
        self.operator_controller.povUp().and_(not_auto).whileTrue(
            self.climber_subsystem.climb_up_command()
        )
        self.operator_controller.povDown().and_(not_auto).whileTrue(
            self.climber_subsystem.climb_down_command()
        )

    def get_autonomous_command(self) -> Optional[commands2.Command]:
        selected = self.auto_chooser.getSelected()
        if selected is not None:
            return selected
        return self.auto_routines.do_nothing()

    # Simulation field helpers
    def _spawn_default_sim_balls(self) -> None:
        self._sim_ball_vel: Dict[int, Tuple[float, float]] = {}
        self.sim_balls = [
            (1, 2.55, 3.20),
            (2, 2.55, 4.90),
            (3, 3.60, 2.50),
            (4, 3.60, 5.55),
            (5, 7.92, 3.00),
            (6, 7.92, 4.03),
            (7, 7.92, 5.05),
            (8, 8.62, 3.00),
            (9, 8.62, 4.03),
            (10, 13.90, 3.20),
        ]

    def _on_sim_ball_launched(self) -> None:
        """
        Evaluate physical scoring using ONLY true simulated robot geometry AND
        verify that the alliance Hub is currently ACTIVE per the 2026 manual.
        """
        alliance = wpilib.DriverStation.getAlliance()
        if alliance not in (
            wpilib.DriverStation.Alliance.kBlue,
            wpilib.DriverStation.Alliance.kRed,
        ):
            return

        true_pose = self.drive_subsystem.get_true_sim_pose()
        is_red = alliance == wpilib.DriverStation.Alliance.kRed
        hub = FieldConstants.RED_HUB if is_red else FieldConstants.BLUE_HUB

        dx = hub.X() - true_pose.X()
        dy = hub.Y() - true_pose.Y()
        dist = math.hypot(dx, dy)

        # True physical rear-shooter alignment error (never mixed with estimated heading)
        true_target_heading = (
            (math.degrees(math.atan2(dy, dx)) - 180.0 + 180.0) % 360.0
        ) - 180.0
        true_heading = ((true_pose.rotation().degrees() + 180.0) % 360.0) - 180.0
        true_align_err = abs(
            ((true_target_heading - true_heading + 180.0) % 360.0) - 180.0
        )

        physical_hit = (
            0.70 <= dist <= 4.25
            and true_align_err <= 8.0
            and self.fuel_subsystem.get_left_rpm() >= 3600.0
        )
        if not physical_hit:
            return

        # 2026 Manual: Fuel scored into an INACTIVE Hub awards 0 match points!
        match_snap = MatchStatusPublisher.compute_snapshot(alliance=alliance)
        if not match_snap.is_hub_active:
            self.inactive_hub_shots += 1
            return

        if is_red:
            self.score_red += 1
        else:
            self.score_blue += 1

    def update_simulation_world(self) -> None:
        """Update simulation world."""
        if not hasattr(self, "_sim_ball_vel"):
            self._sim_ball_vel = {}

        pose = self.drive_subsystem.get_true_sim_pose()
        rx = pose.X()
        ry = pose.Y()
        rad = pose.rotation().radians()
        cos_r = math.cos(rad)
        sin_r = math.sin(rad)

        intake_active = (
            self.fuel_subsystem.left_launcher.get() > 0.20
            and not getattr(self.fuel_subsystem, "_is_ejecting_active", False)
            and self.fuel_subsystem.estimated_balls < FuelSubsystem.MAX_HOPPER_CAPACITY
        )
        intake_x = rx + cos_r * 0.42
        intake_y = ry + sin_r * 0.42

        if intake_active:
            for i in range(len(self.sim_balls) - 1, -1, -1):
                tid, bx, by = self.sim_balls[i]
                if math.hypot(bx - intake_x, by - intake_y) <= 0.48:
                    if self.fuel_subsystem.record_ball_pickup():
                        self.sim_balls.pop(i)
                        self._sim_ball_vel.pop(tid, None)
                        break

        # Physical bumper-to-ball collision & rolling physics
        ball_r = 0.12
        hx = DriveConstants.BUMPER_HALF_LENGTH_METERS
        hy = DriveConstants.BUMPER_HALF_WIDTH_METERS
        robot_spd = self.drive_subsystem.get_linear_speed_mps()
        fwd_sign = 1.0 if self.drive_subsystem.last_applied_fwd >= 0.0 else -1.0
        rvx = cos_r * robot_spd * fwd_sign
        rvy = sin_r * robot_spd * fwd_sign

        updated_balls: List[Tuple[int, float, float]] = []
        for tid, bx, by in self.sim_balls:
            vx, vy = self._sim_ball_vel.get(tid, (0.0, 0.0))

            # Integrate ball velocity with carpet rolling friction
            if abs(vx) > 1e-3 or abs(vy) > 1e-3:
                nx = bx + vx * 0.02
                ny = by + vy * 0.02
                # Bounce off perimeter walls & obstacles
                if nx < 0.60 + ball_r or nx > FieldConstants.FIELD_LENGTH_METERS - 0.60 - ball_r:
                    vx = -vx * 0.65
                    nx = max(0.60 + ball_r, min(FieldConstants.FIELD_LENGTH_METERS - 0.60 - ball_r, nx))
                if ny < 0.60 + ball_r or ny > FieldConstants.FIELD_WIDTH_METERS - 0.60 - ball_r:
                    vy = -vy * 0.65
                    ny = max(0.60 + ball_r, min(FieldConstants.FIELD_WIDTH_METERS - 0.60 - ball_r, ny))
                if NavGridPlanner.is_map_available() and not NavGridPlanner.is_footprint_clear(
                    nx, ny, clearance_m=ball_r
                ):
                    if NavGridPlanner.is_footprint_clear(bx, ny, clearance_m=ball_r):
                        vx = -vx * 0.65
                        nx = bx
                    elif NavGridPlanner.is_footprint_clear(nx, by, clearance_m=ball_r):
                        vy = -vy * 0.65
                        ny = by
                    else:
                        vx = -vx * 0.65
                        vy = -vy * 0.65
                        nx, ny = bx, by
                bx, by = nx, ny
                vx *= 0.90
                vy *= 0.90
                if math.hypot(vx, vy) < 0.02:
                    vx, vy = 0.0, 0.0

            # Transform ball center into robot local frame
            dx = bx - rx
            dy = by - ry
            lx = dx * cos_r + dy * sin_r
            ly = -dx * sin_r + dy * cos_r

            # If intake is actively pulling this ball from the front, do not push it away
            in_front_intake_cone = intake_active and lx > 0.15 and abs(ly) < 0.44
            if not in_front_intake_cone:
                clamped_lx = max(-hx, min(hx, lx))
                clamped_ly = max(-hy, min(hy, ly))
                pen_x = lx - clamped_lx
                pen_y = ly - clamped_ly
                dist = math.hypot(pen_x, pen_y)
                if dist < ball_r:
                    if dist > 1e-5:
                        nlx = pen_x / dist
                        nly = pen_y / dist
                        push = (ball_r - dist) + 0.01
                    else:
                        # Ball center inside bumper box: push out toward nearest edge
                        if hx - abs(lx) < hy - abs(ly):
                            nlx = 1.0 if lx >= 0.0 else -1.0
                            nly = 0.0
                            push = (hx - abs(lx)) + ball_r + 0.01
                        else:
                            nlx = 0.0
                            nly = 1.0 if ly >= 0.0 else -1.0
                            push = (hy - abs(ly)) + ball_r + 0.01
                    # Convert local normal back to field coordinates
                    nwx = nlx * cos_r - nly * sin_r
                    nwy = nlx * sin_r + nly * cos_r
                    bx += nwx * push
                    by += nwy * push
                    imp = max(0.8, robot_spd * 1.15)
                    vx = rvx * 0.55 + nwx * imp
                    vy = rvy * 0.55 + nwy * imp

            if abs(vx) > 1e-3 or abs(vy) > 1e-3:
                self._sim_ball_vel[tid] = (vx, vy)
            else:
                self._sim_ball_vel.pop(tid, None)
            updated_balls.append((tid, bx, by))

        # Ball-to-ball elastic separation
        n_b = len(updated_balls)
        for i in range(n_b):
            id_a, ax, ay = updated_balls[i]
            for j in range(i + 1, n_b):
                id_b, bx, by = updated_balls[j]
                ddx = bx - ax
                ddy = by - ay
                d = math.hypot(ddx, ddy)
                min_d = 2.0 * ball_r
                if 1e-5 < d < min_d:
                    ov = 0.5 * (min_d - d)
                    ux, uy = ddx / d, ddy / d
                    ax -= ux * ov
                    ay -= uy * ov
                    bx += ux * ov
                    by += uy * ov
                    updated_balls[i] = (id_a, ax, ay)
                    updated_balls[j] = (id_b, bx, by)

        self.sim_balls = updated_balls

    def reset_simulation_scenario(self) -> None:
        self.clear_virtual_drive_input()
        self.release_all_manual_holds()
        self.supervisor.resume_manual_control()
        self.camera_subsystem.set_camera_lost_fault(False)
        self.supervisor.route_blocked_fault = False
        self.fuel_subsystem.set_shooter_weak_fault(False)
        self.climber_subsystem.sensor_fault = False
        self.climber_subsystem.clear_hanging_lock()
        self.climber_subsystem._sim_angle_deg = self.climber_subsystem.reset_angle
        self.climber_subsystem._update_sim_voltage()
        self.fuel_subsystem.estimated_balls = 2
        self.fuel_subsystem.inventory_known = True
        self.fuel_subsystem.shots_fired = 0
        self.fuel_subsystem.balls_acquired = 0
        self.fuel_subsystem.balls_ejected = 0
        self.score_blue = 0
        self.score_red = 0
        self.inactive_hub_shots = 0
        self.drive_subsystem.collision_count = 0
        self._spawn_default_sim_balls()

        start_pose = FieldConstants.START_IN_FRONT_OF_BLUE_HUB
        if wpilib.DriverStation.getAlliance() == wpilib.DriverStation.Alliance.kRed:
            start_pose = FieldConstants.START_IN_FRONT_OF_RED_HUB
        self.drive_subsystem.reset_pose(start_pose)
