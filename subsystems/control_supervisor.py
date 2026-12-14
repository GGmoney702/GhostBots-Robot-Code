"""Tracks control ownership (manual, override, assist, auto, paused, fault) and motor inhibits."""

from enum import Enum
import time
from typing import Callable, Optional

import commands2
import wpilib

from constants import OperatorConstants
from subsystems.climber_subsystem import ClimberSubsystem
from subsystems.drive_subsystem import DriveSubsystem
from subsystems.fuel_subsystem import FuelSubsystem


class ControlOwner(str, Enum):
    MANUAL = "Manual"
    DRIVER_OVERRIDE = "Manual - driver override"
    ASSISTED = "Assisted"
    AUTONOMOUS_CYCLE = "Autonomous Cycle"
    PAUSED = "Paused"
    FAULT = "Fault"


class ActionOutcome(str, Enum):
    NONE = "NONE"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    TIMED_OUT = "TIMED_OUT"
    TARGET_LOST = "TARGET_LOST"
    BLOCKED = "BLOCKED"
    SENSOR_FAULT = "SENSOR_FAULT"
    CANCELLED = "CANCELLED"


class ControlSupervisor(commands2.Subsystem):
    def __init__(
        self,
        drive_subsystem: DriveSubsystem,
        fuel_subsystem: FuelSubsystem,
        climber_subsystem: ClimberSubsystem,
        raw_fwd_supplier: Callable[[], float],
        raw_turn_supplier: Callable[[], float],
        clear_virtual_input_callback: Optional[Callable[[], None]] = None,
        release_manual_holds_callback: Optional[Callable[[], None]] = None,
        expire_leases_callback: Optional[Callable[[], None]] = None,
        release_all_holds_callback: Optional[Callable[[], None]] = None,
        expire_holds_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__()
        self.drive = drive_subsystem
        self.fuel = fuel_subsystem
        self.climber = climber_subsystem
        self.raw_fwd_supplier = raw_fwd_supplier
        self.raw_turn_supplier = raw_turn_supplier
        self.clear_virtual_input_callback = clear_virtual_input_callback
        self.release_manual_holds_callback = (
            release_manual_holds_callback or release_all_holds_callback
        )
        self.expire_leases_callback = (
            expire_leases_callback or expire_holds_callback
        )

        self._motion_inhibited: bool = False
        self.control_loop_faulted: bool = False
        self.control_loop_error: Optional[str] = None

        # Wire actuator-boundary motion_inhibited suppliers into all three subsystems
        self.drive.set_motion_inhibited_supplier(lambda: self._motion_inhibited)
        self.fuel.set_motion_inhibited_supplier(lambda: self._motion_inhibited)
        self.climber.set_motion_inhibited_supplier(lambda: self._motion_inhibited)
        self.drive._on_drive_output_callback = self.verify_manual_output_after_override

        self.owner: ControlOwner = ControlOwner.MANUAL
        self.current_task: str = "Manual Teleop Ready"
        self.wait_or_stop_reason: str = "None (Driver in control)"
        self.last_outcome: ActionOutcome = ActionOutcome.NONE
        self.last_stage_outcome: ActionOutcome = ActionOutcome.NONE
        self.endgame_armed: bool = False
        self.route_blocked_fault: bool = False

        self._active_command: Optional[commands2.Command] = None
        self._active_is_multi_stage: bool = False
        self.override_count: int = 0
        self.last_cancellation_latency_ms: float = 0.0
        self.last_detection_to_output_latency_ms: float = 0.0
        self.last_input_receipt_to_output_latency_ms: float = 0.0
        self.last_manual_output_latency_ms: float = 0.0
        self.last_takeover_latency_ms: float = 0.0
        self._input_receipt_perf: Optional[float] = None
        self._intent_first_detected_perf: Optional[float] = None
        self._override_intent_perf: Optional[float] = None
        self._awaiting_manual_output_verification: bool = False
        self.manual_resumed_after_override: bool = False

    @property
    def loop_fault_latched(self) -> bool:
        return self.control_loop_faulted

    @loop_fault_latched.setter
    def loop_fault_latched(self, value: bool) -> None:
        self.control_loop_faulted = bool(value)

    @property
    def loop_fault_reason(self) -> Optional[str]:
        return self.control_loop_error

    @loop_fault_reason.setter
    def loop_fault_reason(self, value: Optional[str]) -> None:
        self.control_loop_error = value

    @property
    def motion_inhibited(self) -> bool:
        return self._motion_inhibited

    @motion_inhibited.setter
    def motion_inhibited(self, value: bool) -> None:
        inhibited = bool(value)
        self._motion_inhibited = inhibited
        self.drive.motion_inhibited = inhibited
        self.fuel.motion_inhibited = inhibited
        self.climber.motion_inhibited = inhibited
        if inhibited:
            self.drive.stop()
            self.fuel.stop()
            self.climber.stop()

    def apply_all_safe_states(self) -> None:
        """Immediately command 0.0 output on drivetrain, fuel, and climber."""
        self.drive.stop()
        self.fuel.stop()
        self.climber.stop()

    def sanitize_scheduler(self, cancel_all_commands: bool = True) -> None:
        """Reset CommandScheduler internal flags and clear pending commands after a fault."""
        scheduler = commands2.CommandScheduler.getInstance()
        scheduler._inRunLoop = False
        scheduler._toSchedule.clear()
        scheduler._toCancel.clear()
        scheduler._endingCommands.clear()

        if cancel_all_commands:
            for cmd in list(scheduler._scheduledCommands.keys()):
                try:
                    cmd.end(True)
                except Exception:
                    pass
            scheduler._scheduledCommands.clear()
            scheduler._requirements.clear()

    def latch_control_loop_fault(self, error_msg: str) -> None:
        """Latch a loop fault, inhibit motion, cancel commands, and stop all motors."""
        self.control_loop_faulted = True
        self.control_loop_error = error_msg
        self.motion_inhibited = True

        if self.clear_virtual_input_callback is not None:
            self.clear_virtual_input_callback()
        if self.release_manual_holds_callback is not None:
            self.release_manual_holds_callback()

        self._active_command = None
        self._active_is_multi_stage = False

        self.sanitize_scheduler(cancel_all_commands=True)
        self.apply_all_safe_states()

        self.owner = ControlOwner.FAULT
        self.current_task = "Control Loop Fault (Motion Inhibited)"
        self.wait_or_stop_reason = f"FAULT: {error_msg}"
        self.last_outcome = ActionOutcome.SENSOR_FAULT

    def clear_control_loop_fault(self) -> None:
        self.control_loop_faulted = False
        self.control_loop_error = None

    def notify_driver_input_received(
        self, receipt_perf: Optional[float] = None
    ) -> None:
        """Record backend timestamp when non-zero driver input is received."""
        self._input_receipt_perf = (
            receipt_perf if receipt_perf is not None else time.perf_counter()
        )

    def is_driver_intent_detected(self) -> bool:
        """Read raw driver stick intent BEFORE any slew-rate smoothing (Teleop only)."""
        if wpilib.DriverStation.isAutonomous():
            self._intent_first_detected_perf = None
            return False
        fwd = abs(self.raw_fwd_supplier())
        turn = abs(self.raw_turn_supplier())
        detected = (
            fwd > OperatorConstants.OVERRIDE_DEADBAND
            or turn > OperatorConstants.OVERRIDE_DEADBAND
        )
        if detected and self._intent_first_detected_perf is None:
            self._intent_first_detected_perf = time.perf_counter()
        elif not detected:
            self._intent_first_detected_perf = None
        return detected

    def start_assisted_command(
        self,
        task_name: str,
        command: commands2.Command,
        is_multi_stage: bool = False,
    ) -> None:
        if self.control_loop_faulted:
            self.owner = ControlOwner.FAULT
            self.wait_or_stop_reason = "Blocked: Control loop fault latched"
            return
        if self.climber.is_hanging or self.climber.hang_latched:
            self.owner = ControlOwner.FAULT
            self.wait_or_stop_reason = "Blocked: Robot is hanging on Tower"
            return

        self.motion_inhibited = False
        self.cancel_active_assistance(
            reason="Switched to new assisted command",
            new_owner=ControlOwner.ASSISTED,
        )
        self.owner = ControlOwner.ASSISTED
        self.current_task = task_name
        self.wait_or_stop_reason = f"Executing {task_name}"
        self.last_outcome = ActionOutcome.RUNNING
        self.last_stage_outcome = ActionOutcome.RUNNING
        self._active_command = command
        self._active_is_multi_stage = is_multi_stage
        command.schedule()

    def start_autonomous_cycle(self, command: commands2.Command) -> None:
        if self.control_loop_faulted:
            self.owner = ControlOwner.FAULT
            self.wait_or_stop_reason = "Blocked: Control loop fault latched"
            return
        if self.climber.is_hanging or self.climber.hang_latched:
            self.owner = ControlOwner.FAULT
            self.wait_or_stop_reason = "Blocked: Robot is hanging on Tower"
            return

        self.motion_inhibited = False
        self.cancel_active_assistance(
            reason="Starting autonomous cycle",
            new_owner=ControlOwner.AUTONOMOUS_CYCLE,
        )
        self.owner = ControlOwner.AUTONOMOUS_CYCLE
        self.current_task = "Full Autonomous Cycle"
        self.wait_or_stop_reason = "Cycle active"
        self.last_outcome = ActionOutcome.RUNNING
        self.last_stage_outcome = ActionOutcome.RUNNING
        self._active_command = command
        self._active_is_multi_stage = True
        command.schedule()

    def cancel_active_assistance(
        self,
        reason: str = "Cancelled by operator (Driver in control)",
        new_owner: ControlOwner = ControlOwner.MANUAL,
        outcome: ActionOutcome = ActionOutcome.CANCELLED,
    ) -> None:
        """
        Ends active autonomous/assisted command and returns control to the human
        driver without disabling manual driving.
        """
        cmd = self._active_command
        self._active_command = None
        self._active_is_multi_stage = False

        if cmd is not None and cmd.isScheduled():
            cmd.cancel()

        self.apply_all_safe_states()

        self.owner = new_owner
        self.current_task = "Manual Drive"
        self.wait_or_stop_reason = reason
        self.last_outcome = outcome

    def stop_and_disable_motion(
        self, reason: str = "Stopped & inhibited by operator (Hold Safe)"
    ) -> None:
        """Cancel commands, zero motors, and keep motion inhibited until manual resume."""
        if self.clear_virtual_input_callback is not None:
            self.clear_virtual_input_callback()
        if self.release_manual_holds_callback is not None:
            self.release_manual_holds_callback()

        self.motion_inhibited = True
        self.cancel_active_assistance(
            reason=reason,
            new_owner=ControlOwner.PAUSED,
            outcome=ActionOutcome.CANCELLED,
        )
        self.current_task = "Stopped (Motion Inhibited)"

    def resume_manual_control(self) -> None:
        """Clear paused/fault state, flush pending commands, and return to manual drive."""
        self.motion_inhibited = True
        if self.clear_virtual_input_callback is not None:
            self.clear_virtual_input_callback()
        if self.release_manual_holds_callback is not None:
            self.release_manual_holds_callback()

        self._active_command = None
        self._active_is_multi_stage = False
        self.sanitize_scheduler(cancel_all_commands=True)
        self.apply_all_safe_states()

        self.control_loop_faulted = False
        self.control_loop_error = None
        self.motion_inhibited = False
        self.owner = ControlOwner.MANUAL
        self.current_task = "Manual Drive"
        self.wait_or_stop_reason = "Manual control resumed by operator"
        self.last_outcome = ActionOutcome.NONE

    def trigger_driver_override(self) -> None:
        """Cancel active assisted/auto commands when raw driver stick input is detected."""
        t0 = self._intent_first_detected_perf or time.perf_counter()
        self._override_intent_perf = t0
        self._awaiting_manual_output_verification = True
        self.override_count += 1
        self.motion_inhibited = False
        self.cancel_active_assistance(
            reason="Driver Override (stick moved; press Start Cycle or Assist to re-engage)",
            new_owner=ControlOwner.DRIVER_OVERRIDE,
            outcome=ActionOutcome.CANCELLED,
        )
        cancel_ms = max(0.01, (time.perf_counter() - t0) * 1000.0)
        self.last_cancellation_latency_ms = round(cancel_ms, 3)
        self.last_takeover_latency_ms = self.last_cancellation_latency_ms
        self.manual_resumed_after_override = False
        default_cmd = self.drive.getDefaultCommand()
        if default_cmd is not None:
            if not default_cmd.isScheduled():
                default_cmd.schedule()
            default_cmd.execute()

    def verify_manual_output_after_override(self) -> None:
        """Record override-to-drive-output latency once manual arcade drive applies output."""
        if not self._awaiting_manual_output_verification:
            return
        if (
            abs(self.drive.last_applied_fwd) > 1e-3
            or abs(self.drive.last_applied_rot) > 1e-3
        ):
            t_detect = self._override_intent_perf or time.perf_counter()
            t_receipt = self._input_receipt_perf or t_detect
            t_out = self.drive.last_nonzero_drive_perf or time.perf_counter()

            det_ms = max(
                self.last_cancellation_latency_ms,
                (t_out - t_detect) * 1000.0,
            )
            rec_ms = max(
                det_ms,
                (t_out - t_receipt) * 1000.0,
            )
            self.last_detection_to_output_latency_ms = round(det_ms, 3)
            self.last_input_receipt_to_output_latency_ms = round(rec_ms, 3)
            self.last_manual_output_latency_ms = self.last_input_receipt_to_output_latency_ms
            self.last_takeover_latency_ms = self.last_input_receipt_to_output_latency_ms
            self.manual_resumed_after_override = True
            self._awaiting_manual_output_verification = False
            self._input_receipt_perf = None

    def report_command_outcome(
        self,
        outcome: ActionOutcome,
        reason: str,
        task_name: Optional[str] = None,
        source_command: Optional[commands2.Command] = None,
        is_substage: bool = False,
    ) -> None:
        """Record a command or substage outcome without dropping parent mission ownership."""
        self.last_stage_outcome = outcome
        self.wait_or_stop_reason = reason
        if task_name is not None:
            self.current_task = task_name

        is_child_of_active = is_substage or (
            self._active_is_multi_stage
            and self._active_command is not None
            and source_command is not self._active_command
        )

        if outcome in (
            ActionOutcome.TIMED_OUT,
            ActionOutcome.TARGET_LOST,
            ActionOutcome.BLOCKED,
            ActionOutcome.SENSOR_FAULT,
        ):
            if is_child_of_active:
                # Let the parent mission command inspect the child outcome in its
                # execute() step (e.g., to enter SEARCH_FOR_BALL on temporary
                # TARGET_LOST or abort cleanly via finish_top_level_mission).
                self.last_outcome = outcome
            else:
                self.last_outcome = outcome
                cmd = self._active_command
                self._active_command = None
                self._active_is_multi_stage = False
                if cmd is not None and cmd.isScheduled():
                    cmd.cancel()
                self.owner = ControlOwner.FAULT
        elif outcome == ActionOutcome.SUCCEEDED:
            if is_child_of_active:
                # Intermediate stage succeeded; keep parent ownership & _active_command!
                self.last_outcome = ActionOutcome.RUNNING
            else:
                self.last_outcome = ActionOutcome.SUCCEEDED
                self.owner = ControlOwner.MANUAL
                self._active_command = None
                self._active_is_multi_stage = False
        else:
            self.last_outcome = outcome

    def finish_top_level_mission(
        self,
        mission_cmd: commands2.Command,
        outcome: ActionOutcome,
        reason: str,
        task_name: str,
    ) -> None:
        """Called ONLY when the top-level multi-stage mission command terminates."""
        if self._active_command is not None and mission_cmd is not self._active_command:
            return
        self.last_outcome = outcome
        self.wait_or_stop_reason = reason
        self.current_task = task_name
        self._active_command = None
        self._active_is_multi_stage = False
        if outcome == ActionOutcome.SUCCEEDED:
            self.owner = ControlOwner.MANUAL
        elif outcome == ActionOutcome.CANCELLED:
            if self.owner not in (
                ControlOwner.DRIVER_OVERRIDE,
                ControlOwner.PAUSED,
                ControlOwner.MANUAL,
            ):
                self.owner = ControlOwner.MANUAL
        else:
            self.owner = ControlOwner.FAULT

    def periodic(self) -> None:
        # 0. Expire stale virtual drive inputs and manual mechanism hold leases
        if self.expire_leases_callback is not None:
            self.expire_leases_callback()

        if self.control_loop_faulted:
            self.motion_inhibited = True
            self.apply_all_safe_states()
            return

        # 1. During Teleop, check raw stick intent BEFORE smoothing to allow instant takeover
        if not wpilib.DriverStation.isAutonomous() and self.owner in (
            ControlOwner.ASSISTED,
            ControlOwner.AUTONOMOUS_CYCLE,
        ):
            if self.is_driver_intent_detected():
                self.trigger_driver_override()

        # 2. Synchronize with CommandScheduler if _active_command ended or was interrupted externally
        if self._active_command is not None and not self._active_command.isScheduled():
            cmd = self._active_command
            cmd_outcome = getattr(cmd, "outcome", ActionOutcome.NONE)
            self._active_command = None
            self._active_is_multi_stage = False
            if self.owner in (ControlOwner.ASSISTED, ControlOwner.AUTONOMOUS_CYCLE):
                if cmd_outcome == ActionOutcome.SUCCEEDED:
                    self.owner = ControlOwner.MANUAL
                    self.last_outcome = ActionOutcome.SUCCEEDED
                elif cmd_outcome in (
                    ActionOutcome.TIMED_OUT,
                    ActionOutcome.TARGET_LOST,
                    ActionOutcome.BLOCKED,
                    ActionOutcome.SENSOR_FAULT,
                ):
                    self.owner = ControlOwner.FAULT
                    self.last_outcome = cmd_outcome
                else:
                    self.owner = ControlOwner.MANUAL
                    self.last_outcome = ActionOutcome.CANCELLED
                    self.wait_or_stop_reason = "Command interrupted or deselected"

        if self._motion_inhibited:
            self.apply_all_safe_states()

        self.verify_manual_output_after_override()

        wpilib.SmartDashboard.putString("Supervisor/Owner", self.owner.value)
        wpilib.SmartDashboard.putString("Supervisor/CurrentTask", self.current_task)
        wpilib.SmartDashboard.putString("Supervisor/Reason", self.wait_or_stop_reason)
        wpilib.SmartDashboard.putString(
            "Supervisor/LastOutcome", self.last_outcome.value
        )
        wpilib.SmartDashboard.putBoolean(
            "Supervisor/EndgameArmed", self.endgame_armed
        )
