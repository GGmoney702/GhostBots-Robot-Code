"""Autonomous routines for Team 10070."""

from typing import Optional

import commands2
import wpilib

from commands.mission_planner import NavigateToPoseCommand, ValidatedAimAndShootCommand
from constants import FieldConstants
from subsystems.climber_subsystem import ClimberAngleCommand, ClimberSubsystem
from subsystems.control_supervisor import ActionOutcome, ControlSupervisor
from subsystems.drive_subsystem import DriveSubsystem
from subsystems.fuel_subsystem import FuelSubsystem


class FullAutoRoutineCommand(commands2.Command):
    """Drives to the shooting spot while prepping climber, shoots, then drives to tower and climbs L1."""

    PREP_TIMEOUT_S = 4.0
    CLIMB_TIMEOUT_S = 4.5

    def __init__(
        self,
        drive: DriveSubsystem,
        fuel: FuelSubsystem,
        climber: ClimberSubsystem,
        supervisor: ControlSupervisor,
    ) -> None:
        super().__init__()
        self.drive = drive
        self.fuel = fuel
        self.climber = climber
        self.supervisor = supervisor
        self.addRequirements(drive, fuel, climber)

        self.stage: str = "IDLE"
        self.outcome: ActionOutcome = ActionOutcome.NONE
        self.climb_result_status: str = "NONE"

        self._nav_shoot_cmd: Optional[NavigateToPoseCommand] = None
        self._prep_cmd: Optional[ClimberAngleCommand] = None
        self._prep_done: bool = False
        self._nav_done: bool = False
        self._shoot_cmd: Optional[ValidatedAimAndShootCommand] = None
        self._nav_tower_cmd: Optional[NavigateToPoseCommand] = None
        self._climb_cmd: Optional[ClimberAngleCommand] = None
        self._stage_timer = wpilib.Timer()

    def initialize(self) -> None:
        self.outcome = ActionOutcome.RUNNING
        self.stage = "IDLE"
        self.climb_result_status = "NONE"
        self._nav_shoot_cmd = None
        self._prep_cmd = None
        self._shoot_cmd = None
        self._nav_tower_cmd = None
        self._climb_cmd = None

        alliance = wpilib.DriverStation.getAlliance()
        if alliance not in (
            wpilib.DriverStation.Alliance.kBlue,
            wpilib.DriverStation.Alliance.kRed,
        ):
            self.outcome = ActionOutcome.SENSOR_FAULT
            self.supervisor.finish_top_level_mission(
                self,
                ActionOutcome.SENSOR_FAULT,
                "Auto aborted: Alliance is unknown",
                "Auto Aborted (Alliance Unknown)",
            )
            return

        is_red = alliance == wpilib.DriverStation.Alliance.kRed
        shoot_pose = (
            FieldConstants.RED_SHOOT_POSE
            if is_red
            else FieldConstants.BLUE_SHOOT_POSE
        )

        self._nav_shoot_cmd = NavigateToPoseCommand(
            self.drive,
            self.supervisor,
            shoot_pose,
            task_label="Auto Navigate to Shoot Spot",
            timeout_seconds=4.5,
            is_substage=True,
            pre_spin_fuel=self.fuel,
        )
        self._prep_cmd = self.climber.prep_climber()
        self._nav_done = False
        self._prep_done = False
        self.stage = "NAV_AND_PREP"
        self._stage_timer.restart()
        self._nav_shoot_cmd.initialize()
        self._prep_cmd.initialize()

    def execute(self) -> None:
        if self.outcome != ActionOutcome.RUNNING:
            return

        if self.stage == "NAV_AND_PREP":
            # Execute climber prep first so a climber sensor fault cancels navigation on this exact tick
            if self._prep_cmd is not None and not self._prep_done:
                if self._stage_timer.hasElapsed(self.PREP_TIMEOUT_S):
                    self._prep_cmd.end(True)
                    self._prep_cmd.outcome = "TIMED_OUT"
                    self._prep_done = True
                else:
                    self._prep_cmd.execute()
                    if self._prep_cmd.isFinished():
                        self._prep_cmd.end(False)
                        self._prep_done = True

            # Check immediately if climber prep failed or faulted -> cancel parallel navigation now
            if self._prep_done:
                prep_out = (
                    self._prep_cmd.outcome if self._prep_cmd is not None else "NONE"
                )
                if prep_out != "SUCCEEDED" or not self.climber.is_sensor_healthy():
                    if self._nav_shoot_cmd is not None and not self._nav_done:
                        self._nav_shoot_cmd.end(True)
                        self._nav_done = True
                    self.drive.stop()
                    self.climber.stop()
                    self.outcome = (
                        ActionOutcome.TIMED_OUT
                        if prep_out == "TIMED_OUT"
                        else ActionOutcome.SENSOR_FAULT
                    )
                    self.supervisor.finish_top_level_mission(
                        self,
                        self.outcome,
                        f"Auto aborted: Climber prep failed ({prep_out})",
                        "Auto Aborted (Prep Failed)",
                    )
                    return

            if self._nav_shoot_cmd is not None and not self._nav_done:
                self._nav_shoot_cmd.execute()
                if self._nav_shoot_cmd.isFinished():
                    self._nav_shoot_cmd.end(False)
                    self._nav_done = True

            # Check immediately if navigation failed -> cancel parallel climber prep now
            if self._nav_done:
                nav_out = (
                    self._nav_shoot_cmd.outcome
                    if self._nav_shoot_cmd is not None
                    else ActionOutcome.NONE
                )
                if nav_out != ActionOutcome.SUCCEEDED:
                    if self._prep_cmd is not None and not self._prep_done:
                        self._prep_cmd.end(True)
                        self._prep_done = True
                    self.drive.stop()
                    self.climber.stop()
                    self.outcome = (
                        nav_out
                        if nav_out != ActionOutcome.NONE
                        else ActionOutcome.TIMED_OUT
                    )
                    self.supervisor.finish_top_level_mission(
                        self,
                        self.outcome,
                        "Auto aborted: Drive did not reach shooting position",
                        "Auto Aborted (Drive Failed)",
                    )
                    return

            if not (self._nav_done and self._prep_done):
                return

            self.stage = "SHOOT"
            self._shoot_cmd = ValidatedAimAndShootCommand(
                self.drive,
                self.fuel,
                self.supervisor,
                timeout_seconds=4.5,
                is_substage=True,
            )
            self._shoot_cmd.initialize()

        elif self.stage == "SHOOT":
            if self._shoot_cmd is None:
                return
            self._shoot_cmd.execute()
            if not self._shoot_cmd.isFinished():
                return
            self._shoot_cmd.end(False)
            if self._shoot_cmd.outcome != ActionOutcome.SUCCEEDED:
                self.outcome = self._shoot_cmd.outcome
                self.supervisor.finish_top_level_mission(
                    self,
                    self.outcome,
                    "Auto aborted: Aim & Shoot did not succeed",
                    "Auto Aborted (Shoot Failed)",
                )
                return

            is_red = (
                wpilib.DriverStation.getAlliance()
                == wpilib.DriverStation.Alliance.kRed
            )
            tower_pose = (
                FieldConstants.RED_CLIMB_APPROACH_POSE
                if is_red
                else FieldConstants.BLUE_CLIMB_APPROACH_POSE
            )
            self.stage = "NAV_TO_TOWER"
            self._nav_tower_cmd = NavigateToPoseCommand(
                self.drive,
                self.supervisor,
                tower_pose,
                task_label="Auto Navigate to Tower",
                timeout_seconds=4.5,
                is_substage=True,
            )
            self._nav_tower_cmd.initialize()

        elif self.stage == "NAV_TO_TOWER":
            if self._nav_tower_cmd is None:
                return
            self._nav_tower_cmd.execute()
            if not self._nav_tower_cmd.isFinished():
                return
            self._nav_tower_cmd.end(False)
            if self._nav_tower_cmd.outcome != ActionOutcome.SUCCEEDED:
                self.outcome = self._nav_tower_cmd.outcome
                self.supervisor.finish_top_level_mission(
                    self,
                    self.outcome,
                    "Auto aborted: Did not reach Tower approach pose & heading",
                    "Auto Aborted (Tower Nav Failed)",
                )
                return

            if not self.climber.is_sensor_healthy():
                self.outcome = ActionOutcome.SENSOR_FAULT
                self.supervisor.finish_top_level_mission(
                    self,
                    ActionOutcome.SENSOR_FAULT,
                    "Auto aborted: Climber sensor unhealthy before L1 climb",
                    "Auto Aborted (Climber Sensor Fault)",
                )
                return

            self.stage = "CLIMB_L1"
            self._stage_timer.restart()
            self._climb_cmd = self.climber.auto_l1_climb()
            self._climb_cmd.initialize()

        elif self.stage == "CLIMB_L1":
            if self._climb_cmd is None:
                return
            if self._stage_timer.hasElapsed(self.CLIMB_TIMEOUT_S):
                self._climb_cmd.end(True)
                self._climb_cmd = None
                self.outcome = ActionOutcome.TIMED_OUT
                self.supervisor.finish_top_level_mission(
                    self,
                    ActionOutcome.TIMED_OUT,
                    "Auto aborted: L1 Climb timed out",
                    "Auto Aborted (Climb Timeout)",
                )
                return

            self._climb_cmd.execute()
            if not self._climb_cmd.isFinished():
                return
            self._climb_cmd.end(False)
            c_out = self._climb_cmd.outcome
            self._climb_cmd = None

            if c_out == "SUCCEEDED" and self.climber.is_sensor_healthy():
                self.outcome = ActionOutcome.SUCCEEDED
                if self.climber.climb_verified:
                    self.climb_result_status = "VERIFIED_HANG"
                    self.supervisor.finish_top_level_mission(
                        self,
                        ActionOutcome.SUCCEEDED,
                        "Full Auto sequence completed (Verified Hang)",
                        "Full Auto Complete (Verified Hang)",
                    )
                else:
                    self.climb_result_status = "ARM_POSITIONED_UNVERIFIED"
                    self.supervisor.finish_top_level_mission(
                        self,
                        ActionOutcome.SUCCEEDED,
                        "Full Auto completed: Arm positioned at L1 (Hang Unverified - No Load Engagement)",
                        "Full Auto Complete (Arm Positioned, Unverified Hang)",
                    )
            else:
                self.climb_result_status = "SENSOR_FAULT"
                self.outcome = ActionOutcome.SENSOR_FAULT
                self.supervisor.finish_top_level_mission(
                    self,
                    ActionOutcome.SENSOR_FAULT,
                    f"Auto aborted: Climb finished with {c_out}",
                    "Auto Aborted (Climb Fault)",
                )

    def isFinished(self) -> bool:
        return self.outcome != ActionOutcome.RUNNING

    def end(self, interrupted: bool) -> None:
        if self._nav_shoot_cmd is not None and not self._nav_done:
            self._nav_shoot_cmd.end(interrupted)
            self._nav_done = True
        if self._prep_cmd is not None and not self._prep_done:
            self._prep_cmd.end(interrupted)
            self._prep_done = True
        if self._shoot_cmd is not None and not self._shoot_cmd.isFinished():
            self._shoot_cmd.end(interrupted)
        if self._nav_tower_cmd is not None and not self._nav_tower_cmd.isFinished():
            self._nav_tower_cmd.end(interrupted)
        if self._climb_cmd is not None:
            self._climb_cmd.end(interrupted)
            self._climb_cmd = None

        self.drive.stop()
        self.fuel.stop()
        if not self.climber.is_hanging:
            self.climber.stop()

        if interrupted and self.outcome == ActionOutcome.RUNNING:
            self.outcome = ActionOutcome.CANCELLED
            self.supervisor.finish_top_level_mission(
                self,
                ActionOutcome.CANCELLED,
                self.supervisor.wait_or_stop_reason,
                self.supervisor.current_task,
            )


class DoNothingAutoCommand(commands2.Command):
    """Default autonomous command that keeps all mechanisms stopped."""

    def __init__(
        self,
        drive: DriveSubsystem,
        fuel: FuelSubsystem,
        climber: ClimberSubsystem,
        supervisor: ControlSupervisor,
    ) -> None:
        super().__init__()
        self.drive = drive
        self.fuel = fuel
        self.climber = climber
        self.supervisor = supervisor
        self.addRequirements(drive, fuel, climber)
        self.outcome: ActionOutcome = ActionOutcome.NONE

    def initialize(self) -> None:
        self.drive.stop()
        self.fuel.stop()
        if not self.climber.is_hanging:
            self.climber.stop()
        self.outcome = ActionOutcome.RUNNING
        self.supervisor.current_task = "Auto: Do Nothing"
        self.supervisor.wait_or_stop_reason = (
            "Default Do Nothing auto active (all motors stopped)"
        )
        self.supervisor.last_outcome = ActionOutcome.RUNNING
        self.supervisor.last_stage_outcome = ActionOutcome.SUCCEEDED

    def execute(self) -> None:
        self.drive.stop()
        self.fuel.stop()
        if not self.climber.is_hanging:
            self.climber.stop()

    def isFinished(self) -> bool:
        return False

    def getInterruptionBehavior(self) -> commands2.InterruptionBehavior:
        return commands2.InterruptionBehavior.kCancelIncoming

    def end(self, interrupted: bool) -> None:
        self.drive.stop()
        self.fuel.stop()
        if not self.climber.is_hanging:
            self.climber.stop()
        self.outcome = (
            ActionOutcome.CANCELLED if interrupted else ActionOutcome.SUCCEEDED
        )


class AutoRoutines:
    def __init__(
        self,
        drive_subsystem: DriveSubsystem,
        fuel_subsystem: FuelSubsystem,
        climber_subsystem: ClimberSubsystem,
        supervisor: ControlSupervisor,
    ) -> None:
        self.drive = drive_subsystem
        self.fuel = fuel_subsystem
        self.climber = climber_subsystem
        self.supervisor = supervisor

    def do_nothing(self) -> DoNothingAutoCommand:
        cmd = DoNothingAutoCommand(
            self.drive, self.fuel, self.climber, self.supervisor
        )
        cmd.setName("DoNothing")
        return cmd

    def full_auto(self) -> FullAutoRoutineCommand:
        cmd = FullAutoRoutineCommand(
            self.drive, self.fuel, self.climber, self.supervisor
        )
        cmd.setName("FullAuto")
        return cmd
