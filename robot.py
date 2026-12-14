#!/usr/bin/env python3
"""Main robot entry point for Team 10070."""

from typing import Optional
import commands2
import wpilib

from constants import FieldConstants
from match_status import MatchStatusPublisher
from robotcontainer import RobotContainer


class MyRobot(commands2.TimedCommandRobot):
    """Main TimedCommandRobot class with a guarded CommandScheduler tick."""

    autonomous_command: Optional[commands2.Command] = None

    def __init__(
        self, period: float = wpilib.TimedRobot.kDefaultPeriod / 1000.0
    ) -> None:
        # Register our guarded scheduler callback directly on TimedRobot so
        # exceptions inside commands/subsystems stop all motors cleanly.
        wpilib.TimedRobot.__init__(self, period)
        self.disabled_periodic_count: int = 0
        self.auto_periodic_count: int = 0
        self.teleop_periodic_count: int = 0
        self.test_periodic_count: int = 0
        self.last_loop_error: Optional[str] = None
        self._suppress_next_ds_init: Optional[str] = None
        self.addPeriodic(
            self.run_scheduler_guarded, period, self.kSchedulerOffset
        )

    def robotInit(self) -> None:
        self.disabled_periodic_count = 0
        self.auto_periodic_count = 0
        self.teleop_periodic_count = 0
        self.test_periodic_count = 0
        self.last_loop_error = None
        self.container = RobotContainer()

    @property
    def loop_fault_latched(self) -> bool:
        if hasattr(self, "container") and self.container is not None:
            return self.container.supervisor.loop_fault_latched
        return False

    @loop_fault_latched.setter
    def loop_fault_latched(self, val: bool) -> None:
        if hasattr(self, "container") and self.container is not None:
            self.container.supervisor.loop_fault_latched = bool(val)

    def handle_loop_exception(self, exc: BaseException) -> None:
        """Latch a loop fault, clear inputs/holds, and stop all motors."""
        err_msg = str(exc) or exc.__class__.__name__
        self.last_loop_error = err_msg
        if hasattr(self, "container") and self.container is not None:
            self.container.release_all_manual_holds()
            self.container.clear_virtual_drive_input()
            self.container.supervisor.latch_control_loop_fault(err_msg)
            self.container.drive_subsystem.stop()
            self.container.fuel_subsystem.stop()
            self.container.climber_subsystem.stop()

    def run_scheduler_guarded(self) -> None:
        """Run CommandScheduler.run() and catch exceptions to keep motors safe."""
        if hasattr(self, "container") and self.container is not None:
            if self.container.supervisor.loop_fault_latched:
                self.container.release_all_manual_holds()
                self.container.clear_virtual_drive_input()
                self.container.supervisor.sanitize_scheduler(cancel_all_commands=True)
                self.container.drive_subsystem.stop()
                self.container.fuel_subsystem.stop()
                self.container.climber_subsystem.stop()
                return
        try:
            commands2.CommandScheduler.getInstance().run()
        except Exception as exc:
            self.handle_loop_exception(exc)

    def robotPeriodic(self) -> None:
        MatchStatusPublisher.publish()

    def _simulationPeriodic(self) -> None:
        self.simulationPeriodic()

    def simulationPeriodic(self) -> None:
        if (
            hasattr(self, "container")
            and self.container is not None
            and self.container.supervisor.loop_fault_latched
        ):
            self.container.drive_subsystem.stop()
            self.container.fuel_subsystem.stop()
            self.container.climber_subsystem.stop()
            return
        self.container.update_simulation_world()

    def disabledInit(self) -> None:
        if getattr(self, "_suppress_next_ds_init", None) == "disabled":
            self._suppress_next_ds_init = None
            return
        self.container.request_stop_and_disable(reason="Robot Disabled")

    def disabledPeriodic(self) -> None:
        self.disabled_periodic_count += 1
        wpilib.SmartDashboard.putNumber(
            "Lifecycle/DisabledPeriodicCount", self.disabled_periodic_count
        )

    def autonomousInit(self) -> None:
        if getattr(self, "_suppress_next_ds_init", None) == "auto":
            self._suppress_next_ds_init = None
            return
        self.container.release_all_manual_holds()
        self.container.clear_virtual_drive_input()
        self.container.supervisor.motion_inhibited = False
        if wpilib.RobotBase.isSimulation():
            self.container.climber_subsystem.clear_hanging_lock()
            if (
                self.container.fuel_subsystem._hardware_ball_count_supplier is None
                and self.container.fuel_subsystem.estimated_balls <= 0
            ):
                self.container.fuel_subsystem.estimated_balls = 2
                self.container.fuel_subsystem.inventory_known = True
        self.autonomous_command = self.container.get_autonomous_command()

        starting_pose = FieldConstants.START_IN_FRONT_OF_BLUE_HUB
        if wpilib.DriverStation.getAlliance() == wpilib.DriverStation.Alliance.kRed:
            starting_pose = FieldConstants.START_IN_FRONT_OF_RED_HUB
        if getattr(self.container, "use_offset_auto_start", False):
            from wpimath.geometry import Pose2d, Rotation2d

            starting_pose = (
                Pose2d(14.10, 2.25, Rotation2d.fromDegrees(90.0))
                if wpilib.DriverStation.getAlliance()
                == wpilib.DriverStation.Alliance.kRed
                else Pose2d(2.55, 2.25, Rotation2d.fromDegrees(90.0))
            )
        self.container.camera_subsystem._latest_update = None
        self.container.drive_subsystem.reset_pose(starting_pose)

        if self.autonomous_command is not None:
            self.container.supervisor.start_autonomous_cycle(
                self.autonomous_command
            )

    def autonomousPeriodic(self) -> None:
        self.auto_periodic_count += 1
        wpilib.SmartDashboard.putNumber(
            "Lifecycle/AutoPeriodicCount", self.auto_periodic_count
        )

    def teleopInit(self) -> None:
        if getattr(self, "_suppress_next_ds_init", None) == "teleop":
            self._suppress_next_ds_init = None
            return
        was_stopped_pause = (
            self.container.supervisor.motion_inhibited
            and self.container.supervisor.owner.value == "Paused / Stopped"
        )
        stop_reason = self.container.supervisor.wait_or_stop_reason
        if self.autonomous_command is not None:
            self.autonomous_command.cancel()
        if was_stopped_pause:
            self.container.request_stop_and_disable(reason=stop_reason)
        else:
            self.container.supervisor.motion_inhibited = False
            self.container.supervisor.cancel_active_assistance(
                reason="Teleop started (Driver in control)"
            )

    def teleopPeriodic(self) -> None:
        self.teleop_periodic_count += 1
        wpilib.SmartDashboard.putNumber(
            "Lifecycle/TeleopPeriodicCount", self.teleop_periodic_count
        )

    def testInit(self) -> None:
        if getattr(self, "_suppress_next_ds_init", None) == "test":
            self._suppress_next_ds_init = None
            return
        commands2.CommandScheduler.getInstance().cancelAll()

    def testPeriodic(self) -> None:
        self.test_periodic_count += 1
        wpilib.SmartDashboard.putNumber(
            "Lifecycle/TestPeriodicCount", self.test_periodic_count
        )


if __name__ == "__main__":
    wpilib.run(MyRobot)
