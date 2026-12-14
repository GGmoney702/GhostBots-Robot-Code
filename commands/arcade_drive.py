"""
ArcadeDrive command for teleop drivetrain control.
Applies a 0.05 deadband and cubic input shaping for fine low-speed control.
"""

import math
from typing import Callable

import commands2
import wpimath

from subsystems.drive_subsystem import DriveSubsystem


class ArcadeDrive(commands2.Command):
    CURVE_FACTOR = 0.7

    def __init__(
        self,
        drive_subsystem: DriveSubsystem,
        speed_supplier: Callable[[], float],
        rotation_supplier: Callable[[], float],
    ) -> None:
        super().__init__()
        self.drive_subsystem = drive_subsystem
        self.speed_supplier = speed_supplier
        self.rotation_supplier = rotation_supplier
        self.addRequirements(drive_subsystem)

    def execute(self) -> None:
        speed = wpimath.applyDeadband(self.speed_supplier(), 0.05)
        turn = wpimath.applyDeadband(self.rotation_supplier(), 0.05)

        k = self.CURVE_FACTOR
        speed = k * math.copysign(speed ** 3, speed) + (1.0 - k) * speed
        turn = k * math.copysign(turn ** 3, turn) + (1.0 - k) * turn

        self.drive_subsystem.drive(speed, turn)

    def isFinished(self) -> bool:
        return False
