"""
Eject command for reversing the FuelSubsystem to clear jammed game pieces.
"""

import commands2
import wpilib

from constants import FuelConstants
from subsystems.fuel_subsystem import FuelSubsystem


class Eject(commands2.Command):
    def __init__(self, fuel_subsystem: FuelSubsystem) -> None:
        super().__init__()
        self.fuel_subsystem = fuel_subsystem
        self.addRequirements(fuel_subsystem)

    def initialize(self) -> None:
        intake_pct = wpilib.SmartDashboard.getNumber(
            "Intaking intake roller value", FuelConstants.INTAKE_EJECT_PERCENT
        )
        feeder_pct = wpilib.SmartDashboard.getNumber(
            "Intaking intake roller value", FuelConstants.INDEXER_LAUNCHING_PERCENT
        )
        self.fuel_subsystem.set_intake_launcher_roller(-abs(intake_pct))
        self.fuel_subsystem.set_feeder_roller(feeder_pct)

    def end(self, interrupted: bool) -> None:
        self.fuel_subsystem.stop()

    def isFinished(self) -> bool:
        return False
