"""Publishes 2026 match timer, shift status, and hub active state to SmartDashboard."""

from dataclasses import dataclass
import math
from typing import Optional
import wpilib


@dataclass(frozen=True)
class MatchSnapshot:
    game_state: str
    time_valid: bool
    alliance_known: bool
    hub_status: str  # "ACTIVE" | "INACTIVE" | "UNKNOWN"
    is_hub_active: bool
    is_endgame: bool
    period_time: float
    total_remaining: float
    time_until_shift: float
    shift_progress: float


class MatchStatusPublisher:
    AUTO_DURATION = 20.0
    TELEOP_DURATION = 140.0
    TOTAL_MATCH_DURATION = AUTO_DURATION + TELEOP_DURATION  # 160.0s

    @staticmethod
    def compute_snapshot(
        raw_time: Optional[float] = None,
        is_enabled: Optional[bool] = None,
        is_auto: Optional[bool] = None,
        is_teleop: Optional[bool] = None,
        alliance: Optional[wpilib.DriverStation.Alliance] = None,
        game_data: Optional[str] = None,
    ) -> MatchSnapshot:
        if raw_time is None:
            raw_time = wpilib.DriverStation.getMatchTime()
        if is_enabled is None:
            is_enabled = wpilib.DriverStation.isEnabled()
        if is_auto is None:
            is_auto = wpilib.DriverStation.isAutonomous()
        if is_teleop is None:
            is_teleop = wpilib.DriverStation.isTeleop()
        if alliance is None:
            alliance = wpilib.DriverStation.getAlliance()
        if game_data is None:
            game_data = wpilib.DriverStation.getGameSpecificMessage()

        max_plausible = (
            MatchStatusPublisher.AUTO_DURATION + 5.0
            if is_auto
            else MatchStatusPublisher.TELEOP_DURATION + 5.0
        )
        time_valid = (
            raw_time is not None
            and math.isfinite(raw_time)
            and 0.0 <= raw_time <= max_plausible
        )
        alliance_known = alliance in (
            wpilib.DriverStation.Alliance.kBlue,
            wpilib.DriverStation.Alliance.kRed,
        )
        period_time = max(0.0, raw_time) if time_valid else 0.0

        game_state = "Disabled"
        hub_status = "UNKNOWN"
        is_hub_active = False
        is_endgame = False
        total_remaining = MatchStatusPublisher.TOTAL_MATCH_DURATION
        time_until_shift = 0.0
        shift_max_time = 1.0

        if not is_enabled:
            game_state = "Disabled"
            hub_status = "INACTIVE"
            is_hub_active = False
        elif is_auto:
            if not time_valid:
                game_state = "Auto (Time Unavailable)"
                hub_status = "ACTIVE"
                is_hub_active = True
                total_remaining = MatchStatusPublisher.TOTAL_MATCH_DURATION
            else:
                clamped_auto = min(MatchStatusPublisher.AUTO_DURATION, period_time)
                game_state = "Auto"
                hub_status = "ACTIVE"
                is_hub_active = True
                time_until_shift = clamped_auto
                shift_max_time = MatchStatusPublisher.AUTO_DURATION
                total_remaining = clamped_auto + MatchStatusPublisher.TELEOP_DURATION
        elif is_teleop:
            if not time_valid:
                # Never treat unavailable time (-1.0) as Endgame!
                game_state = "Teleop (Time Unavailable)"
                hub_status = "UNKNOWN"
                is_hub_active = False
                is_endgame = False
                total_remaining = MatchStatusPublisher.TELEOP_DURATION
            else:
                clamped_teleop = min(MatchStatusPublisher.TELEOP_DURATION, period_time)
                total_remaining = clamped_teleop
                shift1_state = MatchStatusPublisher._shift1_status(alliance, game_data)

                if clamped_teleop > 130.0:
                    game_state = "Transition"
                    hub_status = "ACTIVE"
                    is_hub_active = True
                    time_until_shift = clamped_teleop - 130.0
                    shift_max_time = 10.0  # 2026 Transition is 10s (140 down to 130)
                elif clamped_teleop > 105.0:
                    game_state = "Shift 1"
                    hub_status = shift1_state
                    is_hub_active = shift1_state == "ACTIVE"
                    time_until_shift = clamped_teleop - 105.0
                    shift_max_time = 25.0
                elif clamped_teleop > 80.0:
                    game_state = "Shift 2"
                    hub_status = MatchStatusPublisher._invert_status(shift1_state)
                    is_hub_active = hub_status == "ACTIVE"
                    time_until_shift = clamped_teleop - 80.0
                    shift_max_time = 25.0
                elif clamped_teleop > 55.0:
                    game_state = "Shift 3"
                    hub_status = shift1_state
                    is_hub_active = shift1_state == "ACTIVE"
                    time_until_shift = clamped_teleop - 55.0
                    shift_max_time = 25.0
                elif clamped_teleop > 30.0:
                    game_state = "Shift 4"
                    hub_status = MatchStatusPublisher._invert_status(shift1_state)
                    is_hub_active = hub_status == "ACTIVE"
                    time_until_shift = clamped_teleop - 30.0
                    shift_max_time = 25.0
                else:
                    game_state = "Endgame"
                    hub_status = "ACTIVE"
                    is_hub_active = True
                    is_endgame = True
                    time_until_shift = clamped_teleop
                    shift_max_time = 30.0

        raw_progress = time_until_shift / shift_max_time if shift_max_time > 0 else 0.0
        shift_progress = max(0.0, min(1.0, raw_progress))

        return MatchSnapshot(
            game_state=game_state,
            time_valid=time_valid,
            alliance_known=alliance_known,
            hub_status=hub_status,
            is_hub_active=is_hub_active,
            is_endgame=is_endgame,
            period_time=round(period_time, 1),
            total_remaining=round(total_remaining, 1),
            time_until_shift=round(time_until_shift, 1),
            shift_progress=round(shift_progress, 3),
        )

    @staticmethod
    def publish() -> MatchSnapshot:
        snap = MatchStatusPublisher.compute_snapshot()
        wpilib.SmartDashboard.putBoolean("Match/TimeValid", snap.time_valid)
        wpilib.SmartDashboard.putBoolean("Match/AllianceKnown", snap.alliance_known)
        wpilib.SmartDashboard.putString("Match/HubStatus", snap.hub_status)
        wpilib.SmartDashboard.putBoolean("Match/IsHubActive", snap.is_hub_active)
        wpilib.SmartDashboard.putBoolean("Match/IsEndgame", snap.is_endgame)
        wpilib.SmartDashboard.putString("Match/GameState", snap.game_state)
        wpilib.SmartDashboard.putNumber(
            "Match/TimeUntilNextShiftText", snap.time_until_shift
        )
        wpilib.SmartDashboard.putNumber("Match/MatchTimeText", snap.total_remaining)
        wpilib.SmartDashboard.putNumber("Match/ShiftProgress", snap.shift_progress)
        return snap

    @staticmethod
    def _shift1_status(
        alliance: Optional[wpilib.DriverStation.Alliance], game_data: Optional[str]
    ) -> str:
        if alliance is None or not game_data or game_data[0] not in ("R", "B"):
            return "UNKNOWN"
        red_inactive_first = game_data[0] == "R"
        if alliance == wpilib.DriverStation.Alliance.kRed:
            return "INACTIVE" if red_inactive_first else "ACTIVE"
        return "ACTIVE" if red_inactive_first else "INACTIVE"

    @staticmethod
    def _invert_status(status: str) -> str:
        if status == "ACTIVE":
            return "INACTIVE"
        if status == "INACTIVE":
            return "ACTIVE"
        return "UNKNOWN"
