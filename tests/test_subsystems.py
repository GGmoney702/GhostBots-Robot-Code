"""Unit and integration tests for Team 10070 subsystems, commands, and sim server."""

import json
import math
from pathlib import Path
import time

import commands2
import hal
import wpilib
from wpilib.simulation import DriverStationSim
from wpimath.geometry import Pose2d, Rotation2d
from wpimath.kinematics import DifferentialDriveWheelSpeeds

from commands.eject import Eject
from commands.intake import Intake
from commands.mission_planner import (
    AutonomousCycleCommand,
    CollectObservedBallCommand,
    NavigateToPoseCommand,
    NavGridPlanner,
    ValidatedAimAndShootCommand,
)
from constants import ClimbConstants, DriveConstants, FieldConstants, FuelConstants
from match_status import MatchStatusPublisher
from robot import MyRobot
from sim_server import PythonSimRuntime
from subsystems.camera_subsystem import ObservedFuelTarget
from subsystems.climber_subsystem import ClimberSubsystem
from subsystems.control_supervisor import ActionOutcome, ControlOwner


def _set_sim_alliance_and_time(
    alliance: wpilib.DriverStation.Alliance,
    match_time: float = 135.0,
    game_data: str = "R",
    autonomous: bool = False,
    enabled: bool = True,
) -> None:
    station = (
        hal.AllianceStationID.kRed1
        if alliance == wpilib.DriverStation.Alliance.kRed
        else hal.AllianceStationID.kBlue1
    )
    DriverStationSim.setDsAttached(True)
    DriverStationSim.setAllianceStationId(station)
    DriverStationSim.setGameSpecificMessage(game_data)
    DriverStationSim.setMatchTime(match_time)
    DriverStationSim.setAutonomous(autonomous)
    DriverStationSim.setEnabled(enabled)
    DriverStationSim.notifyNewData()


def test_unified_physical_specifications() -> None:
    """Verify Python constants and PathPlanner settings.json agree and respect 12V limits."""
    settings_path = (
        Path(__file__).resolve().parent.parent / "deploy" / "pathplanner" / "settings.json"
    )
    data = json.loads(settings_path.read_text(encoding="utf-8"))

    assert math.isclose(
        data["driveWheelRadius"], DriveConstants.WHEEL_RADIUS_METERS, rel_tol=1e-4
    )
    assert math.isclose(data["driveGearing"], DriveConstants.GEAR_RATIO, rel_tol=1e-4)
    assert data["driveMotorType"] == "NEO"
    assert math.isclose(data["maxDriveSpeed"], DriveConstants.MAX_SPEED_MPS, rel_tol=1e-4)

    voltage_at_max = (
        DriveConstants.KS_DRIVE_VOLTS
        + DriveConstants.KV_DRIVE_VOLT_SECONDS_PER_METER * DriveConstants.MAX_SPEED_MPS
    )
    assert voltage_at_max <= 12.0


def test_match_timing_2026_and_clock_validity_bounds() -> None:
    """Verify 2026 match periods and rejection of -1, +inf, NaN, and implausible times."""
    auto_snap = MatchStatusPublisher.compute_snapshot(
        raw_time=20.0,
        is_enabled=True,
        is_auto=True,
        is_teleop=False,
        alliance=wpilib.DriverStation.Alliance.kBlue,
        game_data="",
    )
    assert auto_snap.time_valid
    assert math.isclose(auto_snap.total_remaining, 160.0)
    assert 0.0 <= auto_snap.shift_progress <= 1.0
    assert auto_snap.is_hub_active is True

    teleop_start = MatchStatusPublisher.compute_snapshot(
        raw_time=140.0,
        is_enabled=True,
        is_auto=False,
        is_teleop=True,
        alliance=wpilib.DriverStation.Alliance.kBlue,
        game_data="R",
    )
    assert teleop_start.game_state == "Transition"
    assert 0.0 <= teleop_start.shift_progress <= 1.0

    # Reject negative, +inf, NaN, and implausibly huge times (e.g. 999.0)
    for bad_time in (-1.0, float("inf"), float("nan"), 999.0):
        snap = MatchStatusPublisher.compute_snapshot(
            raw_time=bad_time,
            is_enabled=True,
            is_auto=False,
            is_teleop=True,
            alliance=wpilib.DriverStation.Alliance.kBlue,
            game_data="R",
        )
        assert not snap.time_valid
        assert not snap.is_endgame
        assert snap.game_state != "Endgame"
        assert not snap.is_hub_active
        assert snap.hub_status == "UNKNOWN"


def test_heading_reference_when_raw_gyro_differs_and_watchdog(
    control, robot: MyRobot
) -> None:
    """
    Verify get_heading() and turn commands use field heading even when raw gyro
    yaw deliberately differs, and verify MotorSafety watchdog feeding.
    """
    with control.run_robot():
        drive = robot.container.drive_subsystem

        # Set field pose to 135 deg without syncing simulated gyro yaw (which stays at 180 deg)
        target_pose = Pose2d(3.5, 4.0, Rotation2d.fromDegrees(135.0))
        drive.reset_pose(target_pose, sync_sim_physics=False)

        assert not math.isclose(
            drive.get_raw_gyro_rotation2d().degrees(),
            drive.get_heading(),
            abs_tol=5.0,
        )
        assert math.isclose(drive.get_heading(), 135.0, abs_tol=1e-2)

        # Verify set_wheel_velocities feeds DifferentialDrive watchdog
        before_count = drive.watchdog_feed_count
        drive.set_wheel_velocities(DifferentialDriveWheelSpeeds(1.2, 1.2))
        assert drive.watchdog_feed_count == before_count + 1
        assert drive.diff_drive.isSafetyEnabled()
        drive.stop()


def test_override_and_cancel_after_stage_transition_regression(
    control, robot: MyRobot
) -> None:
    """Override and cancel after stage transition regression."""
    with control.run_robot():
        _set_sim_alliance_and_time(wpilib.DriverStation.Alliance.kBlue, match_time=135.0)
        scheduler = commands2.CommandScheduler.getInstance()
        drive = robot.container.drive_subsystem
        fuel = robot.container.fuel_subsystem
        supervisor = robot.container.supervisor

        # Place robot directly at BLUE_SHOOT_POSE so NAV_TO_SHOOT succeeds on tick 1
        drive.reset_pose(FieldConstants.BLUE_SHOOT_POSE)
        fuel.estimated_balls = 2
        fuel.set_shooter_weak_fault(True)  # Keep AIM_AND_SHOOT running

        # Part 1: Test Driver Override after NAV_TO_SHOOT -> AIM_AND_SHOOT transition
        robot.container.request_autonomous_cycle()
        cycle_cmd = supervisor._active_command
        assert cycle_cmd is not None

        # Step scheduler so NAV_TO_SHOOT completes and transitions to AIM_AND_SHOOT
        for _ in range(4):
            scheduler.run()

        assert cycle_cmd.stage == "AIM_AND_SHOOT"
        assert cycle_cmd.isScheduled()
        # Crucial assertion: supervisor must STILL own the mission after child stage succeeded!
        assert supervisor.owner == ControlOwner.AUTONOMOUS_CYCLE
        assert supervisor._active_command is cycle_cmd

        # Now apply raw driver stick input (0.45)
        robot.container.set_virtual_drive_input(0.45, 0.0)
        scheduler.run()

        assert supervisor.owner == ControlOwner.DRIVER_OVERRIDE
        assert not cycle_cmd.isScheduled()
        assert cycle_cmd.outcome == ActionOutcome.CANCELLED
        assert supervisor.last_takeover_latency_ms > 0.0
        assert supervisor.manual_resumed_after_override is True

        # Release stick: mission must NOT restart
        robot.container.clear_virtual_drive_input()
        scheduler.run()
        assert not cycle_cmd.isScheduled()

        # Part 2: Test Cancel button after NAV_TO_SHOOT -> AIM_AND_SHOOT transition
        drive.reset_pose(FieldConstants.BLUE_SHOOT_POSE)
        robot.container.request_autonomous_cycle()
        cycle_cmd2 = supervisor._active_command
        for _ in range(4):
            scheduler.run()

        assert cycle_cmd2.stage == "AIM_AND_SHOOT"
        assert cycle_cmd2.isScheduled()

        robot.container.request_cancel()
        scheduler.run()

        assert not cycle_cmd2.isScheduled()
        assert supervisor.owner == ControlOwner.MANUAL
        assert drive.left_leader.get() == 0.0
        assert fuel.indexer.get() == 0.0
        fuel.set_shooter_weak_fault(False)


def test_single_simulation_update_per_tick_and_control_loop_health(
    control, robot: MyRobot
) -> None:
    """Single simulation update per tick and control loop health."""
    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        c_before = runtime.container.camera_subsystem.sim_step_count
        d_before = runtime.container.drive_subsystem.sim_step_count
        f_before = runtime.container.fuel_subsystem.sim_step_count
        cl_before = runtime.container.climber_subsystem.sim_step_count

        runtime.step_20ms()

        assert runtime.container.camera_subsystem.sim_step_count == c_before + 1
        assert runtime.container.drive_subsystem.sim_step_count == d_before + 1
        assert runtime.container.fuel_subsystem.sim_step_count == f_before + 1
        assert runtime.container.climber_subsystem.sim_step_count == cl_before + 1

        # Test control-loop freeze detection while HTTP state endpoint remains alive
        assert (
            runtime.handle_action(
                {"action": "init_session", "session_id": "health_sess"}
            )["ok"]
            is True
        )
        runtime.handle_action(
            {"action": "toggle_fault", "fault": "loop_stall", "session_id": "health_sess"}
        )
        state = runtime.get_state_dict()
        assert state["connected"] is True
        assert state["loop_healthy"] is False
        assert "Frozen" in state["four_questions"]["who_is_driving"]

        # Motion request must be rejected while loop is unhealthy
        res = runtime.handle_action(
            {"action": "drive", "fwd": 0.8, "turn": 0.0, "session_id": "health_sess"}
        )
        assert res["ok"] is False
        runtime.handle_action(
            {"action": "toggle_fault", "fault": "loop_stall", "session_id": "health_sess"}
        )


def test_virtual_input_expiration_and_stop_vs_cancel(
    control, robot: MyRobot
) -> None:
    """
    Verify stale virtual inputs expire to 0.0 after 250ms, and verify Cancel vs. Stop/Hold Safe.
    """
    with control.run_robot():
        container = robot.container
        now = wpilib.Timer.getFPGATimestamp()
        container.set_virtual_drive_input(0.85, -0.5, seq=1, timestamp=now)
        assert math.isclose(container.get_raw_driver_forward(), 0.85)

        # Simulate 300ms passing without a new browser packet (e.g. tab closed or focus lost)
        control.step_timing(seconds=0.35, autonomous=False, enabled=True)
        assert container.get_raw_driver_forward() == 0.0
        assert container.get_raw_driver_turn() == 0.0

        # Verify Stop / Hold Safe clears virtual inputs and inhibits motion (PAUSED)
        now2 = wpilib.Timer.getFPGATimestamp()
        container.set_virtual_drive_input(0.75, 0.0, seq=2, timestamp=now2)
        container.request_stop_and_disable()
        assert container.supervisor.owner == ControlOwner.PAUSED
        assert container.supervisor.motion_inhibited is True
        assert container.get_raw_driver_forward() == 0.0

        # Resume manual control clears inhibition
        container.request_resume_manual()
        assert container.supervisor.owner == ControlOwner.MANUAL
        assert container.supervisor.motion_inhibited is False


def test_climber_verification_sensor_fault_and_preference_limits_regression(
    control, robot: MyRobot
) -> None:
    """Climber verification sensor fault and preference limits regression."""
    with control.run_robot():
        climber = robot.container.climber_subsystem
        climber.clear_hanging_lock()
        climber._sim_angle_deg = 99.0
        climber._update_sim_voltage()

        # 1. Run auto_l1_climb() at initial 99 deg without engagement sensor
        climb_cmd = climber.auto_l1_climb()
        climb_cmd.initialize()
        climb_cmd.execute()
        assert climb_cmd.isFinished()
        climb_cmd.end(False)
        assert climb_cmd.outcome == "SUCCEEDED"
        assert climber.arm_at_target is True
        assert climber.climb_verified is False
        assert climber.is_hanging is False

        # 2. Fault sensor while angle is still at 99 deg -> must report SENSOR_FAULT
        climber.sensor_fault = True
        climber._update_sim_voltage()
        climb_cmd2 = climber.auto_l1_climb()
        climb_cmd2.initialize()
        climb_cmd2.execute()
        assert climb_cmd2.isFinished()
        climb_cmd2.end(False)
        assert climb_cmd2.outcome == "SENSOR_FAULT"
        assert climber.arm_at_target is False
        assert climber.climb_verified is False
        assert climber.is_hanging is False
        climber.sensor_fault = False
        climber._update_sim_voltage()

        # 3. Attempt to widen ClimberMaxAngle preference to 300 deg and drive at 175 deg
        wpilib.Preferences.setDouble(ClimberSubsystem.MAX_ANGLE_KEY, 300.0)
        climber.refresh_preferences()
        assert math.isclose(climber.max_angle, ClimbConstants.DEFAULT_MAX_ANGLE)

        climber._sim_angle_deg = 175.0
        climber._update_sim_voltage()
        climber.set_climber(ClimbConstants.CLIMBER_MOTOR_UP_PERCENT)
        assert climber.last_set_power == 0.0

        # Restore default preferences & angle
        wpilib.Preferences.setDouble(
            ClimberSubsystem.MAX_ANGLE_KEY, ClimbConstants.DEFAULT_MAX_ANGLE
        )
        climber._sim_angle_deg = 99.0
        climber._update_sim_voltage()


def test_shooter_feedforward_volts_per_rpm_and_weak_shooter_gate(
    control, robot: MyRobot
) -> None:
    """
    Verify kV uses Volts/RPM consistently (0.002114 V/RPM * 4000 RPM = 8.456 V)
    and weak shooter inhibits the feeder.
    """
    with control.run_robot():
        _set_sim_alliance_and_time(wpilib.DriverStation.Alliance.kBlue, match_time=135.0)
        fuel = robot.container.fuel_subsystem
        drive = robot.container.drive_subsystem
        supervisor = robot.container.supervisor

        # At 4000 RPM target and 4000 RPM measured (0 error), FF voltage must be ~8.456 V
        v_out, _, _ = fuel.compute_closed_loop_voltage(
            target_rpm=4000.0,
            measured_rpm=4000.0,
            integral_err=0.0,
            prev_err=0.0,
            battery_v=12.0,
        )
        expected_v_ff = (12.0 / 5676.0) * 4000.0
        assert math.isclose(v_out, expected_v_ff, rel_tol=1e-3)

        # Weak shooter fault prevents feeding
        fuel.stop()
        fuel._sim_left_rpm = 0.0
        fuel._sim_right_rpm = 0.0
        fuel.estimated_balls = 2
        fuel.set_shooter_weak_fault(True)
        drive.reset_pose(FieldConstants.BLUE_SHOOT_POSE)

        shoot_cmd = ValidatedAimAndShootCommand(
            drive, fuel, supervisor, timeout_seconds=0.05
        )
        shoot_cmd.initialize()
        control.step_timing(seconds=0.1, autonomous=False, enabled=True)
        for _ in range(5):
            fuel.simulationPeriodic()
            fuel.periodic()
            shoot_cmd.execute()
            if shoot_cmd.isFinished():
                break
        shoot_cmd.end(False)

        assert fuel.estimated_balls == 2
        assert shoot_cmd.outcome == ActionOutcome.SENSOR_FAULT
        fuel.set_shooter_weak_fault(False)


def test_last_visible_ball_pickup_succeeds_when_target_disappears(
    control, robot: MyRobot
) -> None:
    """Last visible ball pickup succeeds when target disappears."""
    with control.run_robot():
        drive = robot.container.drive_subsystem
        fuel = robot.container.fuel_subsystem
        camera = robot.container.camera_subsystem
        supervisor = robot.container.supervisor

        fuel.estimated_balls = 0
        now = wpilib.Timer.getFPGATimestamp()
        camera.inject_fuel_observation(
            ObservedFuelTarget(
                track_id=42,
                bearing_deg=0.0,
                distance_m=0.35,
                estimated_field_x=2.4,
                estimated_field_y=4.0,
                confidence=0.92,
                timestamp=now,
            )
        )

        collect_cmd = CollectObservedBallCommand(
            drive, fuel, camera, supervisor, timeout_seconds=2.0
        )
        collect_cmd.initialize()
        collect_cmd.execute()
        assert not collect_cmd.isFinished()

        # Ball enters intake AND disappears from floor on the same tick
        fuel.record_ball_pickup()
        camera.inject_fuel_observation(None)

        collect_cmd.execute()
        assert collect_cmd.isFinished()
        collect_cmd.end(False)
        assert collect_cmd.outcome == ActionOutcome.SUCCEEDED
        assert fuel.estimated_balls == 1


def test_tower_arrival_requires_correct_heading_and_obstacle_planner(
    control, robot: MyRobot
) -> None:
    """Tower arrival requires correct heading and obstacle planner."""
    with control.run_robot():
        drive = robot.container.drive_subsystem
        supervisor = robot.container.supervisor

        # Place robot at BLUE_CLIMB_APPROACH_POSE (X, Y) but facing 0 deg instead of 180 deg
        wrong_heading_pose = Pose2d(
            FieldConstants.BLUE_CLIMB_APPROACH_POSE.X(),
            FieldConstants.BLUE_CLIMB_APPROACH_POSE.Y(),
            Rotation2d.fromDegrees(0.0),
        )
        drive.reset_pose(wrong_heading_pose)

        nav_cmd = NavigateToPoseCommand(
            drive,
            supervisor,
            FieldConstants.BLUE_CLIMB_APPROACH_POSE,
            task_label="Tower Approach",
            timeout_seconds=4.0,
        )
        nav_cmd.initialize()
        nav_cmd.execute()
        # Must NOT finish immediately because heading error is 180 deg!
        assert not nav_cmd.isFinished()
        nav_cmd.end(True)

        # Verify NavGridPlanner finds multi-waypoint path around Blue Hub obstacle with >= 0.6864m swept clearance
        wps = NavGridPlanner.plan_waypoints(2.55, 4.03, 6.80, 4.03)
        assert wps is not None
        assert len(wps) > 1
        assert NavGridPlanner.is_route_clear(2.55, 4.03, wps)


def test_red_alliance_auto_and_prep_failure_gating(control, robot: MyRobot) -> None:
    """
    1. Red alliance autonomous selects RED_SHOOT_POSE and RED starting pose.
    2. Climber prep failure aborts full_auto() before shooting.
    """
    with control.run_robot():
        _set_sim_alliance_and_time(
            wpilib.DriverStation.Alliance.kRed,
            match_time=20.0,
            autonomous=True,
            enabled=True,
        )
        robot.autonomousInit()
        pose = robot.container.drive_subsystem.get_pose()
        assert math.isclose(
            pose.X(), FieldConstants.START_IN_FRONT_OF_RED_HUB.X(), abs_tol=0.05
        )

        auto_cmd = robot.container.auto_routines.full_auto()
        auto_cmd.initialize()
        assert auto_cmd._nav_shoot_cmd is not None
        assert math.isclose(
            auto_cmd._nav_shoot_cmd.target_pose.X(),
            FieldConstants.RED_SHOOT_POSE.X(),
            abs_tol=0.01,
        )

        # Now place robot at RED_SHOOT_POSE and inject climber sensor fault so prep fails
        robot.container.drive_subsystem.reset_pose(FieldConstants.RED_SHOOT_POSE)
        robot.container.climber_subsystem.sensor_fault = True
        robot.container.climber_subsystem._update_sim_voltage()

        auto_cmd2 = robot.container.auto_routines.full_auto()
        auto_cmd2.initialize()
        for _ in range(5):
            auto_cmd2.execute()
            if auto_cmd2.isFinished():
                break
        auto_cmd2.end(False)

        assert auto_cmd2.outcome == ActionOutcome.SENSOR_FAULT
        assert auto_cmd2.stage == "NAV_AND_PREP"
        robot.container.climber_subsystem.sensor_fault = False
        robot.container.climber_subsystem._update_sim_voltage()


def test_continuous_cycle_and_mid_cycle_endgame_transition_and_inactive_hub(
    control, robot: MyRobot
) -> None:
    """Continuous cycle and mid cycle endgame transition and inactive hub."""
    with control.run_robot():
        _set_sim_alliance_and_time(
            wpilib.DriverStation.Alliance.kBlue,
            match_time=135.0,  # Transition shift -> Hub is ACTIVE
            game_data="R",
            autonomous=False,
            enabled=True,
        )
        drive = robot.container.drive_subsystem
        fuel = robot.container.fuel_subsystem
        climber = robot.container.climber_subsystem
        camera = robot.container.camera_subsystem
        supervisor = robot.container.supervisor

        # 1. Start at BLUE_SHOOT_POSE with 1 ball in hopper and a visible floor ball
        drive.reset_pose(FieldConstants.BLUE_SHOOT_POSE)
        fuel.estimated_balls = 3  # Full hopper -> goes straight to NAV_TO_SHOOT -> AIM_AND_SHOOT
        now = wpilib.Timer.getFPGATimestamp()
        camera.inject_fuel_observation(
            ObservedFuelTarget(
                track_id=7,
                bearing_deg=5.0,
                distance_m=1.5,
                estimated_field_x=2.5,
                estimated_field_y=4.0,
                confidence=0.9,
                timestamp=now,
            )
        )

        cycle_cmd = AutonomousCycleCommand(
            drive, fuel, climber, camera, supervisor, max_cycles=3
        )
        supervisor.start_autonomous_cycle(cycle_cmd)
        # Step through the 3-tick (0.06s) settled arrival dwell of NAV_TO_SHOOT
        for _ in range(3):
            cycle_cmd.execute()
        assert cycle_cmd.stage == "AIM_AND_SHOOT"

        # Simulate shots completing
        fuel.shots_fired += 3
        fuel.estimated_balls = 0
        camera.inject_fuel_observation(
            ObservedFuelTarget(
                track_id=7,
                bearing_deg=5.0,
                distance_m=1.5,
                estimated_field_x=2.5,
                estimated_field_y=4.0,
                confidence=0.9,
                timestamp=wpilib.Timer.getFPGATimestamp(),
            )
        )
        cycle_cmd.execute()

        # Cycle 1 finished, and it must automatically loop back to COLLECT_BALL!
        assert cycle_cmd.cycles_completed == 1
        assert not cycle_cmd.isFinished()
        assert cycle_cmd.stage == "COLLECT_BALL"

        # 2. Arm Endgame and cross clock into Endgame (25.0s remaining)
        supervisor.endgame_armed = True
        _set_sim_alliance_and_time(
            wpilib.DriverStation.Alliance.kBlue,
            match_time=25.0,
            game_data="R",
            autonomous=False,
            enabled=True,
        )
        cycle_cmd.execute()
        assert cycle_cmd.stage == "NAV_TO_TOWER"
        cycle_cmd.end(True)
        supervisor.endgame_armed = False

        # 3. Inactive Hub test: Shift 1 (120s) with game_data="B" -> Blue Hub is INACTIVE
        wpilib.simulation.pauseTiming()
        try:
            _set_sim_alliance_and_time(
                wpilib.DriverStation.Alliance.kBlue,
                match_time=120.0,
                game_data="B",
                autonomous=False,
                enabled=True,
            )
            score_before = robot.container.score_blue
            inactive_before = robot.container.inactive_hub_shots
            drive.reset_pose(FieldConstants.BLUE_SHOOT_POSE)
            fuel._sim_left_rpm = 4000.0
            fuel._sim_right_rpm = 4000.0
            fuel.inject_shot_speed_drop()

            # Points must NOT increase when Hub is inactive!
            assert robot.container.score_blue == score_before
            assert robot.container.inactive_hub_shots == inactive_before + 1
        finally:
            wpilib.simulation.resumeTiming()


def test_loop_exception_latches_fault_stops_climber_and_accepts_release(
    control, robot: MyRobot
) -> None:
    """Loop exception latches fault stops climber and accepts release."""
    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        climber = runtime.container.climber_subsystem
        drive = runtime.container.drive_subsystem
        fuel = runtime.container.fuel_subsystem
        supervisor = runtime.container.supervisor

        # 1. Start a Climb Up manual hold and step once so climber is energized at +0.8
        assert (
            runtime.handle_action(
                {"action": "init_session", "session_id": "sess_loop_1"}
            )["ok"]
            is True
        )
        res_hold = runtime.handle_action(
            {
                "action": "hold_mechanism",
                "mechanism": "climb_up",
                "active": True,
                "session_id": "sess_loop_1",
            }
        )
        assert res_hold["ok"] is True
        runtime.step_20ms()
        assert runtime._climb_up_cmd.isScheduled()
        assert math.isclose(climber.last_set_power, ClimbConstants.CLIMBER_MOTOR_UP_PERCENT)

        # 2. Inject an exception in robotPeriodic() and step
        orig_periodic = robot.robotPeriodic
        last_good_wall_time = runtime.last_step_wall_time
        time.sleep(0.005)

        def _raising_periodic() -> None:
            raise RuntimeError("Simulated periodic fault")

        robot.robotPeriodic = _raising_periodic  # type: ignore[method-assign]
        try:
            runtime.step_20ms()
            angle_at_fault = climber.get_angle()

            # Verify fault is latched, timestamp did not advance, command cancelled, and climber stopped
            assert runtime.last_step_wall_time == last_good_wall_time
            assert runtime.get_state_dict()["loop_healthy"] is False
            assert supervisor.loop_fault_latched is True
            assert supervisor.motion_inhibited is True
            assert not runtime._climb_up_cmd.isScheduled()
            assert climber.last_set_power == 0.0

            # Subsequent ticks must NOT move the climber
            for _ in range(5):
                runtime.step_20ms()
            assert math.isclose(climber.get_angle(), angle_at_fault, abs_tol=1e-6)
            assert climber.last_set_power == 0.0

            # Release requests, neutral drive, and Stop MUST be accepted during the fault
            rel_res = runtime.handle_action(
                {
                    "action": "hold_mechanism",
                    "mechanism": "climb_up",
                    "active": False,
                    "session_id": "sess_loop_1",
                }
            )
            assert rel_res["ok"] is True
            neutral_res = runtime.handle_action(
                {"action": "drive", "fwd": 0.0, "turn": 0.0, "session_id": "sess_loop_1"}
            )
            assert neutral_res["ok"] is True
            stop_res = runtime.handle_action({"action": "stop"})
            assert stop_res["ok"] is True

            # Motion-initiating hold must be rejected during fault
            bad_hold = runtime.handle_action(
                {
                    "action": "hold_mechanism",
                    "mechanism": "climb_up",
                    "active": True,
                    "session_id": "sess_loop_1",
                }
            )
            assert bad_hold["ok"] is False
            assert climber.last_set_power == 0.0
        finally:
            robot.robotPeriodic = orig_periodic  # type: ignore[method-assign]

        # 3. Restore loop via manual_drive, then press Stop (motion_inhibited=True)
        runtime.handle_action({"action": "manual_drive", "session_id": "sess_loop_1"})
        runtime.step_20ms()
        assert runtime.get_state_dict()["loop_healthy"] is True
        assert supervisor.motion_inhibited is False

        runtime.handle_action({"action": "stop"})
        assert supervisor.motion_inhibited is True

        # Attempt Climb Up hold while motion_inhibited=True -> must NOT energize briefly
        inhibited_hold = runtime.handle_action(
            {
                "action": "hold_mechanism",
                "mechanism": "climb_up",
                "active": True,
                "session_id": "sess_loop_1",
            }
        )
        assert inhibited_hold["ok"] is False
        runtime.step_20ms()
        assert not runtime._climb_up_cmd.isScheduled()
        assert climber.last_set_power == 0.0

        # Direct actuator boundary calls must also be blocked while motion_inhibited=True
        drive.drive(0.8, 0.5)
        fuel.intake()
        climber.climb_up()
        assert drive.last_applied_fwd == 0.0
        assert fuel.left_launcher.get() == 0.0
        assert climber.last_set_power == 0.0

        # Resume manual control clears actuator inhibition
        runtime.handle_action({"action": "manual_drive", "session_id": "sess_loop_1"})
        assert supervisor.motion_inhibited is False


def test_manual_hold_lease_expiration_and_session_sequence(
    control, robot: MyRobot
) -> None:
    """Manual hold lease expiration and session sequence."""
    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        scheduler = commands2.CommandScheduler.getInstance()
        climber = runtime.container.climber_subsystem

        # 1. Start climb_up hold without renewing lease
        assert (
            runtime.handle_action({"action": "init_session", "session_id": "sess_1"})[
                "ok"
            ]
            is True
        )
        res = runtime.handle_action(
            {
                "action": "hold_mechanism",
                "mechanism": "climb_up",
                "active": True,
                "session_id": "sess_1",
            }
        )
        assert res["ok"] is True
        scheduler.run()
        assert runtime._climb_up_cmd.isScheduled()
        assert climber.last_set_power > 0.0

        # Advance time past 250ms lease without sending a heartbeat
        control.step_timing(seconds=0.32, autonomous=False, enabled=True)
        scheduler.run()
        assert not runtime._climb_up_cmd.isScheduled()
        assert climber.last_set_power == 0.0

        # 2. Session-aware sequence validation
        r1 = runtime.handle_action(
            {"action": "drive", "fwd": 0.6, "turn": 0.0, "seq": 10, "session_id": "sess_1"}
        )
        assert r1["ok"] is True
        assert math.isclose(runtime.container.get_raw_driver_forward(), 0.6)

        # Stale sequence in same session must be rejected explicitly (not silently ok=True)
        r_stale = runtime.handle_action(
            {"action": "drive", "fwd": -0.8, "turn": 0.0, "seq": 5, "session_id": "sess_1"}
        )
        assert r_stale["ok"] is False
        assert r_stale["error"] == "stale_sequence"
        assert math.isclose(runtime.container.get_raw_driver_forward(), 0.6)

        # Browser reload explicitly acquires a new session_id via init_session and starts at seq=1 -> must succeed!
        assert (
            runtime.handle_action({"action": "init_session", "session_id": "sess_2"})[
                "ok"
            ]
            is True
        )
        r_reload = runtime.handle_action(
            {"action": "drive", "fwd": 0.4, "turn": 0.0, "seq": 1, "session_id": "sess_2"}
        )
        assert r_reload["ok"] is True
        assert math.isclose(runtime.container.get_raw_driver_forward(), 0.4)
        runtime.handle_action({"action": "release_all", "session_id": "sess_2"})


def test_hanging_interlock_preserved_after_sensor_loss(
    control, robot: MyRobot
) -> None:
    """Hanging interlock preserved after sensor loss."""
    with control.run_robot():
        climber = robot.container.climber_subsystem
        drive = robot.container.drive_subsystem

        climber.clear_hanging_lock()
        climber._sim_angle_deg = ClimbConstants.DEFAULT_L1_CLIMB_ANGLE
        climber.sensor_fault = False
        climber._update_sim_voltage()

        # Establish verified hang with engagement sensor True
        engaged_state: bool | None = True
        climber.set_engagement_sensor_supplier(lambda: engaged_state)
        climber.periodic()

        assert climber.climb_verified is True
        assert climber.hang_latched is True
        assert climber.is_hanging is True

        # Now lose potentiometer health while hanging!
        climber.sensor_fault = True
        climber._update_sim_voltage()
        climber.periodic()

        # Live confidence (climb_verified) must clear, while load-bearing interlock stays latched!
        assert climber.climb_verified is False
        assert climber.hang_latched is True
        assert climber.is_hanging is True
        assert "HANG INTERLOCK LATCHED" in climber.get_verification_status()

        # Attempt driving and unsafe climber movement -> both MUST remain blocked!
        drive.drive(0.8, 0.4)
        assert drive.last_applied_fwd == 0.0
        assert drive.left_leader.get() == 0.0

        climber.climb_down()
        assert climber.last_set_power == 0.0
        climber.climb_up()
        assert climber.last_set_power == 0.0

        # Attempt explicit release while sensor is still faulted -> must fail!
        assert climber.release_hanging_interlock(robot_supported=True) is False
        assert climber.is_hanging is True

        # Restore healthy potentiometer, but engagement is still True -> release must still fail!
        climber.sensor_fault = False
        climber._update_sim_voltage()
        assert climber.release_hanging_interlock(robot_supported=True) is False
        assert climber.is_hanging is True

        # Now robot is supported on floor and engagement sensor reads False -> release succeeds!
        engaged_state = False
        assert climber.release_hanging_interlock(robot_supported=True) is True
        assert climber.hang_latched is False
        assert climber.is_hanging is False
        climber.set_engagement_sensor_supplier(lambda: None)


def test_normal_shooter_convergence_dwell_and_shot_recovery(
    control, robot: MyRobot
) -> None:
    """Normal shooter convergence dwell and shot recovery."""
    with control.run_robot():
        _set_sim_alliance_and_time(wpilib.DriverStation.Alliance.kBlue, match_time=135.0)
        fuel = robot.container.fuel_subsystem
        fuel.set_shooter_weak_fault(False)
        fuel.stop()
        fuel._sim_left_rpm = 0.0
        fuel._sim_right_rpm = 0.0
        fuel.estimated_balls = 2
        fuel.set_shooter_rpm(4000.0)

        # Step 40 ticks (0.80s) of physics + periodic
        rpm_history = []
        for _ in range(40):
            fuel.simulationPeriodic()
            fuel.periodic()
            rpm_history.append(fuel.get_left_rpm())

        # Must reach 4,000 ± 100 RPM on BOTH wheels and sustain >= 0.15s dwell
        assert 3900.0 <= fuel.get_left_rpm() <= 4100.0
        assert 3900.0 <= fuel.get_right_rpm() <= 4100.0
        assert fuel.is_shooter_sustained_ready(4000.0, 100.0) is True
        # Ensure no limit-cycle oscillation in the final 10 ticks
        for r in rpm_history[-10:]:
            assert 3950.0 <= r <= 4050.0

        # Fire a shot -> speed drops by 220 RPM (~3,785 RPM), pausing readiness
        fuel.inject_shot_speed_drop()
        fuel.periodic()
        assert fuel.get_left_rpm() < 3900.0
        assert fuel.is_shooter_sustained_ready(4000.0, 100.0) is False

        # Step another 20 ticks (0.40s) -> wheel recovers and re-establishes >= 0.15s dwell
        for _ in range(20):
            fuel.simulationPeriodic()
            fuel.periodic()
        assert 3900.0 <= fuel.get_left_rpm() <= 4100.0
        assert 3900.0 <= fuel.get_right_rpm() <= 4100.0
        assert fuel.is_shooter_sustained_ready(4000.0, 100.0) is True
        fuel.stop()


def test_navigation_collision_safety_and_high_spin_arrival_rejection(
    control, robot: MyRobot
) -> None:
    """Navigation collision safety and high spin arrival rejection."""
    with control.run_robot():
        drive = robot.container.drive_subsystem
        supervisor = robot.container.supervisor

        NavGridPlanner.reload_from_path()
        # 1. Both narrow-corridor reproduction pairs must be rejected (None)
        assert NavGridPlanner.plan_waypoints(3.75, 7.35, 11.25, 5.55) is None
        assert NavGridPlanner.plan_waypoints(8.85, 0.75, 12.15, 2.25) is None

        # 2. Diagonal corner-cutting check: create a temporary grid with a diagonal pinch
        orig_grid = [list(r) for r in NavGridPlanner._grid]
        try:
            # Block (row 10, col 10) and (row 11, col 11) so diagonal move (10,11)->(11,10) is pinched
            NavGridPlanner._grid[10][10] = True
            NavGridPlanner._grid[11][11] = True
            NavGridPlanner._clearance_cache.clear()
            assert not NavGridPlanner.is_segment_clear(
                11.5 * 0.3, 10.5 * 0.3, 10.5 * 0.3, 11.5 * 0.3, clearance_m=0.1
            )
        finally:
            NavGridPlanner._grid = orig_grid
            NavGridPlanner._clearance_cache.clear()

        # 3. Missing / corrupt navgrid.json must fail closed with ActionOutcome.BLOCKED
        assert NavGridPlanner.reload_from_path(Path("nonexistent_navgrid.json")) is False
        assert NavGridPlanner.is_map_available() is False
        nav_missing = NavigateToPoseCommand(
            drive, supervisor, FieldConstants.BLUE_SHOOT_POSE
        )
        nav_missing.initialize()
        assert nav_missing.isFinished()
        assert nav_missing.outcome == ActionOutcome.BLOCKED
        NavGridPlanner.reload_from_path()
        assert NavGridPlanner.is_map_available() is True

        # 4. High-spin arrival rejection: at target position & heading with 0 linear speed
        # but rotating at 60 deg/s -> must NOT report SUCCEEDED!
        drive.reset_pose(FieldConstants.BLUE_SHOOT_POSE)
        nav_spin = NavigateToPoseCommand(
            drive, supervisor, FieldConstants.BLUE_SHOOT_POSE, timeout_seconds=1.0
        )
        nav_spin.initialize()

        orig_omega = drive.get_angular_velocity_dps
        drive.get_angular_velocity_dps = lambda: 60.0  # type: ignore[method-assign]
        try:
            for _ in range(10):
                nav_spin.execute()
                assert not nav_spin.isFinished()
        finally:
            drive.get_angular_velocity_dps = orig_omega  # type: ignore[method-assign]

        # Now let angular velocity settle to 0.0 deg/s for the 3-tick (0.06s) dwell
        for _ in range(3):
            nav_spin.execute()
        assert nav_spin.isFinished()
        assert nav_spin.outcome == ActionOutcome.SUCCEEDED


def test_hopper_sensor_and_apriltag_pose_validation(
    control, robot: MyRobot
) -> None:
    """Hopper sensor and apriltag pose validation."""
    with control.run_robot():
        from subsystems.camera_subsystem import CameraSubsystem, VisionUpdate

        fuel = robot.container.fuel_subsystem
        drive = robot.container.drive_subsystem

        # 1. Hardware hopper sensor contract
        sensor_val: int | None = 2
        fuel.estimated_balls = 2
        fuel.balls_acquired = 0
        fuel.set_hopper_count_supplier(lambda: sensor_val)

        # Baseline initialization (2 balls preloaded) must not count as a new pickup
        fuel.poll_hopper_sensor()
        fuel.poll_hopper_sensor()
        assert fuel.get_confirmed_pickup_count() == 0
        assert fuel.estimated_balls == 2
        assert fuel.inventory_known is True

        # Single-tick noise spike to 3 while intaking -> filtered out by 2-tick debounce
        fuel.intake()
        sensor_val = 3
        fuel.poll_hopper_sensor()
        assert fuel.get_confirmed_pickup_count() == 0
        sensor_val = 2
        fuel.poll_hopper_sensor()
        assert fuel.get_confirmed_pickup_count() == 0

        # Sustained 2-tick increase to 3 while intaking -> confirms +1 pickup!
        sensor_val = 3
        fuel.poll_hopper_sensor()
        fuel.poll_hopper_sensor()
        assert fuel.get_confirmed_pickup_count() == 1
        assert fuel.estimated_balls == 3

        # Temporary sensor dropout (None) while not intaking, then recovery to 3 -> must NOT double-count!
        fuel.stop()
        sensor_val = None
        fuel.poll_hopper_sensor()
        assert fuel.inventory_known is False
        sensor_val = 3
        fuel.poll_hopper_sensor()
        fuel.poll_hopper_sensor()
        assert fuel.inventory_known is True
        assert fuel.get_confirmed_pickup_count() == 1
        fuel.set_hopper_count_supplier(None)

        # 2. AprilTag VisionUpdate validation
        drive.reset_pose(FieldConstants.BLUE_SHOOT_POSE)
        now = wpilib.Timer.getFPGATimestamp()

        bad_updates = [
            # NaN coordinate
            VisionUpdate(Pose2d(float("nan"), 4.0, Rotation2d()), now, (0.1, 0.1, 0.1)),
            # Out of field bounds
            VisionUpdate(Pose2d(25.0, 4.0, Rotation2d()), now, (0.1, 0.1, 0.1)),
            # Negative std_devs
            VisionUpdate(Pose2d(3.0, 4.0, Rotation2d()), now, (-0.1, 0.1, 0.1)),
            # Stale timestamp (5 seconds old)
            VisionUpdate(Pose2d(3.0, 4.0, Rotation2d()), now - 5.0, (0.1, 0.1, 0.1)),
            # Future timestamp
            VisionUpdate(Pose2d(3.0, 4.0, Rotation2d()), now + 5.0, (0.1, 0.1, 0.1)),
        ]
        for bad in bad_updates:
            assert CameraSubsystem.is_valid_vision_update(bad, now=now) is False
            robot.container.camera_subsystem.inject_vision_measurement(bad)
            drive.periodic()
            assert drive.is_pose_estimate_healthy() is True
            assert math.isclose(drive.get_pose().X(), FieldConstants.BLUE_SHOOT_POSE.X(), abs_tol=0.05)


def test_end_to_end_multi_cycle_and_live_endgame_via_physics(
    control, robot: MyRobot
) -> None:
    """End to end multi cycle and live endgame via physics."""
    with control.run_robot():
        _set_sim_alliance_and_time(
            wpilib.DriverStation.Alliance.kBlue,
            match_time=135.0,
            game_data="R",
            autonomous=False,
            enabled=True,
        )
        # Step one 20ms tick so TimedRobot runs teleopInit() before we schedule our mission
        wpilib.simulation.stepTiming(0.02)

        container = robot.container
        drive = container.drive_subsystem
        fuel = container.fuel_subsystem
        climber = container.climber_subsystem
        supervisor = container.supervisor

        # Place robot at BLUE_SHOOT_POSE with 0 initial balls and two balls in the Blue zone
        container.reset_simulation_scenario()
        drive.reset_pose(FieldConstants.BLUE_SHOOT_POSE)
        fuel.estimated_balls = 0
        fuel.shots_fired = 0
        fuel.balls_acquired = 0
        container.score_blue = 0
        container.sim_balls = [
            (101, 1.85, 3.90),
            (102, 2.55, 3.15),
        ]

        # Ensure camera has a fresh observation before starting the cycle
        wpilib.simulation.stepTiming(0.02)

        # Start match-long autonomous cycle (max_cycles=None by default)
        container.request_autonomous_cycle()
        cycle_cmd = supervisor._active_command
        assert isinstance(cycle_cmd, AutonomousCycleCommand)
        assert cycle_cmd.max_cycles is None

        # Run actual 20ms physics ticks until 2 full collect -> navigate -> shoot cycles complete
        saw_search_stage = False
        for _ in range(300):  # up to 6s simulated time
            wpilib.simulation.stepTiming(0.02)
            if cycle_cmd.stage == "SEARCH_FOR_BALL":
                saw_search_stage = True
            if cycle_cmd.cycles_completed >= 2 and cycle_cmd.stage == "SEARCH_FOR_BALL":
                break

        assert saw_search_stage is True
        assert cycle_cmd.cycles_completed >= 2
        assert fuel.balls_acquired >= 2
        assert fuel.shots_fired >= 2
        assert container.score_blue >= 2
        assert cycle_cmd.isScheduled()  # Remains engaged in SEARCH_FOR_BALL!

        # Now arm Endgame and cross match clock into Endgame (25.0s) -> live transition to Tower & L1 climb!
        supervisor.endgame_armed = True
        _set_sim_alliance_and_time(
            wpilib.DriverStation.Alliance.kBlue,
            match_time=25.0,
            game_data="R",
            autonomous=False,
            enabled=True,
        )
        for _ in range(400):  # up to 8s simulated time for NAV_TO_TOWER -> PREP_CLIMB -> CLIMB_L1
            wpilib.simulation.stepTiming(0.02)
            if cycle_cmd.isFinished():
                break

        assert cycle_cmd.isFinished()
        assert cycle_cmd.outcome == ActionOutcome.SUCCEEDED
        assert climber.arm_at_target is True
        assert math.isclose(
            climber.get_angle(), ClimbConstants.DEFAULT_L1_CLIMB_ANGLE, abs_tol=2.0
        )

        # Verify FullAutoRoutineCommand immediate parallel navigation cancellation on climber fault
        drive.reset_pose(Pose2d(2.55, 2.50, Rotation2d.fromDegrees(180.0)))
        climber.sensor_fault = True
        climber._update_sim_voltage()
        auto_cmd = container.auto_routines.full_auto()
        auto_cmd.initialize()
        auto_cmd.execute()
        # On the VERY FIRST execute() tick, climber prep fault must cancel _nav_shoot_cmd and stop drive!
        assert auto_cmd.isFinished()
        assert auto_cmd.outcome == ActionOutcome.SENSOR_FAULT
        assert auto_cmd._nav_done is True
        assert drive.last_applied_fwd == 0.0
        climber.sensor_fault = False
        climber._update_sim_voltage()


def test_exception_inside_scheduled_command_execute_recovery(
    control, robot: MyRobot
) -> None:
    """Exception inside scheduled command execute recovery."""
    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        drive = runtime.container.drive_subsystem
        supervisor = runtime.container.supervisor

        class ThrowingDriveCommand(commands2.Command):
            def __init__(self) -> None:
                super().__init__()
                self.addRequirements(drive)
                self.exec_count = 0
                self.should_throw = True

            def execute(self) -> None:
                self.exec_count += 1
                drive.drive(0.7, 0.0)
                if self.should_throw:
                    self.should_throw = False
                    raise RuntimeError("Command execute() failure after driving 0.7")

            def isFinished(self) -> bool:
                return False

            def end(self, interrupted: bool) -> None:
                drive.stop()

        bad_cmd = ThrowingDriveCommand()
        supervisor.start_assisted_command("Throwing Drive Command", bad_cmd)
        assert bad_cmd.isScheduled()

        # Step once: command executes, requests 0.7, and raises inside execute()
        runtime.step_20ms()
        assert bad_cmd.exec_count == 1
        assert supervisor.loop_fault_latched is True
        assert supervisor.motion_inhibited is True
        assert drive.last_applied_fwd == 0.0
        assert drive.left_leader.get() == 0.0
        assert not bad_cmd.isScheduled()

        # Click Manual Resume and step multiple ticks: exec_count must NEVER increase again,
        # and no stale 0.7 output may reach the motors!
        assert (
            runtime.handle_action(
                {"action": "init_session", "session_id": "sess_exc_1"}
            )["ok"]
            is True
        )
        res = runtime.handle_action(
            {"action": "manual_drive", "session_id": "sess_exc_1"}
        )
        assert res["ok"] is True
        assert supervisor.motion_inhibited is False
        assert not bad_cmd.isScheduled()

        for _ in range(5):
            runtime.step_20ms()
            assert bad_cmd.exec_count == 1
            assert math.isclose(drive.last_applied_fwd, 0.0, abs_tol=1e-6)
            assert math.isclose(drive.left_leader.get(), 0.0, abs_tol=1e-6)


def test_retired_session_takeover_and_delayed_hold_renewal_rejected(
    control, robot: MyRobot
) -> None:
    """Retired session takeover and delayed hold renewal rejected."""
    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        climber = runtime.container.climber_subsystem

        # 1. Retired session takeover
        assert runtime.handle_action(
            {"action": "init_session", "session_id": "page_A"}
        )["ok"] is True

        r_a10 = runtime.handle_action(
            {"action": "drive", "fwd": 0.6, "turn": 0.0, "seq": 10, "session_id": "page_A"}
        )
        assert r_a10["ok"] is True

        r_a5 = runtime.handle_action(
            {"action": "drive", "fwd": -0.5, "turn": 0.0, "seq": 5, "session_id": "page_A"}
        )
        assert r_a5["ok"] is False
        assert r_a5["error"] == "stale_sequence"

        # Page B acquires session and sends seq=1
        assert runtime.handle_action(
            {"action": "init_session", "session_id": "page_B"}
        )["ok"] is True
        r_b1 = runtime.handle_action(
            {"action": "drive", "fwd": 0.3, "turn": 0.0, "seq": 1, "session_id": "page_B"}
        )
        assert r_b1["ok"] is True
        assert math.isclose(runtime.container.get_raw_driver_forward(), 0.3)

        # Delayed Page A seq=5 (and even seq=11) arrives after Page B took over -> MUST be rejected!
        r_a5_delayed = runtime.handle_action(
            {"action": "drive", "fwd": 0.9, "turn": 0.0, "seq": 5, "session_id": "page_A"}
        )
        assert r_a5_delayed["ok"] is False
        assert r_a5_delayed["error"] == "superseded_session"
        assert math.isclose(runtime.container.get_raw_driver_forward(), 0.3)

        r_a11_delayed = runtime.handle_action(
            {"action": "drive", "fwd": 0.9, "turn": 0.0, "seq": 11, "session_id": "page_A"}
        )
        assert r_a11_delayed["ok"] is False
        assert r_a11_delayed["error"] == "superseded_session"
        assert math.isclose(runtime.container.get_raw_driver_forward(), 0.3)

        # 2. Delayed hold renewal arriving after release
        r_press = runtime.handle_action(
            {
                "action": "hold_mechanism",
                "mechanism": "climb_up",
                "active": True,
                "seq": 20,
                "session_id": "page_B",
            }
        )
        assert r_press["ok"] is True
        runtime.step_20ms()
        assert runtime._climb_up_cmd.isScheduled()
        assert climber.last_set_power > 0.0

        # Release Climb Up at seq=22
        r_release = runtime.handle_action(
            {
                "action": "hold_mechanism",
                "mechanism": "climb_up",
                "active": False,
                "seq": 22,
                "session_id": "page_B",
            }
        )
        assert r_release["ok"] is True
        runtime.step_20ms()
        assert not runtime._climb_up_cmd.isScheduled()
        assert climber.last_set_power == 0.0

        # Earlier in-flight renewal (seq=21, active=True) arrives AFTER seq=22 release -> MUST be rejected!
        r_delayed_renew = runtime.handle_action(
            {
                "action": "hold_mechanism",
                "mechanism": "climb_up",
                "active": True,
                "seq": 21,
                "session_id": "page_B",
            }
        )
        assert r_delayed_renew["ok"] is False
        assert r_delayed_renew["error"] == "stale_sequence"
        runtime.step_20ms()
        assert not runtime._climb_up_cmd.isScheduled()
        assert climber.last_set_power == 0.0


def test_oriented_and_swept_bumper_footprint_collision_rejection(
    control, robot: MyRobot
) -> None:
    """Oriented and swept bumper footprint collision rejection."""
    with control.run_robot():
        drive = robot.container.drive_subsystem
        supervisor = robot.container.supervisor

        half_extent = DriveConstants.ROBOT_WIDTH_METERS / 2.0
        assert math.isclose(
            DriveConstants.BUMPER_HALF_DIAGONAL_METERS,
            math.hypot(half_extent, half_extent),
            rel_tol=1e-5,
        )
        assert math.isclose(
            DriveConstants.BUMPER_CLEARANCE_METERS,
            math.hypot(half_extent, half_extent) + 0.05,
            rel_tol=1e-5,
        )

        # At (3.60, 2.10, 0 deg), axis-aligned bumper is outside cell (9, 12) [3.60..3.90] x [2.70..3.00],
        # but rotating to 45 deg puts the front-left corner inside blocked cell (9, 12).
        assert NavGridPlanner.does_oriented_bumper_collide(3.60, 2.10, 0.0, margin_m=0.0) is False
        assert NavGridPlanner.does_oriented_bumper_collide(3.60, 2.10, 40.0, margin_m=0.0) is True
        assert NavGridPlanner.does_oriented_bumper_collide(3.60, 2.10, 45.0, margin_m=0.0) is True
        assert NavGridPlanner.is_rotation_sweep_clear(3.60, 2.10, 0.0, 45.0, margin_m=0.0) is False
        assert NavGridPlanner.is_footprint_clear(3.60, 2.10) is False

        # Place robot at (3.60, 2.10, 0 deg) and command navigation to (3.60, 2.10, 45 deg)
        drive.reset_pose(Pose2d(3.60, 2.10, Rotation2d.fromDegrees(0.0)))
        unsafe_turn_cmd = NavigateToPoseCommand(
            drive,
            supervisor,
            Pose2d(3.60, 2.10, Rotation2d.fromDegrees(45.0)),
            task_label="Unsafe Turn Near Hub",
        )
        unsafe_turn_cmd.initialize()
        assert unsafe_turn_cmd.isFinished()
        assert unsafe_turn_cmd.outcome == ActionOutcome.BLOCKED
        assert drive.last_applied_fwd == 0.0
        assert drive.last_applied_rot == 0.0

        # Step simulation ticks and verify the physical bumper polygon never collides
        for _ in range(10):
            drive.simulationPeriodic()
            drive.periodic()
            p = drive.get_pose()
            assert (
                NavGridPlanner.does_oriented_bumper_collide(
                    p.X(), p.Y(), p.rotation().degrees(), margin_m=0.0
                )
                is False
            )


def test_hardware_shot_completion_and_pickup_debounce_disappearance(
    control, robot: MyRobot
) -> None:
    """Hardware shot completion and pickup debounce disappearance."""
    with control.run_robot():
        _set_sim_alliance_and_time(
            wpilib.DriverStation.Alliance.kBlue, match_time=135.0, game_data="R"
        )
        drive = robot.container.drive_subsystem
        fuel = robot.container.fuel_subsystem
        camera = robot.container.camera_subsystem
        supervisor = robot.container.supervisor

        # Part 1: Hardware hopper sensor 2-tick debounce + intake correlation + disappearance window
        hopper_reading: int | None = 0
        fuel.estimated_balls = 0
        fuel.balls_acquired = 0
        fuel.shots_fired = 0
        fuel.balls_ejected = 0
        # Use register_hardware_hopper_sensor with default debounce_ticks (must be 2!)
        fuel.register_hardware_hopper_sensor(lambda: hopper_reading)
        fuel.poll_hopper_sensor()
        fuel.poll_hopper_sensor()
        assert fuel.get_confirmed_pickup_count() == 0

        # Idle inventory increase (0 -> 1) while NOT intaking must NOT count as a pickup event
        fuel.stop()
        hopper_reading = 1
        fuel.poll_hopper_sensor()
        fuel.poll_hopper_sensor()
        assert fuel.get_confirmed_pickup_count() == 0
        assert fuel.estimated_balls == 1

        # Reset to 0 balls and run CollectObservedBallCommand
        hopper_reading = 0
        fuel.poll_hopper_sensor()
        fuel.poll_hopper_sensor()
        assert fuel.estimated_balls == 0

        now = wpilib.Timer.getFPGATimestamp()
        camera.set_hardware_fuel_observations(
            [
                ObservedFuelTarget(
                    track_id=55,
                    bearing_deg=0.0,
                    distance_m=0.30,
                    estimated_field_x=2.3,
                    estimated_field_y=4.0,
                    confidence=0.95,
                    timestamp=now,
                )
            ]
        )

        collect_cmd = CollectObservedBallCommand(
            drive, fuel, camera, supervisor, timeout_seconds=2.0
        )
        collect_cmd.initialize()
        collect_cmd.execute()  # Locks onto track_id=55 and activates intake rollers
        assert not collect_cmd.isFinished()

        # Ball enters intake: sensor sees 1st debounce sample (hopper_reading = 1),
        # and ball disappears from camera view before 2nd debounce sample!
        hopper_reading = 1
        camera.set_hardware_fuel_observations([])

        # Tick 1 after disappearance: polls 1st sample (pending debounce) and holds in confirmation window
        collect_cmd.execute()
        assert not collect_cmd.isFinished()
        assert collect_cmd.outcome == ActionOutcome.RUNNING

        # Tick 2 after disappearance: polls 2nd sample -> confirms pickup and finishes SUCCEEDED!
        collect_cmd.execute()
        assert collect_cmd.isFinished()
        collect_cmd.end(False)
        assert collect_cmd.outcome == ActionOutcome.SUCCEEDED
        assert fuel.get_confirmed_pickup_count() == 1
        assert fuel.estimated_balls == 1

        # Verify decrease during eject() increments balls_ejected, NOT shots_fired
        fuel.eject()
        hopper_reading = 0
        fuel.poll_hopper_sensor()
        fuel.poll_hopper_sensor()
        fuel.stop()
        assert fuel.balls_ejected == 1
        assert fuel.shots_fired == 0

        # Part 2: Hardware shooting completion via debounced hopper decreases (2 -> 1 -> 0)
        hopper_reading = 2
        fuel.poll_hopper_sensor()
        fuel.poll_hopper_sensor()
        assert fuel.estimated_balls == 2

        drive.reset_pose(FieldConstants.BLUE_SHOOT_POSE)
        # Pre-spin shooter to 4000 RPM and establish sustained readiness
        fuel.set_shooter_rpm(4000.0)
        fuel._sim_left_rpm = 4000.0
        fuel._sim_right_rpm = 4000.0
        for _ in range(10):
            fuel.periodic()
        assert fuel.is_shooter_sustained_ready() is True

        shoot_cmd = ValidatedAimAndShootCommand(
            drive, fuel, supervisor, timeout_seconds=3.0
        )
        shoot_cmd.initialize()
        shoot_cmd.execute()
        # Feeder is now actively launching!
        assert fuel._is_launching_feed_active is True
        assert not shoot_cmd.isFinished()

        # Ball 1 leaves hopper through feeder (2 -> 1 across 2 debounce ticks) without sim shot drop
        hopper_reading = 1
        fuel.periodic()
        shoot_cmd.execute()
        fuel.periodic()
        shoot_cmd.execute()
        assert fuel.shots_fired == 1
        assert not shoot_cmd.isFinished()

        # Ball 2 leaves hopper through feeder (1 -> 0 across 2 debounce ticks)
        hopper_reading = 0
        fuel.periodic()
        shoot_cmd.execute()
        fuel.periodic()
        shoot_cmd.execute()
        assert fuel.shots_fired == 2
        assert shoot_cmd.isFinished()
        shoot_cmd.end(False)
        assert shoot_cmd.outcome == ActionOutcome.SUCCEEDED

        fuel.register_hardware_hopper_sensor(None)


def test_inactive_hub_shift_waits_nonterminally_and_fires_when_active(
    control, robot: MyRobot
) -> None:
    """Inactive hub shift waits nonterminally and fires when active."""
    with control.run_robot():
        _set_sim_alliance_and_time(
            wpilib.DriverStation.Alliance.kBlue,
            match_time=120.0,  # Shift 1: with game_data="B", Blue Hub is INACTIVE
            game_data="B",
            autonomous=False,
            enabled=True,
        )
        wpilib.simulation.stepTiming(0.02)

        container = robot.container
        drive = container.drive_subsystem
        fuel = container.fuel_subsystem
        supervisor = container.supervisor

        drive.reset_pose(FieldConstants.BLUE_SHOOT_POSE)
        fuel.estimated_balls = 3
        fuel.shots_fired = 0
        container.score_blue = 0

        container.request_autonomous_cycle()
        cycle_cmd = supervisor._active_command
        assert isinstance(cycle_cmd, AutonomousCycleCommand)

        # Advance 6.0 simulated seconds (300 ticks of 20ms) on the real simulation clock
        # while Blue Hub is INACTIVE at 120s
        for _ in range(300):
            _set_sim_alliance_and_time(
                wpilib.DriverStation.Alliance.kBlue,
                match_time=120.0,
                game_data="B",
                autonomous=False,
                enabled=True,
            )
            wpilib.simulation.stepTiming(0.02)

        # Mission MUST still be active after 6.0s (> 5.0s timeout) and must NOT have fed balls!
        assert cycle_cmd.isScheduled() is True
        assert cycle_cmd.outcome == ActionOutcome.RUNNING
        assert cycle_cmd.stage == "AIM_AND_SHOOT"
        assert fuel.shots_fired == 0
        assert fuel.estimated_balls == 3

        # Now advance match clock to Shift 2 (100.0s remaining -> Blue Hub is ACTIVE!)
        # and verify all 3 balls fire with RPM drop and recovery between shots.
        saw_inter_shot_rpm_recovery_pause = False
        for _ in range(150):  # up to 3.0s of active shooting for 3 balls
            _set_sim_alliance_and_time(
                wpilib.DriverStation.Alliance.kBlue,
                match_time=100.0,
                game_data="B",
                autonomous=False,
                enabled=True,
            )
            wpilib.simulation.stepTiming(0.02)
            if 0 < fuel.shots_fired < 3 and not fuel.is_shooter_sustained_ready():
                saw_inter_shot_rpm_recovery_pause = True
                assert math.isclose(fuel.indexer.get(), 0.0, abs_tol=1e-6)
            if cycle_cmd.cycles_completed >= 1:
                break

        assert saw_inter_shot_rpm_recovery_pause is True
        assert fuel.shots_fired == 3
        assert fuel.estimated_balls == 0
        assert cycle_cmd.cycles_completed >= 1
        assert cycle_cmd.outcome == ActionOutcome.RUNNING
        assert cycle_cmd.isScheduled() is True

        # Verify live Endgame transition also works cleanly
        supervisor.endgame_armed = True
        _set_sim_alliance_and_time(
            wpilib.DriverStation.Alliance.kBlue,
            match_time=25.0,
            game_data="B",
            autonomous=False,
            enabled=True,
        )
        wpilib.simulation.stepTiming(0.02)
        assert cycle_cmd.stage == "NAV_TO_TOWER"
        cycle_cmd.cancel()
        supervisor.endgame_armed = False


def test_removed_sensor_producers_and_lifecycle_telemetry_parity(
    control, robot: MyRobot
) -> None:
    """Removed sensor producers and lifecycle telemetry parity."""
    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        climber = runtime.container.climber_subsystem

        # 1. Establish verified hang, then remove engagement sensor supplier (None)
        climber.clear_hanging_lock()
        climber._sim_angle_deg = ClimbConstants.DEFAULT_L1_CLIMB_ANGLE
        climber.sensor_fault = False
        climber._update_sim_voltage()
        climber.set_engagement_sensor_supplier(lambda: True)
        climber.periodic()
        assert climber.engagement_sensed is True
        assert climber.climb_verified is True
        assert climber.hang_latched is True

        # Remove supplier -> must invalidate live engagement_sensed & climb_verified while keeping hang_latched!
        climber.set_engagement_sensor_supplier(None)
        assert climber.engagement_sensed is None
        assert climber.climb_verified is False
        assert climber.hang_latched is True
        assert climber.is_hanging is True
        climber.periodic()
        assert climber.engagement_sensed is None
        assert climber.climb_verified is False
        assert climber.hang_latched is True

        # Supplier raising an exception must also invalidate live state while keeping hang_latched
        def _bad_supplier() -> bool:
            raise RuntimeError("GPIO read failure")

        climber.set_engagement_sensor_supplier(_bad_supplier)
        climber.periodic()
        assert climber.engagement_sensed is None
        assert climber.climb_verified is False
        assert climber.hang_latched is True
        climber.clear_hanging_lock()

        # 2. Test mode lifecycle parity
        assert (
            runtime.handle_action({"action": "init_session", "session_id": "tel_sess"})[
                "ok"
            ]
            is True
        )
        before_test_count = robot.test_periodic_count
        res_mode = runtime.handle_action(
            {"action": "set_mode", "mode": "test", "session_id": "tel_sess"}
        )
        assert res_mode["ok"] is True
        runtime.step_20ms()
        state = runtime.get_state_dict()
        assert state["sim_mode"] == "test"
        assert state["lifecycle"]["test_periodic_count"] == before_test_count + 1

        # Switch back to teleop and verify both latency metrics are measured and published
        runtime.handle_action(
            {"action": "set_mode", "mode": "teleop", "session_id": "tel_sess"}
        )
        runtime.handle_action(
            {"action": "drive", "fwd": 0.5, "turn": 0.0, "seq": 1, "session_id": "tel_sess"}
        )
        runtime.step_20ms()
        st2 = runtime.get_state_dict()
        assert "detection_to_output_latency_ms" in st2["supervisor"]
        assert "input_receipt_to_output_latency_ms" in st2["supervisor"]
        assert st2["supervisor"]["input_receipt_to_output_latency_ms"] >= 0.0


def test_standard_robotpy_runner_exception_containment(
    control, robot: MyRobot
) -> None:
    """Standard robotpy runner exception containment."""
    with control.run_robot():
        _set_sim_alliance_and_time(
            wpilib.DriverStation.Alliance.kBlue,
            match_time=135.0,
            autonomous=False,
            enabled=True,
        )
        wpilib.simulation.stepTiming(0.02)

        drive = robot.container.drive_subsystem
        fuel = robot.container.fuel_subsystem
        climber = robot.container.climber_subsystem
        supervisor = robot.container.supervisor
        scheduler = commands2.CommandScheduler.getInstance()

        # Verify exactly 1 physics update per 20 ms tick on normal runner path
        d_before = drive.sim_step_count
        f_before = fuel.sim_step_count
        c_before = climber.sim_step_count
        wpilib.simulation.stepTiming(0.02)
        assert drive.sim_step_count == d_before + 1
        assert fuel.sim_step_count == f_before + 1
        assert climber.sim_step_count == c_before + 1

        class StandardRunnerThrowingCommand(commands2.Command):
            def __init__(self) -> None:
                super().__init__()
                self.addRequirements(drive)
                self.exec_count = 0
                self.should_throw = True

            def execute(self) -> None:
                self.exec_count += 1
                drive.drive(0.7, 0.0)
                if self.should_throw:
                    self.should_throw = False
                    raise RuntimeError("Standard runner command execute() crash")

            def isFinished(self) -> bool:
                return False

            def end(self, interrupted: bool) -> None:
                drive.stop()

        bad_cmd = StandardRunnerThrowingCommand()
        supervisor.start_assisted_command("Standard Runner Throw", bad_cmd)
        assert bad_cmd.isScheduled() is True

        # Step through the standard RobotPy/pyfrc runner!
        wpilib.simulation.stepTiming(0.02)

        assert bad_cmd.exec_count == 1
        assert robot.loop_fault_latched is True
        assert supervisor.loop_fault_latched is True
        assert supervisor.motion_inhibited is True
        assert getattr(scheduler, "_inRunLoop", False) is False
        assert bad_cmd.isScheduled() is False
        assert drive.last_applied_fwd == 0.0
        assert drive.left_leader.get() == 0.0
        assert fuel.left_launcher.get() == 0.0
        assert climber.last_set_power == 0.0

        # Explicitly recover to manual control and step multiple ticks via standard runner
        robot.container.request_resume_manual()
        robot.loop_fault_latched = False
        assert supervisor.motion_inhibited is False
        assert bad_cmd.isScheduled() is False

        for _ in range(5):
            wpilib.simulation.stepTiming(0.02)
            assert bad_cmd.exec_count == 1
            assert getattr(scheduler, "_inRunLoop", False) is False
            assert math.isclose(drive.last_applied_fwd, 0.0, abs_tol=1e-6)
            assert math.isclose(drive.left_leader.get(), 0.0, abs_tol=1e-6)


def test_session_ownership_required_for_all_motion_enabling_actions(
    control, robot: MyRobot
) -> None:
    """Session ownership required for all motion enabling actions."""
    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        supervisor = runtime.container.supervisor

        # Page A initializes, then Page B initializes (retiring Page A)
        assert runtime.handle_action(
            {"action": "init_session", "session_id": "page_A"}
        )["ok"] is True
        assert runtime.handle_action(
            {"action": "init_session", "session_id": "page_B"}
        )["ok"] is True

        # Inhibit motion via Stop
        assert runtime.handle_action(
            {"action": "stop", "session_id": "page_B"}
        )["ok"] is True
        assert supervisor.motion_inhibited is True

        # Retired Page A attempts every motion-enabling / state-mutating action -> ALL must be rejected!
        retired_actions = [
            {"action": "manual_drive", "session_id": "page_A"},
            {"action": "collect", "session_id": "page_A"},
            {"action": "aim_shoot", "session_id": "page_A"},
            {"action": "start_cycle", "session_id": "page_A"},
            {"action": "toggle_endgame_arm", "session_id": "page_A"},
            {"action": "set_mode", "mode": "teleop", "session_id": "page_A"},
            {"action": "set_mode", "mode": "auto", "session_id": "page_A"},
            {"action": "set_mode", "mode": "test", "session_id": "page_A"},
            {"action": "reset_scenario", "session_id": "page_A"},
            {"action": "drive", "fwd": 0.5, "turn": 0.0, "seq": 2, "session_id": "page_A"},
            {
                "action": "hold_mechanism",
                "mechanism": "intake",
                "active": True,
                "seq": 2,
                "session_id": "page_A",
            },
            {"action": "release_all", "seq": 3, "session_id": "page_A"},
            {"action": "cancel", "session_id": "page_A"},
        ]
        for pkt in retired_actions:
            res = runtime.handle_action(pkt)
            assert res["ok"] is False, f"Expected rejection for {pkt}"
            assert res["error"] == "superseded_session"
            assert supervisor.motion_inhibited is True
            assert supervisor._active_command is None

        # Unseen session page_C sending seq=1 without init_session -> MUST be rejected!
        unseen_actions = [
            {"action": "drive", "fwd": 0.6, "turn": 0.0, "seq": 1, "session_id": "page_C"},
            {
                "action": "hold_mechanism",
                "mechanism": "climb_up",
                "active": True,
                "seq": 1,
                "session_id": "page_C",
            },
            {"action": "manual_drive", "session_id": "page_C"},
            {"action": "start_cycle", "session_id": "page_C"},
        ]
        for pkt in unseen_actions:
            res = runtime.handle_action(pkt)
            assert res["ok"] is False, f"Expected rejection for unseen session {pkt}"
            assert res["error"] in ("unregistered_session", "uninitialized_session")
            assert supervisor.motion_inhibited is True

        # Active Page B can resume manual drive and hold a mechanism
        assert runtime.handle_action(
            {"action": "manual_drive", "session_id": "page_B"}
        )["ok"] is True
        assert supervisor.motion_inhibited is False
        assert runtime.handle_action(
            {"action": "drive", "fwd": 0.5, "turn": 0.0, "seq": 1, "session_id": "page_B"}
        )["ok"] is True
        assert runtime.handle_action(
            {
                "action": "hold_mechanism",
                "mechanism": "intake",
                "active": True,
                "seq": 1,
                "session_id": "page_B",
            }
        )["ok"] is True

        # When Page C explicitly calls init_session, previous Page B drive inputs & holds are cleared!
        assert runtime.handle_action(
            {"action": "init_session", "session_id": "page_C"}
        )["ok"] is True
        assert runtime.container.get_raw_driver_forward() == 0.0
        assert runtime.container.is_mechanism_held("intake") is False

        # Permissive safety actions (stop, set_mode: disabled) remain accepted from any session
        assert runtime.handle_action(
            {"action": "stop", "session_id": "page_A"}
        )["ok"] is True
        assert supervisor.motion_inhibited is True
        assert runtime.handle_action(
            {"action": "set_mode", "mode": "disabled", "session_id": "page_A"}
        )["ok"] is True
        runtime.handle_action({"action": "set_mode", "mode": "teleop", "session_id": "page_C"})
        runtime.handle_action({"action": "manual_drive", "session_id": "page_C"})


def test_per_control_sequence_ordering_preserves_releases(
    control, robot: MyRobot
) -> None:
    """Per control sequence ordering preserves releases."""
    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        fuel = runtime.container.fuel_subsystem

        assert runtime.handle_action(
            {"action": "init_session", "session_id": "s1"}
        )["ok"] is True

        # 1. Press Intake with seq=1
        r_hold = runtime.handle_action(
            {
                "action": "hold_mechanism",
                "mechanism": "intake",
                "active": True,
                "seq": 1,
                "session_id": "s1",
            }
        )
        assert r_hold["ok"] is True
        runtime.step_20ms()
        assert runtime._intake_cmd.isScheduled() is True
        assert fuel.left_launcher.get() > 0.0

        # 2. Newer drive heartbeat arrives first with seq=3
        r_drive = runtime.handle_action(
            {"action": "drive", "fwd": 0.4, "turn": 0.0, "seq": 3, "session_id": "s1"}
        )
        assert r_drive["ok"] is True

        # 3. Slightly delayed Intake release arrives with seq=2 -> MUST be accepted!
        r_rel = runtime.handle_action(
            {
                "action": "hold_mechanism",
                "mechanism": "intake",
                "active": False,
                "seq": 2,
                "session_id": "s1",
            }
        )
        assert r_rel["ok"] is True
        runtime.step_20ms()
        assert runtime._intake_cmd.isScheduled() is False
        assert fuel.left_launcher.get() == 0.0

        # 4. Late hold renewal for Intake with seq=2 (or seq=1) arriving after release -> rejected!
        r_late_hold = runtime.handle_action(
            {
                "action": "hold_mechanism",
                "mechanism": "intake",
                "active": True,
                "seq": 2,
                "session_id": "s1",
            }
        )
        assert r_late_hold["ok"] is False
        assert r_late_hold["error"] == "stale_sequence"
        runtime.step_20ms()
        assert runtime._intake_cmd.isScheduled() is False

        # 5. release_all at seq=10 acts as a barrier against older renewals (seq=9) across controls
        assert runtime.handle_action(
            {"action": "release_all", "seq": 10, "session_id": "s1"}
        )["ok"] is True
        assert (
            runtime.handle_action(
                {"action": "drive", "fwd": 0.5, "turn": 0.0, "seq": 9, "session_id": "s1"}
            )["ok"]
            is False
        )
        assert (
            runtime.handle_action(
                {
                    "action": "hold_mechanism",
                    "mechanism": "climb_up",
                    "active": True,
                    "seq": 9,
                    "session_id": "s1",
                }
            )["ok"]
            is False
        )


def test_hopper_event_identity_preserved_across_debounce(
    control, robot: MyRobot
) -> None:
    """Hopper event identity preserved across debounce."""
    with control.run_robot():
        fuel = robot.container.fuel_subsystem
        fuel.stop()

        hopper_count: int | None = 2
        fuel.shots_fired = 0
        fuel.confirmed_shot_count = 0
        fuel.balls_ejected = 0
        fuel.balls_acquired = 0
        fuel.register_hardware_hopper_sensor(lambda: hopper_count, debounce_ticks=2)
        assert fuel.estimated_balls == 2

        # 1. Start launching (4000 RPM + feeder 0.8)
        fuel.set_shooter_rpm(4000.0)
        fuel._sim_left_rpm = 4000.0
        fuel._sim_right_rpm = 4000.0
        fuel.set_feeder_roller(0.8)
        assert fuel._is_launching_feed_active is True

        # Ball #1 leaves hopper (2 -> 1, debounce sample 1)
        hopper_count = 1
        fuel.poll_hopper_sensor()
        assert fuel.shots_fired == 0  # Pending 2nd debounce tick

        # Shot drops shooter RPM and pauses feeder BEFORE sample 2
        fuel.inject_shot_speed_drop()
        fuel.set_feeder_roller(0.0)
        assert fuel._is_launching_feed_active is False

        # Debounce sample 2 observes 1 -> MUST credit shots_fired == 1!
        fuel.poll_hopper_sensor()
        assert fuel.estimated_balls == 1
        assert fuel.shots_fired == 1
        assert fuel.confirmed_shot_count == 1
        assert fuel.balls_ejected == 0

        # Recover RPM and resume feeder for Ball #2 (1 -> 0)
        fuel._sim_left_rpm = 4000.0
        fuel._sim_right_rpm = 4000.0
        fuel.set_feeder_roller(0.8)
        hopper_count = 0
        fuel.poll_hopper_sensor()  # Sample 1
        fuel.inject_shot_speed_drop()
        fuel.set_feeder_roller(0.0)
        fuel.poll_hopper_sensor()  # Sample 2 -> credits 2nd shot!
        assert fuel.estimated_balls == 0
        assert fuel.shots_fired == 2
        assert fuel.confirmed_shot_count == 2
        assert fuel.balls_ejected == 0

        # 2. Eject switching to launch before sample 2 must credit balls_ejected, NOT shots_fired!
        fuel.stop()
        hopper_count = 2
        fuel.poll_hopper_sensor()
        fuel.poll_hopper_sensor()
        assert fuel.estimated_balls == 2
        fuel.shots_fired = 0
        fuel.confirmed_shot_count = 0
        fuel.balls_ejected = 0

        fuel.eject()
        assert fuel._is_ejecting_active is True

        # Sample 1 of decrease (2 -> 1) observed during eject()
        hopper_count = 1
        fuel.poll_hopper_sensor()

        # Before sample 2, control switches to launching!
        fuel.set_shooter_rpm(4000.0)
        fuel.set_feeder_roller(0.8)
        assert fuel._is_launching_feed_active is True

        # Sample 2 of decrease (1) -> must increment balls_ejected, NEVER shots_fired!
        fuel.poll_hopper_sensor()
        assert fuel.estimated_balls == 1
        assert fuel.balls_ejected == 1
        assert fuel.shots_fired == 0
        assert fuel.confirmed_shot_count == 0

        fuel.stop()
        fuel.register_hardware_hopper_sensor(None)


def test_browser_session_validation_on_tune_and_sessionless_requests(
    control, robot: MyRobot
) -> None:
    """Browser session validation on tune and sessionless requests."""
    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        drive = runtime.container.drive_subsystem
        fuel = runtime.container.fuel_subsystem
        supervisor = runtime.container.supervisor

        orig_rpm = FuelConstants.LAUNCHING_LAUNCHER_RPM
        orig_speed = drive.speed_multiplier
        try:
            # 1. BEFORE any session registers, sessionless or uninitialized requests MUST be rejected!
            pre_init_requests = [
                {"action": "tune", "max_speed_pct": 50, "target_rpm": 3200},
                {"action": "drive", "fwd": 0.6, "turn": 0.0, "seq": 1},
                {"action": "manual_drive"},
                {"action": "set_alliance", "alliance": "red"},
                {"action": "toggle_fault", "fault": "camera_lost"},
                {"action": "start_cycle"},
                {"action": "set_mode", "mode": "teleop"},
                {
                    "action": "tune",
                    "max_speed_pct": 50,
                    "session_id": "unregistered_page",
                },
            ]
            for req in pre_init_requests:
                res = runtime.handle_action(req)
                assert res["ok"] is False, f"Expected pre-init rejection for {req}"
                assert res["error"] == "unregistered_session"
                assert math.isclose(drive.speed_multiplier, orig_speed)
                assert math.isclose(FuelConstants.LAUNCHING_LAUNCHER_RPM, orig_rpm)
                assert runtime.container.camera_subsystem.camera_lost_fault is False

            # Stop and Disable remain available even before any session registers
            assert runtime.handle_action({"action": "stop"})["ok"] is True
            assert supervisor.motion_inhibited is True
            assert (
                runtime.handle_action({"action": "set_mode", "mode": "disabled"})["ok"]
                is True
            )

            # 2. Page A registers, then Page B takes ownership from Page A
            assert (
                runtime.handle_action(
                    {"action": "init_session", "session_id": "page_A"}
                )["ok"]
                is True
            )
            assert (
                runtime.handle_action(
                    {"action": "init_session", "session_id": "page_B"}
                )["ok"]
                is True
            )

            # Page B resumes teleop/manual drive, sets speed multiplier to 25% & target_rpm to 3500
            assert (
                runtime.handle_action(
                    {"action": "set_mode", "mode": "teleop", "session_id": "page_B"}
                )["ok"]
                is True
            )
            assert (
                runtime.handle_action(
                    {"action": "manual_drive", "session_id": "page_B"}
                )["ok"]
                is True
            )
            assert (
                runtime.handle_action(
                    {
                        "action": "tune",
                        "max_speed_pct": 25,
                        "target_rpm": 3500,
                        "session_id": "page_B",
                    }
                )["ok"]
                is True
            )
            assert math.isclose(drive.speed_multiplier, 0.25)
            assert math.isclose(FuelConstants.LAUNCHING_LAUNCHER_RPM, 3500.0)

            # Page B drives forward at 0.8 -> scaled by 0.25 multiplier
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()
            assert (
                runtime.handle_action(
                    {
                        "action": "drive",
                        "fwd": 0.8,
                        "turn": 0.0,
                        "seq": 1,
                        "session_id": "page_B",
                    }
                )["ok"]
                is True
            )
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()
            page_b_fwd_output = drive.last_applied_fwd
            assert 0.0 < page_b_fwd_output <= 0.25

            # 3. Delayed Page A tuning request attempts to set speed to 100% and RPM to 4800 -> REJECTED!
            r_stale_tune = runtime.handle_action(
                {
                    "action": "tune",
                    "max_speed_pct": 100,
                    "target_rpm": 4800,
                    "session_id": "page_A",
                }
            )
            assert r_stale_tune["ok"] is False
            assert r_stale_tune["error"] == "superseded_session"
            assert math.isclose(drive.speed_multiplier, 0.25)
            assert math.isclose(FuelConstants.LAUNCHING_LAUNCHER_RPM, 3500.0)

            # Delayed Page A set_alliance and toggle_fault requests are also rejected
            assert (
                runtime.handle_action(
                    {"action": "set_alliance", "alliance": "red", "session_id": "page_A"}
                )["ok"]
                is False
            )
            assert (
                runtime.handle_action(
                    {
                        "action": "toggle_fault",
                        "fault": "shooter_weak",
                        "session_id": "page_A",
                    }
                )["ok"]
                is False
            )
            assert fuel.shooter_weak_fault is False

            # Sessionless request while Page B is active is also rejected
            assert (
                runtime.handle_action({"action": "tune", "max_speed_pct": 100})["ok"]
                is False
            )
            assert math.isclose(drive.speed_multiplier, 0.25)

            # Renew Page B drive and verify live actuator command still uses Page B's 25% multiplier
            runtime.handle_action(
                {
                    "action": "drive",
                    "fwd": 0.8,
                    "turn": 0.0,
                    "seq": 2,
                    "session_id": "page_B",
                }
            )
            runtime.step_20ms()
            assert drive.last_applied_fwd <= 0.25
        finally:
            FuelConstants.LAUNCHING_LAUNCHER_RPM = orig_rpm
            wpilib.SmartDashboard.putNumber("Launching launcher RPM", orig_rpm)
            drive.speed_multiplier = orig_speed
            runtime.container.clear_virtual_drive_input()


def test_bounded_launch_attribution_after_inactive_hub_wait(
    control, robot: MyRobot
) -> None:
    """Bounded launch attribution after inactive hub wait."""
    with control.run_robot():
        _set_sim_alliance_and_time(
            wpilib.DriverStation.Alliance.kBlue,
            match_time=120.0,
            game_data="B",
            autonomous=False,
            enabled=True,
        )
        wpilib.simulation.stepTiming(0.02)

        fuel = robot.container.fuel_subsystem
        fuel.stop()

        hopper_count: int | None = 2
        fuel.shots_fired = 0
        fuel.confirmed_shot_count = 0
        fuel.balls_ejected = 0
        fuel.balls_acquired = 0
        fuel.register_hardware_hopper_sensor(lambda: hopper_count, debounce_ticks=2)
        assert fuel.estimated_balls == 2

        # 1. Begin a valid launch (target 4000 RPM, feeder 0.8)
        fuel.set_shooter_rpm(4000.0)
        fuel._sim_left_rpm = 4000.0
        fuel._sim_right_rpm = 4000.0
        fuel.set_feeder_roller(0.8)
        assert fuel._is_launching_feed_active is True

        # 2. Enter inactive-Hub wait with feeder output zero while _target_rpm remains 4000
        fuel.set_feeder_roller(0.0)
        assert fuel._is_launching_feed_active is False
        assert fuel._target_rpm == 4000.0

        # Wait 6 simulated seconds (300 ticks of 20 ms) while holding 4000 RPM target & 0.0 feeder
        for _ in range(300):
            fuel.set_shooter_rpm(4000.0)
            fuel.set_feeder_roller(0.0)
            fuel.simulationPeriodic()
            fuel.periodic()
        assert fuel._target_rpm == 4000.0
        assert fuel._is_launching_feed_active is False

        # 3. A NEW debounced inventory decrease from 2 to 1 occurs after the 6s wait
        hopper_count = 1
        fuel.poll_hopper_sensor()
        fuel.poll_hopper_sensor()

        # Inventory updates to 1, but it MUST NOT be credited as a shot!
        assert fuel.estimated_balls == 1
        assert fuel.shots_fired == 0
        assert fuel.confirmed_shot_count == 0
        assert fuel.balls_ejected == 0

        # 4. Now resume active launching feed and verify a real shot decrease (1 -> 0)
        # across an RPM-recovery feeder pause IS credited as a shot.
        fuel.set_feeder_roller(0.8)
        hopper_count = 0
        fuel.poll_hopper_sensor()  # Sample 1 latched during active launch
        fuel.inject_shot_speed_drop()
        fuel.set_feeder_roller(0.0)  # Feeder pauses for RPM recovery before Sample 2
        fuel.poll_hopper_sensor()  # Sample 2 confirms the latched LAUNCH
        assert fuel.estimated_balls == 0
        assert fuel.shots_fired == 1
        assert fuel.confirmed_shot_count == 1

        fuel.stop()
        fuel.register_hardware_hopper_sensor(None)


def test_default_do_nothing_autonomous(
    control, robot: MyRobot
) -> None:
    """Default do nothing autonomous."""
    from commands.auto_routines import DoNothingAutoCommand, FullAutoRoutineCommand
    from wpilib.simulation import XboxControllerSim

    with control.run_robot():
        container = robot.container
        drive = container.drive_subsystem
        fuel = container.fuel_subsystem
        climber = container.climber_subsystem
        supervisor = container.supervisor
        driver_sim = XboxControllerSim(0)
        operator_sim = XboxControllerSim(1)

        def _reset_controllers() -> None:
            driver_sim.setLeftY(0.0)
            driver_sim.setLeftX(0.0)
            driver_sim.setRightY(0.0)
            driver_sim.setRightX(0.0)
            driver_sim.setLeftTriggerAxis(0.0)
            driver_sim.setRightTriggerAxis(0.0)
            driver_sim.setAButton(False)
            driver_sim.setBButton(False)
            driver_sim.setXButton(False)
            driver_sim.setYButton(False)
            driver_sim.setLeftBumperButton(False)
            driver_sim.setRightBumperButton(False)
            driver_sim.setBackButton(False)
            driver_sim.setStartButton(False)
            driver_sim.setPOV(-1)

            operator_sim.setLeftY(0.0)
            operator_sim.setLeftX(0.0)
            operator_sim.setRightY(0.0)
            operator_sim.setRightX(0.0)
            operator_sim.setLeftTriggerAxis(0.0)
            operator_sim.setRightTriggerAxis(0.0)
            operator_sim.setAButton(False)
            operator_sim.setBButton(False)
            operator_sim.setXButton(False)
            operator_sim.setYButton(False)
            operator_sim.setPOV(-1)
            DriverStationSim.notifyNewData()

        try:
            _reset_controllers()

            # 1. Default autonomous command must be DoNothingAutoCommand
            default_auto = container.get_autonomous_command()
            assert isinstance(default_auto, DoNothingAutoCommand)
            # Full Auto remains available as a deliberate selection
            assert isinstance(
                container.auto_routines.full_auto(), FullAutoRoutineCommand
            )

            # 2. Hold driver forward stick at 0.8 (Xbox LeftY = -0.8) and turn at 0.5 (RightX = -0.5)
            # while enabling default Autonomous for 25 x 20 ms ticks (0.50 s)
            driver_sim.setLeftY(-0.8)
            driver_sim.setRightX(-0.5)
            DriverStationSim.notifyNewData()

            _set_sim_alliance_and_time(
                wpilib.DriverStation.Alliance.kBlue,
                match_time=20.0,
                autonomous=True,
                enabled=True,
            )
            for _ in range(25):
                wpilib.simulation.stepTiming(0.02)
                assert isinstance(robot.autonomous_command, DoNothingAutoCommand)
                assert robot.autonomous_command.isScheduled() is True
                assert supervisor.owner == ControlOwner.AUTONOMOUS_CYCLE
                assert math.isclose(drive.last_applied_fwd, 0.0, abs_tol=1e-6)
                assert math.isclose(drive.last_applied_rot, 0.0, abs_tol=1e-6)
                assert math.isclose(drive.left_leader.get(), 0.0, abs_tol=1e-6)
                assert math.isclose(drive.right_leader.get(), 0.0, abs_tol=1e-6)
                assert math.isclose(fuel.left_launcher.get(), 0.0, abs_tol=1e-6)
                assert math.isclose(fuel.right_launcher.get(), 0.0, abs_tol=1e-6)
                assert math.isclose(fuel.indexer.get(), 0.0, abs_tol=1e-6)
                assert math.isclose(fuel._target_rpm, 0.0, abs_tol=1e-6)
                assert math.isclose(climber.last_set_power, 0.0, abs_tol=1e-6)

            # 3. While still in default Autonomous, press operator intake trigger (leftTrigger = 1.0),
            # shoot trigger (rightTrigger = 1.0), eject button (X), and climb up/down (POV 0 and 180)
            def _press_intake() -> None:
                operator_sim.setLeftTriggerAxis(1.0)

            def _press_shoot() -> None:
                operator_sim.setLeftTriggerAxis(0.0)
                operator_sim.setRightTriggerAxis(1.0)

            def _press_eject() -> None:
                operator_sim.setRightTriggerAxis(0.0)
                operator_sim.setXButton(True)

            def _press_climb_up() -> None:
                operator_sim.setXButton(False)
                operator_sim.setPOV(0)

            def _press_climb_down() -> None:
                operator_sim.setPOV(180)

            for apply_op_input in (
                _press_intake,
                _press_shoot,
                _press_eject,
                _press_climb_up,
                _press_climb_down,
            ):
                apply_op_input()
                DriverStationSim.notifyNewData()
                for _ in range(5):
                    wpilib.simulation.stepTiming(0.02)
                    assert isinstance(robot.autonomous_command, DoNothingAutoCommand)
                    assert robot.autonomous_command.isScheduled() is True
                    assert math.isclose(drive.last_applied_fwd, 0.0, abs_tol=1e-6)
                    assert math.isclose(drive.last_applied_rot, 0.0, abs_tol=1e-6)
                    assert math.isclose(drive.left_leader.get(), 0.0, abs_tol=1e-6)
                    assert math.isclose(drive.right_leader.get(), 0.0, abs_tol=1e-6)
                    assert math.isclose(fuel.left_launcher.get(), 0.0, abs_tol=1e-6)
                    assert math.isclose(fuel.right_launcher.get(), 0.0, abs_tol=1e-6)
                    assert math.isclose(fuel.indexer.get(), 0.0, abs_tol=1e-6)
                    assert math.isclose(fuel._target_rpm, 0.0, abs_tol=1e-6)
                    assert math.isclose(climber.last_set_power, 0.0, abs_tol=1e-6)

            # Release operator controls while keeping driver stick held at 0.8 forward
            operator_sim.setPOV(-1)
            DriverStationSim.notifyNewData()

            # 4. Transition to Disabled -> cancels DoNothingAutoCommand and stops robot
            _set_sim_alliance_and_time(
                wpilib.DriverStation.Alliance.kBlue,
                match_time=0.0,
                autonomous=False,
                enabled=False,
            )
            wpilib.simulation.stepTiming(0.02)
            assert robot.autonomous_command is not None
            assert robot.autonomous_command.isScheduled() is False
            assert supervisor.motion_inhibited is True
            assert math.isclose(drive.last_applied_fwd, 0.0, abs_tol=1e-6)

            # Transition to Teleop with driver forward stick held at 0.8 -> restores Manual control
            driver_sim.setRightX(0.0)
            DriverStationSim.notifyNewData()
            _set_sim_alliance_and_time(
                wpilib.DriverStation.Alliance.kBlue,
                match_time=135.0,
                autonomous=False,
                enabled=True,
            )
            for _ in range(25):
                wpilib.simulation.stepTiming(0.02)
            assert supervisor.owner == ControlOwner.MANUAL
            assert supervisor.motion_inhibited is False
            assert drive.last_applied_fwd > 0.5
            assert drive.left_leader.get() > 0.5

            # 5. Explicitly selecting Full Auto in chooser runs FullAutoRoutineCommand in Autonomous
            _reset_controllers()
            full_auto_cmd = container.auto_routines.full_auto()
            container.auto_chooser.setDefaultOption("Full Auto", full_auto_cmd)
            assert isinstance(container.get_autonomous_command(), FullAutoRoutineCommand)
            _set_sim_alliance_and_time(
                wpilib.DriverStation.Alliance.kBlue,
                match_time=20.0,
                autonomous=True,
                enabled=True,
            )
            wpilib.simulation.stepTiming(0.02)
            assert isinstance(robot.autonomous_command, FullAutoRoutineCommand)
            assert robot.autonomous_command.isScheduled() is True
        finally:
            container.auto_chooser.setDefaultOption(
                "Do Nothing", container.auto_routines.do_nothing()
            )
            _reset_controllers()
            _set_sim_alliance_and_time(
                wpilib.DriverStation.Alliance.kBlue,
                match_time=135.0,
                autonomous=False,
                enabled=False,
            )
            wpilib.simulation.stepTiming(0.02)


def test_full_auto_shoots_and_advances_to_tower(
    control, robot: MyRobot
) -> None:
    """Full auto shoots and advances to tower."""
    from commands.auto_routines import FullAutoRoutineCommand

    with control.run_robot():
        container = robot.container
        fuel = container.fuel_subsystem
        climber = container.climber_subsystem

        try:
            # Transition through Disabled first so autonomousInit() triggers cleanly
            _set_sim_alliance_and_time(
                wpilib.DriverStation.Alliance.kBlue,
                match_time=20.0,
                autonomous=False,
                enabled=False,
            )
            wpilib.simulation.stepTiming(0.02)

            climber.clear_hanging_lock()
            climber.sensor_fault = False
            climber._update_sim_voltage()
            fuel.set_shooter_weak_fault(False)
            fuel.estimated_balls = 3
            fuel.shots_fired = 0
            container.score_blue = 0

            full_auto_cmd = container.auto_routines.full_auto()
            container.auto_chooser.setDefaultOption("Full Auto", full_auto_cmd)

            _set_sim_alliance_and_time(
                wpilib.DriverStation.Alliance.kBlue,
                match_time=20.0,
                autonomous=True,
                enabled=True,
            )

            reached_nav_to_tower = False
            for _ in range(300):  # Up to 6.0 simulated seconds
                wpilib.simulation.stepTiming(0.02)
                assert isinstance(robot.autonomous_command, FullAutoRoutineCommand)
                if robot.autonomous_command.stage == "NAV_TO_TOWER":
                    reached_nav_to_tower = True
                    break

            assert reached_nav_to_tower is True
            assert fuel.shots_fired == 3
            assert fuel.estimated_balls == 0
            assert container.score_blue >= 3
        finally:
            container.auto_chooser.setDefaultOption(
                "Do Nothing", container.auto_routines.do_nothing()
            )
            _set_sim_alliance_and_time(
                wpilib.DriverStation.Alliance.kBlue,
                match_time=135.0,
                autonomous=False,
                enabled=False,
            )
            wpilib.simulation.stepTiming(0.02)


def test_sim_environment_ball_collision_physics_and_autoplay(
    control, robot: MyRobot
) -> None:
    """Sim environment ball collision physics and autoplay."""
    from wpimath.geometry import Pose2d, Rotation2d

    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        container = runtime.container
        drive = container.drive_subsystem
        fuel = container.fuel_subsystem

        assert (
            runtime.handle_action({"action": "init_session", "session_id": "phys_sess"})[
                "ok"
            ]
            is True
        )
        runtime.handle_action(
            {"action": "set_mode", "mode": "teleop", "session_id": "phys_sess"}
        )
        runtime.handle_action({"action": "manual_drive", "session_id": "phys_sess"})

        # 1. Place robot just West of the Blue Hub (x=2.85, y=4.035, facing 0 deg East toward Hub West face at x=3.80)
        drive.reset_pose(Pose2d(2.85, 4.035, Rotation2d.fromDegrees(0.0)))
        before_collisions = drive.collision_count
        for seq in range(1, 45):
            runtime.handle_action(
                {
                    "action": "drive",
                    "fwd": 0.9,
                    "turn": 0.0,
                    "seq": seq,
                    "session_id": "phys_sess",
                }
            )
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()

        true_pose = drive.get_true_sim_pose()
        est_pose = drive.get_pose()
        # Robot half-length is 0.4318m (34 in bumpers); Hub West face is at x = 3.80m -> center X stops at ~3.368m
        assert 3.35 <= true_pose.X() <= 3.385
        assert 3.35 <= est_pose.X() <= 3.385
        assert drive.is_colliding is True
        assert drive.collision_count > before_collisions

        # 2. Place robot in clear lane near West perimeter wall (x=1.00, y=2.00, facing 180 deg West toward wall x=0.00)
        drive.reset_pose(Pose2d(1.00, 2.00, Rotation2d.fromDegrees(180.0)))
        for seq in range(50, 95):
            runtime.handle_action(
                {
                    "action": "drive",
                    "fwd": 0.9,
                    "turn": 0.0,
                    "seq": seq,
                    "session_id": "phys_sess",
                }
            )
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()

        true_pose_wall = drive.get_true_sim_pose()
        est_pose_wall = drive.get_pose()
        # West field wall is at x=0.00m + 0.4318m half-bumper = ~0.432m minimum center X
        assert 0.430 <= true_pose_wall.X() <= 0.448
        assert est_pose_wall.X() >= 0.425
        assert drive.is_colliding is True

        # 3. Bumper-to-ball collision impulse when intake is OFF
        runtime.handle_action(
            {"action": "drive", "fwd": 0.0, "turn": 0.0, "seq": 96, "session_id": "phys_sess"}
        )
        fuel.stop()
        drive.reset_pose(Pose2d(6.00, 2.50, Rotation2d.fromDegrees(0.0)))
        container.sim_balls = [(99, 6.65, 2.50)]
        container._sim_ball_velocities = {99: (0.0, 0.0)}
        balls_before = fuel.estimated_balls

        for seq in range(100, 125):
            runtime.handle_action(
                {
                    "action": "drive",
                    "fwd": 0.85,
                    "turn": 0.0,
                    "seq": seq,
                    "session_id": "phys_sess",
                }
            )
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()

        # Ball #99 must still be on the field (intake was OFF) and pushed East (> 6.80m)
        assert len(container.sim_balls) == 1
        pushed_id, pushed_x, _pushed_y = container.sim_balls[0]
        assert pushed_id == 99
        assert pushed_x > 6.80
        assert fuel.estimated_balls == balls_before

        # 4. Interactive Auto-Play mode launches AutonomousCycleCommand immediately
        runtime.handle_action(
            {"action": "drive", "fwd": 0.0, "turn": 0.0, "seq": 130, "session_id": "phys_sess"}
        )
        container.reset_simulation_scenario()
        runtime.enable_interactive_autoplay()
        assert runtime.interactive_autoplay is True
        assert runtime.selected_auto_routine == "full_auto"
        assert container.supervisor.owner == ControlOwner.AUTONOMOUS_CYCLE
        assert isinstance(container.supervisor._active_command, AutonomousCycleCommand)

        # 5. Switching to Auto (20s) in the 3D simulator visibly drives 1.8m North,
        # shoots preloaded balls, drives to the Tower, climbs to L1, and continues
        # into AutonomousCycleCommand without aborting on Blocked or Pose Fault.
        shots_before_auto = fuel.shots_fired
        runtime.handle_action(
            {"action": "set_mode", "mode": "auto", "session_id": "phys_sess"}
        )
        assert math.isclose(drive.get_true_sim_pose().Y(), 2.25, abs_tol=0.05)
        saw_shoot_stage = False
        saw_climb_stage = False
        saw_continued_cycle = False
        for _ in range(450):
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()
            active_cmd = container.supervisor._active_command
            stg = getattr(active_cmd, "stage", None)
            if stg == "SHOOT":
                saw_shoot_stage = True
            elif stg == "CLIMB_L1":
                saw_climb_stage = True
            elif isinstance(active_cmd, AutonomousCycleCommand):
                saw_continued_cycle = True

        assert saw_shoot_stage is True
        assert saw_climb_stage is True
        assert saw_continued_cycle is True
        assert fuel.shots_fired >= shots_before_auto + 2
        assert drive.is_pose_estimate_healthy() is True
        runtime.handle_action({"action": "cancel", "session_id": "phys_sess"})


def test_full_match_autonomous_efficiency_and_collision_safety(
    control, robot: MyRobot
) -> None:
    """Full match autonomous efficiency and collision safety."""
    from wpimath.geometry import Pose2d, Rotation2d

    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        container = runtime.container
        drive = container.drive_subsystem
        fuel = container.fuel_subsystem
        camera = container.camera_subsystem
        supervisor = container.supervisor

        assert (
            runtime.handle_action(
                {"action": "init_session", "session_id": "full_match_sess"}
            )["ok"]
            is True
        )

        # 1. Dynamic best-angle shooting pose from South-East of Blue Hub
        se_pose = Pose2d(6.85, 2.25, Rotation2d.fromDegrees(-35.0))
        best_shoot = NavGridPlanner.find_best_shooting_pose(
            se_pose,
            -35.0,
            wpilib.DriverStation.Alliance.kBlue,
        )
        # Should pick a nearby East/South-East arc pose (X > 5.0m), not West (2.55m)
        assert best_shoot.X() > 5.0
        assert not NavGridPlanner.does_oriented_bumper_collide(
            best_shoot.X(),
            best_shoot.Y(),
            best_shoot.rotation().degrees(),
            margin_m=DriveConstants.BUMPER_SAFETY_MARGIN_METERS,
        )

        # 2. Flywheel pre-spins during NAV_TO_SHOOT while feeder stays 0.0
        drive.reset_pose(Pose2d(6.85, 2.25, Rotation2d.fromDegrees(0.0)))
        fuel.stop()
        fuel.estimated_balls = 2
        cycle_cmd = AutonomousCycleCommand(
            drive,
            fuel,
            container.climber_subsystem,
            camera,
            supervisor,
        )
        cycle_cmd.initialize()
        assert cycle_cmd.stage == "NAV_TO_SHOOT"
        cycle_cmd.execute()
        assert math.isclose(
            fuel._target_rpm, FuelConstants.LAUNCHING_LAUNCHER_RPM, abs_tol=1.0
        )
        assert math.isclose(fuel.indexer.get(), 0.0, abs_tol=1e-6)
        cycle_cmd.end(True)

        # 3. Proactive bumper lookahead guard during CollectObservedBallCommand
        # Place robot at x=3.20, y=4.035 facing 0 deg East (Blue Hub obstacle starts at x=3.80,
        # so bumper + 0.26m lookahead reaches x=3.20 + 0.45 + 0.26 = 3.91 > 3.80!)
        drive.reset_pose(Pose2d(3.20, 4.035, Rotation2d.fromDegrees(0.0)))
        camera.inject_fuel_observation(
            ObservedFuelTarget(
                track_id=88,
                bearing_deg=0.0,
                distance_m=0.80,
                estimated_field_x=4.00,
                estimated_field_y=4.035,
                confidence=0.95,
                timestamp=wpilib.Timer.getFPGATimestamp(),
            )
        )
        collect_cmd = CollectObservedBallCommand(
            drive, fuel, camera, supervisor, timeout_seconds=2.0
        )
        collect_cmd.initialize()
        collect_cmd.execute()
        assert collect_cmd.isFinished() is True
        assert collect_cmd.outcome == ActionOutcome.BLOCKED
        assert math.isclose(drive.last_applied_fwd, 0.0, abs_tol=1e-6)
        collect_cmd.end(False)

        # 3b. Verify AutonomousCycleCommand puts an obstacle-guarded ball on cooldown
        # and actively rotates in SEARCH_FOR_BALL instead of 50 Hz ping-pong flickering
        # between COLLECT_BALL and SEARCH_FOR_BALL!
        fuel.estimated_balls = 0
        cycle_guard_cmd = AutonomousCycleCommand(
            drive,
            fuel,
            container.climber_subsystem,
            camera,
            supervisor,
        )
        cycle_guard_cmd.initialize()
        assert cycle_guard_cmd.stage == "COLLECT_BALL"
        # First execute triggers BLOCKED on track_id=88 and transitions to SEARCH_FOR_BALL
        cycle_guard_cmd.execute()
        assert cycle_guard_cmd.stage == "SEARCH_FOR_BALL"
        assert 88 in cycle_guard_cmd._blocked_target_cooldowns

        # Even if the blocked ball #88 remains right in front of the camera for the next
        # 25 ticks (0.50s), AutonomousCycleCommand must NOT re-enter COLLECT_BALL on #88
        # and must actively rotate (turn != 0) to scan for another ball!
        stage_transitions = 0
        prev_stage = cycle_guard_cmd.stage
        for _ in range(25):
            wpilib.simulation.stepTiming(0.02)
            camera.inject_fuel_observation(
                ObservedFuelTarget(
                    track_id=88,
                    bearing_deg=0.0,
                    distance_m=0.80,
                    estimated_field_x=4.00,
                    estimated_field_y=4.035,
                    confidence=0.95,
                    timestamp=wpilib.Timer.getFPGATimestamp(),
                )
            )
            cycle_guard_cmd.execute()
            if cycle_guard_cmd.stage != prev_stage:
                stage_transitions += 1
                prev_stage = cycle_guard_cmd.stage
            assert abs(drive.last_applied_rot) > 0.10
        assert stage_transitions == 0
        assert cycle_guard_cmd.stage == "SEARCH_FOR_BALL"
        cycle_guard_cmd.end(True)

        # 4. Full Match Auto ('start_full_match_auto'): 20s Auto -> 140s Teleop -> Endgame
        container.reset_simulation_scenario()
        res = runtime.handle_action(
            {"action": "start_full_match_auto", "session_id": "full_match_sess"}
        )
        assert res["ok"] is True
        assert runtime.interactive_autoplay is True
        assert runtime.sim_mode == "auto"
        assert supervisor.endgame_armed is True

        # Fast-forward auto period to transition boundary (0.04s left) and step across into Teleop
        runtime.sim_period_remaining = 0.04
        for _ in range(5):
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()

        assert runtime.sim_mode == "teleop"
        assert runtime.interactive_autoplay is True
        assert isinstance(supervisor._active_command, AutonomousCycleCommand)

        # Cross into Endgame (25.0s remaining) and step -> must transition to NAV_TO_TOWER
        runtime.sim_period_remaining = 25.0
        for _ in range(3):
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()

        active_cycle = supervisor._active_command
        assert isinstance(active_cycle, AutonomousCycleCommand)
        assert active_cycle.stage == "NAV_TO_TOWER"
        runtime.handle_action({"action": "cancel", "session_id": "full_match_sess"})
        assert runtime.interactive_autoplay is False


def test_continuation_interrupted_by_stop_cancel_fault_and_override(
    control, robot: MyRobot
) -> None:
    """Continuation interrupted by stop cancel fault and override."""
    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        container = runtime.container
        drive = container.drive_subsystem
        fuel = container.fuel_subsystem
        climber = container.climber_subsystem
        supervisor = container.supervisor

        assert runtime.handle_action(
            {"action": "init_session", "session_id": "sess_match_1"}
        )["ok"] is True

        # --- Case 1: Stop after 15 ticks of Full Match Auto ---
        container.reset_simulation_scenario()
        assert runtime.handle_action(
            {"action": "start_full_match_auto", "session_id": "sess_match_1"}
        )["ok"] is True
        for _ in range(15):
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()

        assert runtime.handle_action(
            {"action": "stop", "session_id": "sess_match_1"}
        )["ok"] is True
        assert supervisor.motion_inhibited is True
        assert runtime.interactive_autoplay is False
        assert runtime._auto_continuation_authorized is False
        assert math.isclose(drive.left_leader.get(), 0.0, abs_tol=1e-6)
        assert math.isclose(drive.right_leader.get(), 0.0, abs_tol=1e-6)

        # Step through the entire remaining Auto period (985 ticks) and 25 ticks into Teleop
        for _ in range(1010):
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()
            assert supervisor.motion_inhibited is True
            assert supervisor._active_command is None
            assert math.isclose(drive.left_leader.get(), 0.0, abs_tol=1e-6)
            assert math.isclose(drive.right_leader.get(), 0.0, abs_tol=1e-6)
            assert math.isclose(fuel.left_launcher.get(), 0.0, abs_tol=1e-6)
            assert math.isclose(climber.climber_motor.get(), 0.0, abs_tol=1e-6)
        assert runtime.sim_mode == "teleop"

        # Explicit resume restores manual control
        assert runtime.handle_action(
            {"action": "manual_drive", "session_id": "sess_match_1"}
        )["ok"] is True
        assert supervisor.motion_inhibited is False
        assert supervisor.owner == ControlOwner.MANUAL

        # --- Case 2: Cancel during Full Match Auto ---
        container.reset_simulation_scenario()
        assert runtime.handle_action(
            {"action": "start_full_match_auto", "session_id": "sess_match_1"}
        )["ok"] is True
        for _ in range(15):
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()

        assert runtime.handle_action(
            {"action": "cancel", "session_id": "sess_match_1"}
        )["ok"] is True
        assert runtime.interactive_autoplay is False
        assert runtime._auto_continuation_authorized is False
        assert supervisor._active_command is None

        runtime.sim_period_remaining = 0.06
        for _ in range(10):
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()
            assert supervisor._active_command is None
        assert runtime.sim_mode == "teleop"

        # --- Case 3: Climber-preparation fault during Auto ---
        container.reset_simulation_scenario()
        assert runtime.handle_action(
            {"action": "start_full_match_auto", "session_id": "sess_match_1"}
        )["ok"] is True
        for _ in range(5):
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()

        # Physical/controller and HTTP input during Autonomous remains gated out
        res_auto_drive = runtime.handle_action(
            {"action": "drive", "fwd": 0.8, "turn": 0.0, "seq": 1, "session_id": "sess_match_1"}
        )
        assert res_auto_drive["ok"] is False
        assert res_auto_drive["error"] == "autonomous_mode_active"
        container.set_virtual_drive_input(0.8, 0.0, session_id="sess_match_1")
        wpilib.simulation.stepTiming(0.02)
        runtime.step_20ms()
        assert supervisor.owner != ControlOwner.DRIVER_OVERRIDE
        container.clear_virtual_drive_input()

        # Inject climber sensor fault during NAV_AND_PREP
        climber.sensor_fault = True
        for _ in range(10):
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()

        assert supervisor.owner == ControlOwner.FAULT
        assert supervisor.last_outcome == ActionOutcome.SENSOR_FAULT
        assert supervisor._active_command is None
        assert runtime.interactive_autoplay is False
        assert runtime._auto_continuation_authorized is False

        # Step across Auto-to-Teleop boundary; faulted auto must NOT start a new cycle
        runtime.sim_period_remaining = 0.04
        for _ in range(6):
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()
            assert not isinstance(supervisor._active_command, AutonomousCycleCommand)

        # --- Case 4: Joystick override during first 0.5s of Teleop + stick release ---
        container.reset_simulation_scenario()
        assert runtime.handle_action(
            {"action": "start_full_match_auto", "session_id": "sess_match_1"}
        )["ok"] is True
        runtime.sim_period_remaining = 0.04
        for _ in range(3):
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()

        assert runtime.sim_mode == "teleop"
        assert isinstance(supervisor._active_command, AutonomousCycleCommand)

        # Driver moves stick 0.06s into Teleop (within the first 0.5s)
        assert runtime.handle_action(
            {"action": "drive", "fwd": 0.65, "turn": 0.0, "seq": 2, "session_id": "sess_match_1"}
        )["ok"] is True
        wpilib.simulation.stepTiming(0.02)
        runtime.step_20ms()
        assert supervisor.owner == ControlOwner.DRIVER_OVERRIDE
        assert supervisor._active_command is None
        assert runtime.interactive_autoplay is False
        assert runtime._auto_continuation_authorized is False

        # Driver releases stick back to neutral; ownership must stay DRIVER_OVERRIDE
        assert runtime.handle_action(
            {"action": "drive", "fwd": 0.0, "turn": 0.0, "seq": 3, "session_id": "sess_match_1"}
        )["ok"] is True
        for _ in range(30):
            wpilib.simulation.stepTiming(0.02)
            runtime.step_20ms()
            assert supervisor.owner == ControlOwner.DRIVER_OVERRIDE
            assert supervisor._active_command is None


def test_bumper_clearance_and_rotation_sweep(
    control, robot: MyRobot
) -> None:
    """Bumper clearance and rotation sweep."""
    with control.run_robot():
        _set_sim_alliance_and_time(
            wpilib.DriverStation.Alliance.kBlue,
            match_time=120.0,
            game_data="R",
            autonomous=False,
            enabled=True,
        )
        wpilib.simulation.stepTiming(0.02)

        container = robot.container
        drive = container.drive_subsystem
        supervisor = container.supervisor

        container.reset_simulation_scenario()
        start_pose = Pose2d(3.00, 1.05, Rotation2d.fromDegrees(0.0))
        dest_pose = Pose2d(2.55, 4.035, Rotation2d.fromDegrees(180.0))
        drive.reset_pose(start_pose)
        drive.collision_count = 0

        # Starting oriented bumper is clear, but full swept envelope is not
        assert not NavGridPlanner.does_oriented_bumper_collide(3.00, 1.05, 0.0)
        assert not NavGridPlanner.is_footprint_clear(
            3.00, 1.05, clearance_m=NavGridPlanner.DEFAULT_CLEARANCE_M
        )

        nav_cmd = NavigateToPoseCommand(
            drive,
            supervisor,
            dest_pose,
            task_label="Regression South Rail Turn",
            timeout_seconds=5.0,
        )
        supervisor.start_assisted_command("Regression South Rail Turn", nav_cmd)

        for _ in range(25):
            wpilib.simulation.stepTiming(0.02)
            assert drive.collision_count == 0
            assert math.isclose(drive.last_applied_fwd, 0.0, abs_tol=1e-6)
            assert math.isclose(drive.last_applied_rot, 0.0, abs_tol=1e-6)

        assert nav_cmd.outcome == ActionOutcome.BLOCKED
        assert supervisor.owner == ControlOwner.FAULT
        assert supervisor.last_outcome == ActionOutcome.BLOCKED
        assert drive.collision_count == 0


def test_hardware_mode_never_reads_simulated_balls(
    control, robot: MyRobot, monkeypatch
) -> None:
    """Hardware mode never reads simulated balls."""
    with control.run_robot():
        container = robot.container
        camera = container.camera_subsystem
        drive = container.drive_subsystem
        fuel = container.fuel_subsystem
        climber = container.climber_subsystem
        supervisor = container.supervisor

        container.reset_simulation_scenario()
        assert len(container.sim_balls) > 0

        # Simulate running on physical RoboRIO hardware (isSimulation() -> False)
        monkeypatch.setattr(wpilib.RobotBase, "isSimulation", staticmethod(lambda: False))

        # 1. Attempting to attach simulation suppliers while isSimulation() is False is a no-op
        camera.set_simulation_world_suppliers(
            lambda: Pose2d(), lambda: list(container.sim_balls)
        )
        assert camera._true_balls_supplier is None

        # Even if _true_balls_supplier were previously populated, hardware mode ignores it
        camera._true_balls_supplier = lambda: list(container.sim_balls)
        camera._latest_fuel_target = None
        camera._visible_fuel_targets = []
        camera._observed_ball_memory.clear()

        # 2. Missing hardware producer -> no hint, no canned ball #5 at (7.92, 3.00)
        camera.register_hardware_vision_producers(fuel_producer=None)
        camera.periodic()
        assert camera.get_latest_fuel_target() is None
        assert camera.get_nearest_field_ball_hint(drive.get_pose()) is None

        # 3. Hardware producer returning empty detection list [] -> no hint
        camera.register_hardware_vision_producers(fuel_producer=lambda: [])
        camera.periodic()
        assert camera.get_latest_fuel_target() is None
        assert camera.get_nearest_field_ball_hint(drive.get_pose()) is None

        # 4. SEARCH_FOR_BALL and REPOSITION_FOR_BALL do not steer toward canned sim_balls
        fuel.estimated_balls = 0
        cycle_cmd = AutonomousCycleCommand(drive, fuel, climber, camera, supervisor)
        cycle_cmd.initialize()
        assert cycle_cmd.stage == "SEARCH_FOR_BALL"
        cycle_cmd.execute()
        # Without a hint, SEARCH_FOR_BALL scans at constant SEARCH_TURN_SPEED (+0.36)
        assert math.isclose(
            drive.last_applied_rot, AutonomousCycleCommand.SEARCH_TURN_SPEED, abs_tol=1e-4
        )
        cycle_cmd.end(True)
        camera.register_hardware_vision_producers(fuel_producer=None)


def test_uninterrupted_full_match_auto_blue_and_red(
    control, robot: MyRobot
) -> None:
    """Uninterrupted full match auto blue and red."""
    with control.run_robot():
        runtime = PythonSimRuntime(existing_robot=robot, pause_timing=False)
        container = runtime.container
        drive = container.drive_subsystem
        fuel = container.fuel_subsystem
        climber = container.climber_subsystem
        supervisor = container.supervisor

        assert runtime.handle_action(
            {"action": "init_session", "session_id": "full_match_8000"}
        )["ok"] is True

        for alliance_name in ("Blue", "Red"):
            assert runtime.handle_action(
                {
                    "action": "set_alliance",
                    "alliance": alliance_name,
                    "session_id": "full_match_8000",
                }
            )["ok"] is True
            assert runtime.handle_action(
                {"action": "reset_scenario", "session_id": "full_match_8000"}
            )["ok"] is True
            assert runtime.handle_action(
                {"action": "start_full_match_auto", "session_id": "full_match_8000"}
            )["ok"] is True

            assert runtime.sim_mode == "auto"
            assert math.isclose(runtime.sim_period_remaining, 20.0, abs_tol=1e-6)

            saw_teleop_transition = False
            saw_endgame_tower_nav = False
            saw_endgame_climb = False

            # Step 8,002 ticks (20s Auto = 1,000 ticks + 140s Teleop = 7,000 ticks + 2 ticks)
            for tick in range(8002):
                wpilib.simulation.stepTiming(0.02)
                runtime.step_20ms()

                if runtime.sim_mode == "teleop":
                    saw_teleop_transition = True
                active_cmd = supervisor._active_command
                stage = getattr(active_cmd, "stage", None)
                if runtime.sim_mode == "teleop" and stage == "NAV_TO_TOWER":
                    saw_endgame_tower_nav = True
                if runtime.sim_mode == "teleop" and stage == "CLIMB_L1":
                    saw_endgame_climb = True

                assert drive.collision_count == 0, (
                    f"{alliance_name} collision at tick {tick}, pose={drive.get_pose()}"
                )
                assert supervisor.owner != ControlOwner.FAULT, (
                    f"{alliance_name} faulted at tick {tick}: {supervisor.wait_or_stop_reason}"
                )

            assert saw_teleop_transition is True
            assert saw_endgame_tower_nav is True
            assert saw_endgame_climb is True
            assert fuel.balls_acquired >= 4
            assert fuel.shots_fired >= 6
            if alliance_name == "Blue":
                assert container.score_blue >= 6
            else:
                assert container.score_red >= 6

            # Truthful Endgame climb verification status (no fake hardware hang sensor)
            assert climber.is_hanging is False
            assert "Unverified" in climber.get_verification_status()

            # Match expired -> disabled with zero actuator outputs
            assert runtime.sim_mode == "disabled"
            assert math.isclose(runtime.sim_period_remaining, 0.0, abs_tol=1e-6)
            assert math.isclose(drive.left_leader.get(), 0.0, abs_tol=1e-6)
            assert math.isclose(drive.right_leader.get(), 0.0, abs_tol=1e-6)
            assert math.isclose(fuel.left_launcher.get(), 0.0, abs_tol=1e-6)
            assert math.isclose(fuel.right_launcher.get(), 0.0, abs_tol=1e-6)
            assert math.isclose(fuel.indexer.get(), 0.0, abs_tol=1e-6)
            assert math.isclose(climber.climber_motor.get(), 0.0, abs_tol=1e-6)







