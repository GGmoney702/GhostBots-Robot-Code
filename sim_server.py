#!/usr/bin/env python3
"""Local 50 Hz simulation HTTP server that runs MyRobot and serves the web dashboard."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional
import webbrowser

import commands2
import wpilib
import wpilib.simulation
from wpilib.simulation import DriverStationSim
from wpimath.geometry import Pose2d, Rotation2d

from commands.auto_routines import FullAutoRoutineCommand
from commands.eject import Eject
from commands.intake import Intake
from constants import FieldConstants, FuelConstants
from match_status import MatchStatusPublisher
from robot import MyRobot
from subsystems.control_supervisor import ActionOutcome, ControlOwner


class PythonSimRuntime:
    """
    Executes the real MyRobot + CommandScheduler + simulation world at 50 Hz
    in a thread-safe loop.
    """

    def __init__(
        self,
        existing_robot: Optional[MyRobot] = None,
        pause_timing: bool = True,
    ) -> None:
        self._pause_timing = pause_timing
        if pause_timing:
            wpilib.simulation.pauseTiming()
        DriverStationSim.setAutonomous(False)
        DriverStationSim.setTest(False)
        DriverStationSim.setEnabled(True)
        DriverStationSim.setDsAttached(True)
        DriverStationSim.setAllianceStationId(
            hal_alliance_id(wpilib.DriverStation.Alliance.kBlue)
        )
        DriverStationSim.setGameSpecificMessage("R")
        DriverStationSim.setJoystickPOV(0, 0, -1)
        DriverStationSim.setJoystickPOV(1, 0, -1)
        DriverStationSim.notifyNewData()

        self.lock = threading.Lock()
        if existing_robot is not None:
            self.robot = existing_robot
        else:
            self.robot = MyRobot()
            self.robot.robotInit()
        self.container = self.robot.container

        # Simulated match clock & lifecycle state
        self.sim_mode: str = "teleop"  # "teleop" | "auto" | "endgame" | "disabled"
        self.sim_period_remaining: float = 140.0
        self.force_unavailable_time: bool = False
        self.loop_stalled_fault: bool = False
        self.loop_error: Optional[str] = None
        self.last_step_wall_time: float = time.time()
        self.step_count: int = 0
        self._measured_loop_hz: float = 50.0
        self.interactive_autoplay: bool = False
        self._auto_continuation_authorized: bool = False
        self._auto_post_routine_cycled: bool = False
        self.selected_auto_routine: str = "do_nothing"

        self.robot.teleopInit()

        # Active projectiles for visual trajectory rendering in 3D viewer
        self.recent_shots: List[Dict[str, Any]] = []
        self.container.fuel_subsystem.set_on_ball_launched_callback(
            self._on_ball_launched
        )

        # Share the container's manual hold commands so leases & cancellation are unified
        self._intake_cmd = self.container._intake_hold_cmd
        self._eject_cmd = self.container._eject_hold_cmd
        self._climb_up_cmd = self.container._climb_up_hold_cmd
        self._climb_down_cmd = self.container._climb_down_hold_cmd

    def _on_ball_launched(self) -> None:
        self.container._on_sim_ball_launched()
        pose = self.container.drive_subsystem.get_true_sim_pose()
        is_red = (
            wpilib.DriverStation.getAlliance() == wpilib.DriverStation.Alliance.kRed
        )
        hub = FieldConstants.RED_HUB if is_red else FieldConstants.BLUE_HUB
        self.recent_shots.append(
            {
                "id": int(time.time() * 1000) + len(self.recent_shots),
                "from_x": round(pose.X(), 2),
                "from_y": round(pose.Y(), 2),
                "to_x": round(hub.X(), 2),
                "to_y": round(hub.Y(), 2),
                "timestamp": round(time.time(), 3),
            }
        )
        if len(self.recent_shots) > 8:
            self.recent_shots = self.recent_shots[-8:]

    def enable_interactive_autoplay(self) -> None:
        """
        Enable hands-free autonomous gameplay for the standalone 3D simulator
        (`sim_server.py`) while keeping unit-test defaults untouched.
        """
        with self.lock:
            self.interactive_autoplay = True
            self._auto_continuation_authorized = True
            self._auto_post_routine_cycled = False
            self.selected_auto_routine = "full_auto"
            self.container.auto_chooser.setDefaultOption(
                "Full Auto", self.container.auto_routines.full_auto()
            )
            self.container.supervisor.endgame_armed = True
            self.container.request_autonomous_cycle()

    def is_loop_healthy_unlocked(self) -> bool:
        age_ms = (time.time() - self.last_step_wall_time) * 1000.0
        return (
            not self.loop_stalled_fault
            and self.loop_error is None
            and not self.container.supervisor.loop_fault_latched
            and age_ms <= 250.0
        )

    def step_20ms(self) -> None:
        with self.lock:
            if (
                self.loop_stalled_fault
                or self.loop_error is not None
                or self.container.supervisor.loop_fault_latched
            ):
                # Enforce safe state across ALL mechanisms while faulted or stalled
                self.container.release_all_manual_holds()
                self.container.clear_virtual_drive_input()
                self.container.drive_subsystem.stop()
                self.container.fuel_subsystem.stop()
                self.container.climber_subsystem.stop()
                return

            try:
                dt = 0.02
                if self._pause_timing:
                    wpilib.simulation.stepTimingAsync(dt)

                sup = self.container.supervisor
                was_motion_inhibited = sup.motion_inhibited
                inhibit_reason = sup.wait_or_stop_reason
                pre_transition_outcome = sup.last_outcome
                pre_transition_owner = sup.owner

                if (
                    was_motion_inhibited
                    or sup.loop_fault_latched
                    or pre_transition_owner
                    in (ControlOwner.FAULT, ControlOwner.DRIVER_OVERRIDE)
                    or (
                        sup._active_command is None
                        and pre_transition_outcome
                        in (
                            ActionOutcome.CANCELLED,
                            ActionOutcome.SENSOR_FAULT,
                            ActionOutcome.BLOCKED,
                            ActionOutcome.TIMED_OUT,
                        )
                    )
                ):
                    self.interactive_autoplay = False
                    self._auto_continuation_authorized = False

                auto_transitioned_to_teleop = False
                if (
                    self.sim_mode not in ("disabled", "test")
                    and not self.force_unavailable_time
                ):
                    self.sim_period_remaining = max(0.0, self.sim_period_remaining - dt)
                    if self.sim_period_remaining <= 0.0:
                        if self.sim_mode == "auto":
                            # Normal FRC match transition: Auto (0.0s) -> Teleop (140.0s)
                            self._set_mode_unlocked("teleop")
                            auto_transitioned_to_teleop = True
                            # Preserve Stop (motion_inhibited) across automatic Auto -> Teleop transition!
                            if was_motion_inhibited:
                                self.interactive_autoplay = False
                                self._auto_continuation_authorized = False
                                self.container.request_stop_and_disable(
                                    reason=inhibit_reason
                                )
                        else:
                            # Normal FRC match end: Teleop/Endgame (0.0s) -> Disabled
                            self.interactive_autoplay = False
                            self._auto_continuation_authorized = False
                            self._set_mode_unlocked("disabled")

                raw_time = (
                    -1.0
                    if self.force_unavailable_time
                    else round(self.sim_period_remaining, 2)
                )
                DriverStationSim.setMatchTime(raw_time)
                DriverStationSim.notifyNewData()

                # Execute MyRobot mode-specific periodic + robotPeriodic + CommandScheduler
                if self.sim_mode == "disabled":
                    self.robot.disabledPeriodic()
                elif self.sim_mode == "auto":
                    self.robot.autonomousPeriodic()
                elif self.sim_mode == "test":
                    self.robot.testPeriodic()
                else:
                    self.robot.teleopPeriodic()

                # Run robotPeriodic before the guarded CommandScheduler so any exception
                # immediately latches a fault and prevents scheduled motion commands from advancing
                pre_sched_cmd = sup._active_command
                self.robot.robotPeriodic()
                self.robot.run_scheduler_guarded()
                if self.container.supervisor.loop_fault_latched:
                    self.interactive_autoplay = False
                    self._auto_continuation_authorized = False
                    self.loop_error = (
                        self.container.supervisor.loop_fault_reason
                        or self.robot.last_loop_error
                        or "Control loop fault latched"
                    )
                    self.container.release_all_manual_holds()
                    self.container.clear_virtual_drive_input()
                    self.container.drive_subsystem.stop()
                    self.container.fuel_subsystem.stop()
                    self.container.climber_subsystem.stop()
                    return
                self.robot.simulationPeriodic()

                # Re-verify post-tick supervisor state so Stop, Cancel, driver override,
                # or terminal faults immediately invalidate pending automatic continuation.
                if (
                    sup.motion_inhibited
                    or sup.loop_fault_latched
                    or sup.owner in (ControlOwner.FAULT, ControlOwner.DRIVER_OVERRIDE)
                    or (
                        not auto_transitioned_to_teleop
                        and sup._active_command is None
                        and sup.last_outcome
                        in (
                            ActionOutcome.CANCELLED,
                            ActionOutcome.SENSOR_FAULT,
                            ActionOutcome.BLOCKED,
                            ActionOutcome.TIMED_OUT,
                        )
                    )
                ):
                    self.interactive_autoplay = False
                    self._auto_continuation_authorized = False

                # Automatic continuation in Auto: ONLY permitted once after FullAutoRoutineCommand
                # explicitly finishes with ActionOutcome.SUCCEEDED while still authorized.
                if (
                    self.sim_mode == "auto"
                    and self.selected_auto_routine == "full_auto"
                    and self._auto_continuation_authorized
                    and not self._auto_post_routine_cycled
                    and self.sim_period_remaining > 1.5
                    and not sup.motion_inhibited
                    and not sup.loop_fault_latched
                ):
                    if (
                        isinstance(pre_sched_cmd, FullAutoRoutineCommand)
                        and not pre_sched_cmd.isScheduled()
                        and getattr(pre_sched_cmd, "outcome", None)
                        == ActionOutcome.SUCCEEDED
                        and sup.last_outcome == ActionOutcome.SUCCEEDED
                    ):
                        self._auto_post_routine_cycled = True
                        self.container.climber_subsystem.clear_hanging_lock()
                        self.container.climber_subsystem._sim_angle_deg = (
                            self.container.climber_subsystem.reset_angle
                        )
                        self.container.climber_subsystem._update_sim_voltage()
                        self.container.request_autonomous_cycle()

                # Automatic continuation across Auto -> Teleop transition: ONLY on the exact
                # transition tick while Full Match Auto remains authorized and uninhibited.
                if (
                    auto_transitioned_to_teleop
                    and self.interactive_autoplay
                    and self._auto_continuation_authorized
                    and not was_motion_inhibited
                    and not sup.motion_inhibited
                    and not sup.loop_fault_latched
                    and pre_transition_owner
                    not in (ControlOwner.FAULT, ControlOwner.DRIVER_OVERRIDE)
                    and pre_transition_outcome
                    not in (
                        ActionOutcome.CANCELLED,
                        ActionOutcome.SENSOR_FAULT,
                        ActionOutcome.BLOCKED,
                        ActionOutcome.TIMED_OUT,
                    )
                ):
                    self.container.climber_subsystem.clear_hanging_lock()
                    self.container.climber_subsystem._sim_angle_deg = (
                        self.container.climber_subsystem.reset_angle
                    )
                    self.container.climber_subsystem._update_sim_voltage()
                    self.container.request_autonomous_cycle()

                if self.interactive_autoplay and self._auto_continuation_authorized:
                    # Replenish field Fuel balls when the local zone has been cleared so
                    # hands-free 3D simulation play continues indefinitely without starving.
                    if (
                        self.container.fuel_subsystem.estimated_balls == 0
                        and len(self.container.sim_balls) <= 2
                    ):
                        self.container._spawn_default_sim_balls()
                elif (
                    self.container.supervisor.owner.value == "Autonomous Cycle"
                    and self.container.fuel_subsystem.estimated_balls == 0
                    and len(self.container.sim_balls) == 0
                ):
                    self.container._spawn_default_sim_balls()

                # Update health timestamp ONLY after the tick completes without exception
                now_wall = time.time()
                wall_dt = now_wall - self.last_step_wall_time
                if 0.002 <= wall_dt <= 0.25:
                    inst_hz = 1.0 / wall_dt
                    self._measured_loop_hz = (
                        0.85 * self._measured_loop_hz + 0.15 * min(60.0, inst_hz)
                    )
                self.step_count += 1
                self.last_step_wall_time = now_wall
            except Exception as exc:
                self.loop_error = str(exc)
                self.container.release_all_manual_holds()
                self.container.supervisor.latch_control_loop_fault(str(exc))
                self.container.drive_subsystem.stop()
                self.container.fuel_subsystem.stop()
                self.container.climber_subsystem.stop()

    def _set_mode_unlocked(self, mode: str) -> None:
        self.sim_mode = mode
        if mode == "disabled":
            DriverStationSim.setEnabled(False)
            DriverStationSim.setAutonomous(False)
            DriverStationSim.setTest(False)
            DriverStationSim.notifyNewData()
            self.robot.disabledInit()
            if not self._pause_timing:
                self.robot._suppress_next_ds_init = "disabled"
        elif mode == "auto":
            self._auto_post_routine_cycled = False
            self._auto_continuation_authorized = (
                self.selected_auto_routine == "full_auto"
            )
            self.container.climber_subsystem.clear_hanging_lock()
            self.container.climber_subsystem._sim_angle_deg = (
                self.container.climber_subsystem.reset_angle
            )
            self.container.climber_subsystem._update_sim_voltage()
            if self.container.fuel_subsystem._hardware_ball_count_supplier is None:
                self.container.fuel_subsystem.estimated_balls = max(
                    2, self.container.fuel_subsystem.estimated_balls
                )
                self.container.fuel_subsystem.inventory_known = True
            if self.selected_auto_routine == "full_auto":
                self.container.auto_chooser.setDefaultOption(
                    "Full Auto", self.container.auto_routines.full_auto()
                )
            else:
                self.container.auto_chooser.setDefaultOption(
                    "Do Nothing", self.container.auto_routines.do_nothing()
                )
            self.container.use_offset_auto_start = (
                self.selected_auto_routine == "full_auto"
            )
            DriverStationSim.setTest(False)
            DriverStationSim.setAutonomous(True)
            DriverStationSim.setEnabled(True)
            self.sim_period_remaining = 20.0
            DriverStationSim.setMatchTime(20.0)
            DriverStationSim.notifyNewData()
            self.robot.autonomousInit()
            if not self._pause_timing:
                self.robot._suppress_next_ds_init = "auto"
        elif mode == "test":
            DriverStationSim.setAutonomous(False)
            DriverStationSim.setTest(True)
            DriverStationSim.setEnabled(True)
            self.sim_period_remaining = 0.0
            DriverStationSim.setMatchTime(0.0)
            DriverStationSim.notifyNewData()
            self.robot.testInit()
            if not self._pause_timing:
                self.robot._suppress_next_ds_init = "test"
        elif mode == "endgame":
            if self.interactive_autoplay:
                self.container.climber_subsystem.clear_hanging_lock()
            was_auto = DriverStationSim.getAutonomous()
            DriverStationSim.setTest(False)
            DriverStationSim.setAutonomous(False)
            DriverStationSim.setEnabled(True)
            self.sim_period_remaining = 28.0
            DriverStationSim.setMatchTime(28.0)
            DriverStationSim.notifyNewData()
            if was_auto:
                self.robot.teleopInit()
                if not self._pause_timing:
                    self.robot._suppress_next_ds_init = "teleop"
            else:
                self.container.supervisor.motion_inhibited = False
            self.container.supervisor.endgame_armed = True
        else:
            if self.interactive_autoplay:
                self.container.climber_subsystem.clear_hanging_lock()
            DriverStationSim.setTest(False)
            DriverStationSim.setAutonomous(False)
            DriverStationSim.setEnabled(True)
            self.sim_period_remaining = 140.0
            DriverStationSim.setMatchTime(140.0)
            DriverStationSim.notifyNewData()
            self.robot.teleopInit()
            if not self._pause_timing:
                self.robot._suppress_next_ds_init = "teleop"

    def handle_action(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            action = str(payload.get("action", "")).strip()
            session_id_raw = payload.get("session_id")
            session_id = str(session_id_raw) if session_id_raw is not None else None
            seq_raw = payload.get("seq")
            seq = int(seq_raw) if seq_raw is not None else None

            # 1. Explicit session acquisition
            if action == "init_session":
                ok = self.container.register_client_session(session_id or "")
                if not ok:
                    return {"ok": False, "error": self.container.last_rejection_reason}
                return {"ok": True}

            # 2. Permissive de-energizing safety actions (accepted without session ownership and during faults)
            if action in ("stop_disable", "stop"):
                self.interactive_autoplay = False
                self._auto_continuation_authorized = False
                self.container.release_all_manual_holds()
                self.container.request_stop_and_disable(
                    reason="Stopped & inhibited by operator (Hold Safe)"
                )
                return {"ok": True}

            if action == "set_mode" and str(payload.get("mode", "")).lower() == "disabled":
                self.interactive_autoplay = False
                self._auto_continuation_authorized = False
                self.container.release_all_manual_holds()
                self._set_mode_unlocked("disabled")
                return {"ok": True}

            # 3. Enforce current-session ownership at the browser/HTTP boundary for all other actions
            if not self.container.validate_session_ownership(session_id):
                return {"ok": False, "error": self.container.last_rejection_reason}

            # Allow the current session owner to toggle loop_stall or reset scenario even when loop is faulted
            if action == "toggle_fault" and payload.get("fault") == "loop_stall":
                self.loop_stalled_fault = not self.loop_stalled_fault
                if not self.loop_stalled_fault:
                    self.last_step_wall_time = time.time()
                    self.loop_error = None
                    self.container.supervisor.loop_fault_latched = False
                    self.container.supervisor.loop_fault_reason = None
                else:
                    self.container.release_all_manual_holds()
                    self.container.clear_virtual_drive_input()
                    self.container.drive_subsystem.stop()
                    self.container.fuel_subsystem.stop()
                    self.container.climber_subsystem.stop()
                return {"ok": True}

            if action == "reset_scenario":
                self.loop_stalled_fault = False
                self.loop_error = None
                self.force_unavailable_time = False
                self.last_step_wall_time = time.time()
                self._set_mode_unlocked("teleop")
                self.container.reset_simulation_scenario()
                if self.interactive_autoplay:
                    self.container.supervisor.endgame_armed = True
                    self.container.request_autonomous_cycle()
                return {"ok": True}

            if action == "cancel":
                self.interactive_autoplay = False
                self._auto_continuation_authorized = False
                self.container.release_all_manual_holds()
                self.container.request_cancel()
                return {"ok": True}

            if action == "release_all":
                ok = self.container.handle_sequenced_release_all(
                    session_id=session_id, seq=seq
                )
                self.container.drive_subsystem.stop()
                if not ok:
                    return {"ok": False, "error": self.container.last_rejection_reason}
                return {"ok": True}

            if action == "hold_mechanism" and not bool(payload.get("active", False)):
                mech = str(payload.get("mechanism", ""))
                ok = self.container.set_manual_hold(
                    mech, False, session_id=session_id, seq=seq
                )
                if not ok:
                    return {"ok": False, "error": self.container.last_rejection_reason}
                return {"ok": True}

            if action == "drive":
                fwd = float(payload.get("fwd", 0.0))
                turn = float(payload.get("turn", 0.0))
                is_neutral = abs(fwd) <= 1e-6 and abs(turn) <= 1e-6

                if is_neutral:
                    accepted = self.container.set_virtual_drive_input(
                        0.0,
                        0.0,
                        seq=seq,
                        session_id=session_id,
                        _trusted_internal=False,
                    )
                    if not self.is_loop_healthy_unlocked():
                        self.container.clear_virtual_drive_input()
                        self.container.drive_subsystem.stop()
                        if not accepted:
                            return {
                                "ok": False,
                                "error": self.container.last_rejection_reason,
                            }
                        return {"ok": True}
                    if not accepted:
                        return {
                            "ok": False,
                            "error": self.container.last_rejection_reason,
                        }
                    return {"ok": True}

                if not self.is_loop_healthy_unlocked():
                    self.container.clear_virtual_drive_input()
                    self.container.drive_subsystem.stop()
                    return {"ok": False, "error": "Control loop unhealthy; motion rejected"}

                if self.sim_mode == "auto":
                    return {"ok": False, "error": "autonomous_mode_active"}

                accepted = self.container.set_virtual_drive_input(
                    fwd,
                    turn,
                    seq=seq,
                    session_id=session_id,
                    _trusted_internal=False,
                )
                if not accepted:
                    return {"ok": False, "error": self.container.last_rejection_reason}
                return {"ok": True}

            if self.sim_mode == "auto" and action in (
                "manual_drive",
                "collect",
                "aim_shoot",
            ):
                return {"ok": False, "error": "autonomous_mode_active"}

            # Reject any other motion-initiating requests if the control loop is unhealthy
            if not self.is_loop_healthy_unlocked() and action in (
                "collect",
                "aim_shoot",
                "start_cycle",
                "start_full_match_auto",
                "hold_mechanism",
            ):
                self.container.clear_virtual_drive_input()
                self.container.release_all_manual_holds()
                self.container.drive_subsystem.stop()
                return {"ok": False, "error": "Control loop unhealthy; motion rejected"}

            if action == "manual_drive":
                self.interactive_autoplay = False
                self._auto_continuation_authorized = False
                self.container.request_resume_manual()
                self.loop_error = None
                self.loop_stalled_fault = False
                self.last_step_wall_time = time.time()
            elif action == "collect":
                self.interactive_autoplay = False
                self._auto_continuation_authorized = False
                self.container.request_collect_assist()
            elif action == "aim_shoot":
                self.interactive_autoplay = False
                self._auto_continuation_authorized = False
                self.container.request_aim_and_shoot()
            elif action == "start_cycle":
                self.interactive_autoplay = False
                self._auto_continuation_authorized = False
                self.container.request_autonomous_cycle()
            elif action == "start_full_match_auto":
                self.container.request_resume_manual()
                self.loop_error = None
                self.loop_stalled_fault = False
                self.last_step_wall_time = time.time()
                self.interactive_autoplay = True
                self.selected_auto_routine = "full_auto"
                self._auto_continuation_authorized = True
                self._auto_post_routine_cycled = False
                self.container.auto_chooser.setDefaultOption(
                    "Full Auto", self.container.auto_routines.full_auto()
                )
                self.container.supervisor.endgame_armed = True
                self._set_mode_unlocked("auto")
            elif action == "toggle_endgame_arm":
                self.container.toggle_endgame_arm()
            elif action == "set_auto_routine":
                routine = str(payload.get("routine", "full_auto")).lower()
                if routine in ("full_auto", "full auto"):
                    self.selected_auto_routine = "full_auto"
                    self._auto_continuation_authorized = True
                    self._auto_post_routine_cycled = False
                    self.container.auto_chooser.setDefaultOption(
                        "Full Auto", self.container.auto_routines.full_auto()
                    )
                else:
                    self.selected_auto_routine = "do_nothing"
                    self._auto_continuation_authorized = False
                    self._auto_post_routine_cycled = False
                    self.container.auto_chooser.setDefaultOption(
                        "Do Nothing", self.container.auto_routines.do_nothing()
                    )
                if self.sim_mode == "auto":
                    self.robot.autonomousInit()
            elif action == "toggle_autoplay":
                self.interactive_autoplay = not self.interactive_autoplay
                self._auto_continuation_authorized = self.interactive_autoplay
                if self.interactive_autoplay and self.sim_mode in ("teleop", "endgame"):
                    self.container.supervisor.endgame_armed = True
                    self.container.request_autonomous_cycle()
            elif action == "set_mode":
                mode = str(payload.get("mode", "teleop")).lower()
                if mode == "full_match_auto":
                    self.container.request_resume_manual()
                    self.loop_error = None
                    self.loop_stalled_fault = False
                    self.last_step_wall_time = time.time()
                    self.interactive_autoplay = True
                    self.selected_auto_routine = "full_auto"
                    self._auto_continuation_authorized = True
                    self._auto_post_routine_cycled = False
                    self.container.auto_chooser.setDefaultOption(
                        "Full Auto", self.container.auto_routines.full_auto()
                    )
                    self.container.supervisor.endgame_armed = True
                    self._set_mode_unlocked("auto")
                else:
                    if not bool(payload.get("keep_autoplay", True)):
                        self.interactive_autoplay = False
                        self._auto_continuation_authorized = False
                    self._set_mode_unlocked(mode)
                    if (
                        mode in ("teleop", "endgame")
                        and self.interactive_autoplay
                        and bool(payload.get("keep_autoplay", True))
                    ):
                        self.container.request_autonomous_cycle()
            elif action == "set_alliance":
                alliance_str = str(payload.get("alliance", "blue")).lower()
                alliance = (
                    wpilib.DriverStation.Alliance.kRed
                    if alliance_str == "red"
                    else wpilib.DriverStation.Alliance.kBlue
                )
                DriverStationSim.setAllianceStationId(hal_alliance_id(alliance))
                DriverStationSim.notifyNewData()
            elif action == "toggle_fault":
                fault = str(payload.get("fault", ""))
                if fault == "camera_lost":
                    self.container.camera_subsystem.set_camera_lost_fault(
                        not self.container.camera_subsystem.camera_lost_fault
                    )
                elif fault == "route_blocked":
                    self.container.supervisor.route_blocked_fault = (
                        not self.container.supervisor.route_blocked_fault
                    )
                elif fault == "shooter_weak":
                    self.container.fuel_subsystem.set_shooter_weak_fault(
                        not self.container.fuel_subsystem.shooter_weak_fault
                    )
                elif fault == "climber_sensor":
                    self.container.climber_subsystem.sensor_fault = (
                        not self.container.climber_subsystem.sensor_fault
                    )
                    if self.container.climber_subsystem.sensor_fault:
                        self.container.climber_subsystem.on_sensor_or_engagement_loss()
                    self.container.climber_subsystem._update_sim_voltage()
                elif fault == "unavailable_time":
                    self.force_unavailable_time = not self.force_unavailable_time
            elif action == "hold_mechanism":
                mech = str(payload.get("mechanism", ""))
                active = bool(payload.get("active", False))
                ok = self.container.set_manual_hold(
                    mech, active, session_id=session_id, seq=seq
                )
                if not ok:
                    return {
                        "ok": False,
                        "error": self.container.last_rejection_reason,
                    }
            elif action == "tune":
                if "target_rpm" in payload:
                    rpm = float(payload["target_rpm"])
                    FuelConstants.LAUNCHING_LAUNCHER_RPM = rpm
                    wpilib.SmartDashboard.putNumber("Launching launcher RPM", rpm)
                if "max_speed_pct" in payload:
                    pct = float(payload["max_speed_pct"]) / 100.0
                    self.container.drive_subsystem.speed_multiplier = max(
                        0.1, min(1.0, pct)
                    )
            else:
                return {"ok": False, "error": "unknown_action"}
            return {"ok": True}

    def _get_active_planner_telemetry_unlocked(self) -> Dict[str, Any]:
        """
        Extract read-only planned route waypoints from the currently executing
        NavigateToPoseCommand (if any). Returns an empty waypoints list when no
        navigation route is active.
        """
        candidates: List[Any] = []
        root_cmd = self.container.supervisor._active_command
        if root_cmd is not None:
            candidates.append(root_cmd)
            for attr in (
                "_subcommand",
                "_active_subcommand",
                "_nav_shoot_cmd",
                "_nav_tower_cmd",
                "_nav_cmd",
            ):
                child = getattr(root_cmd, attr, None)
                if child is not None:
                    candidates.append(child)
                    grandchild = getattr(child, "_nav_cmd", None)
                    if grandchild is not None:
                        candidates.append(grandchild)

        for cmd in reversed(candidates):
            wps = getattr(cmd, "_waypoints", None)
            wp_idx = getattr(cmd, "_wp_index", 0)
            target_pose = getattr(cmd, "target_pose", None)
            outcome = getattr(cmd, "outcome", None)
            outcome_val = getattr(outcome, "value", str(outcome))
            if (
                isinstance(wps, list)
                and len(wps) > 0
                and isinstance(wp_idx, int)
                and wp_idx < len(wps)
                and outcome_val == "RUNNING"
                and target_pose is not None
            ):
                rem_wps = [
                    {"x": round(float(wx), 3), "y": round(float(wy), 3)}
                    for wx, wy in wps[wp_idx:]
                ]
                return {
                    "active": True,
                    "task": getattr(cmd, "task_label", "Navigate to Pose"),
                    "waypoints": rem_wps,
                    "target_pose": {
                        "x": round(float(target_pose.X()), 3),
                        "y": round(float(target_pose.Y()), 3),
                        "heading_deg": round(float(target_pose.rotation().degrees()), 1),
                    },
                }
        return {
            "active": False,
            "task": None,
            "waypoints": [],
            "target_pose": None,
        }

    def get_state_dict(self) -> Dict[str, Any]:
        with self.lock:
            now_wall = time.time()
            loop_age_ms = round((now_wall - self.last_step_wall_time) * 1000.0, 1)
            loop_healthy = self.is_loop_healthy_unlocked()

            drive = self.container.drive_subsystem
            fuel = self.container.fuel_subsystem
            climber = self.container.climber_subsystem
            camera = self.container.camera_subsystem
            sup = self.container.supervisor

            est_pose = drive.get_pose()
            true_pose = drive.get_true_sim_pose()
            raw_time = (
                -1.0
                if self.force_unavailable_time
                else round(self.sim_period_remaining, 2)
            )
            alliance = wpilib.DriverStation.getAlliance()
            match_snap = MatchStatusPublisher.compute_snapshot(
                raw_time=raw_time,
                is_enabled=(self.sim_mode != "disabled"),
                is_auto=(self.sim_mode == "auto"),
                is_teleop=(self.sim_mode in ("teleop", "endgame")),
                alliance=alliance,
                game_data="R",
            )

            obs_ball = camera.get_latest_fuel_target()
            if camera.camera_lost_fault:
                what_it_sees = "FAULT: Camera Lost (No AprilTag or Fuel detections)"
            elif obs_ball is not None:
                what_it_sees = (
                    f"Ball #{obs_ball.track_id} at {obs_ball.distance_m:.2f}m, "
                    f"{obs_ball.bearing_deg:+.1f}° ({int(obs_ball.confidence * 100)}% conf)"
                )
            else:
                what_it_sees = "No Fuel ball inside ±36° camera FOV"

            return {
                "connected": True,
                "http_server_time": round(now_wall, 3),
                "last_control_tick_time": round(self.last_step_wall_time, 3),
                "control_loop_age_ms": loop_age_ms,
                "loop_healthy": loop_healthy,
                "loop_error": (
                    "Control Loop Stalled"
                    if self.loop_stalled_fault
                    else self.loop_error
                ),
                "step_count": self.step_count,
                "measured_loop_hz": round(self._measured_loop_hz, 1),
                "sim_mode": self.sim_mode,
                "alliance": (
                    "Red"
                    if alliance == wpilib.DriverStation.Alliance.kRed
                    else "Blue"
                ),
                "active_session_id": self.container._client_session_id,
                "auto_routine": self.selected_auto_routine,
                "interactive_autoplay": self.interactive_autoplay,
                "tuning": {
                    "target_rpm": round(FuelConstants.LAUNCHING_LAUNCHER_RPM, 0),
                    "max_speed_pct": int(round(drive.speed_multiplier * 100)),
                },
                "planner": self._get_active_planner_telemetry_unlocked(),
                "four_questions": {
                    "who_is_driving": (
                        "FAULT - Control Loop Frozen"
                        if not loop_healthy
                        else sup.owner.value
                    ),
                    "what_is_it_doing": sup.current_task,
                    "what_does_it_see": what_it_sees,
                    "why_stopped_or_waiting": (
                        "Control loop stopped advancing; motion inhibited"
                        if not loop_healthy
                        else sup.wait_or_stop_reason
                    ),
                },
                "supervisor": {
                    "owner": sup.owner.value,
                    "task": sup.current_task,
                    "reason": sup.wait_or_stop_reason,
                    "last_outcome": sup.last_outcome.value,
                    "endgame_armed": sup.endgame_armed,
                    "motion_inhibited": sup.motion_inhibited,
                    "loop_fault_latched": sup.loop_fault_latched,
                    "override_count": sup.override_count,
                    "takeover_latency_ms": sup.last_takeover_latency_ms,
                    "cancellation_latency_ms": sup.last_cancellation_latency_ms,
                    "manual_output_latency_ms": sup.last_manual_output_latency_ms,
                    "detection_to_output_latency_ms": sup.last_detection_to_output_latency_ms,
                    "input_receipt_to_output_latency_ms": sup.last_input_receipt_to_output_latency_ms,
                },
                "lifecycle": {
                    "disabled_periodic_count": self.robot.disabled_periodic_count,
                    "auto_periodic_count": self.robot.auto_periodic_count,
                    "teleop_periodic_count": self.robot.teleop_periodic_count,
                    "test_periodic_count": self.robot.test_periodic_count,
                },
                "pose": {
                    "est_x": round(est_pose.X(), 4),
                    "est_y": round(est_pose.Y(), 4),
                    "est_heading_deg": round(drive.get_heading(), 3),
                    "true_x": round(true_pose.X(), 4),
                    "true_y": round(true_pose.Y(), 4),
                    "true_heading_deg": round(true_pose.rotation().degrees(), 3),
                    "speed_mps": round(drive.get_linear_speed_mps(), 3),
                    "angular_vel_dps": round(drive.get_angular_velocity_dps(), 2),
                    "fwd_cmd": round(drive.last_applied_fwd, 3),
                    "is_colliding": drive.is_colliding,
                    "collision_count": drive.collision_count,
                    "hub_align_err_deg": round(drive.get_hub_alignment_error_deg(), 1),
                    "speed_multiplier_pct": int(drive.speed_multiplier * 100),
                    "watchdog_fed": drive.watchdog_fed_last_cycle,
                    "pose_healthy": drive.is_pose_estimate_healthy(),
                },
                "fuel": {
                    "left_rpm": round(fuel.get_left_rpm(), 0),
                    "right_rpm": round(fuel.get_right_rpm(), 0),
                    "target_rpm": round(
                        fuel._target_rpm
                        if fuel._target_rpm > 0
                        else FuelConstants.LAUNCHING_LAUNCHER_RPM,
                        0,
                    ),
                    "sustained_ready": fuel.is_shooter_sustained_ready(),
                    "intake_Roller_pct": round(fuel.left_launcher.get(), 2),
                    "feeder_pct": round(fuel.indexer.get(), 2),
                    "estimated_balls": fuel.estimated_balls,
                    "inventory_known": fuel.inventory_known,
                    "inventory_confidence": fuel.inventory_confidence,
                    "shots_fired": fuel.shots_fired,
                    "balls_acquired": fuel.balls_acquired,
                    "confirmed_pickup_count": fuel.get_confirmed_pickup_count(),
                },
                "climber": {
                    "angle_deg": round(climber.get_angle(), 1),
                    "motor_pct": round(climber.last_set_power, 2),
                    "sensor_healthy": climber.is_sensor_healthy(),
                    "arm_at_target": climber.arm_at_target,
                    "is_hanging": climber.is_hanging,
                    "hang_latched": climber.hang_latched,
                    "climb_verified": climber.climb_verified,
                    "status_text": climber.get_verification_status(),
                },
                "vision": {
                    "camera_lost": camera.camera_lost_fault,
                    "mode": camera.vision_mode,
                    "observed_ball": (
                        {
                            "id": obs_ball.track_id,
                            "distance_m": obs_ball.distance_m,
                            "bearing_deg": obs_ball.bearing_deg,
                            "x": obs_ball.estimated_field_x,
                            "y": obs_ball.estimated_field_y,
                            "confidence": obs_ball.confidence,
                        }
                        if obs_ball is not None
                        else None
                    ),
                },
                "match": {
                    "game_state": match_snap.game_state,
                    "time_valid": match_snap.time_valid,
                    "hub_status": match_snap.hub_status,
                    "is_hub_active": match_snap.is_hub_active,
                    "is_endgame": match_snap.is_endgame,
                    "period_time": match_snap.period_time,
                    "total_remaining": match_snap.total_remaining,
                    "time_until_shift": match_snap.time_until_shift,
                    "shift_progress": match_snap.shift_progress,
                },
                "faults": {
                    "camera_lost": camera.camera_lost_fault,
                    "route_blocked": sup.route_blocked_fault,
                    "shooter_weak": fuel.shooter_weak_fault,
                    "climber_sensor": climber.sensor_fault,
                    "unavailable_time": self.force_unavailable_time,
                    "loop_stall": self.loop_stalled_fault,
                },
                "world": {
                    "balls": [
                        {"id": tid, "x": round(bx, 4), "y": round(by, 4)}
                        for tid, bx, by in self.container.sim_balls
                    ],
                    "score_blue": self.container.score_blue,
                    "score_red": self.container.score_red,
                    "inactive_hub_shots": self.container.inactive_hub_shots,
                    "recent_shots": self.recent_shots,
                },
            }


def hal_alliance_id(alliance: wpilib.DriverStation.Alliance) -> Any:
    import hal

    if alliance == wpilib.DriverStation.Alliance.kRed:
        return hal.AllianceStationID.kRed1
    return hal.AllianceStationID.kBlue1


SIM_RUNTIME: PythonSimRuntime = None  # type: ignore
DASHBOARD_HTML_PATH = Path(__file__).resolve().parent / "sim_dashboard.html"
STATIC_DIR = Path(__file__).resolve().parent / "static"

STATIC_MIME_TYPES: Dict[str, str] = {
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


class SimRequestHandler(BaseHTTPRequestHandler):
    def _send_cors_headers(self, content_type: str = "application/json") -> None:
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")

    def do_OPTIONS(self) -> None:
        self.send_response(200)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0].split("#", 1)[0]
        if clean_path.startswith("/state"):
            data = json.dumps(SIM_RUNTIME.get_state_dict()).encode("utf-8")
            self.send_response(200)
            self._send_cors_headers("application/json")
            self.end_headers()
            self.wfile.write(data)
            return

        if clean_path in ("/", "/index.html", "/sim_dashboard.html"):
            if DASHBOARD_HTML_PATH.exists():
                html_bytes = DASHBOARD_HTML_PATH.read_bytes()
                self.send_response(200)
                self._send_cors_headers("text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html_bytes)
                return

        if clean_path.startswith("/static/"):
            rel_part = clean_path[len("/static/"):]
            try:
                candidate = (STATIC_DIR / rel_part).resolve()
                if (
                    STATIC_DIR.exists()
                    and candidate.is_file()
                    and str(candidate).startswith(str(STATIC_DIR.resolve()))
                ):
                    mime = STATIC_MIME_TYPES.get(
                        candidate.suffix.lower(), "application/octet-stream"
                    )
                    payload_bytes = candidate.read_bytes()
                    self.send_response(200)
                    self._send_cors_headers(mime)
                    self.end_headers()
                    self.wfile.write(payload_bytes)
                    return
            except Exception:
                pass

        self.send_response(404)
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(b'{"error": "Not found"}')

    def do_POST(self) -> None:
        if self.path.startswith("/action"):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                result = SIM_RUNTIME.handle_action(payload)
                self.send_response(200)
                self._send_cors_headers("application/json")
                self.end_headers()
                self.wfile.write(json.dumps(result).encode("utf-8"))
            except Exception as exc:
                self.send_response(400)
                self._send_cors_headers("application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
            return

        self.send_response(404)
        self._send_cors_headers()
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        return


def _is_sim_server_process(pid: int) -> bool:
    """
    Verify that a given PID belongs to a Python process running sim_server.py
    before terminating it, so unrelated applications on 8765/8766 are never killed.
    """
    import subprocess

    if pid <= 0:
        return False
    try:
        cmd_out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}').CommandLine",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.5,
        ).strip().lower()
        if "sim_server.py" in cmd_out and "python" in cmd_out:
            return True
    except Exception:
        pass
    return False


def _free_sim_ports_if_in_use() -> None:
    """
    If a previous verified sim_server.py process is still holding 127.0.0.1:8765 or 8766 open,
    terminate only that verified process cleanly so the newly launched simulator takes effect.
    """
    import os
    import socket
    import subprocess

    in_use = False
    for port in (8765, 8766):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.15)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                in_use = True
                break
    if not in_use:
        return

    my_pid = os.getpid()
    if sys.platform.startswith("win"):
        try:
            out = subprocess.check_output(
                ["netstat", "-ano", "-p", "TCP"], text=True, stderr=subprocess.DEVNULL
            )
            checked_pids: set[int] = set()
            for line in out.splitlines():
                if (
                    "127.0.0.1:8765" in line or "127.0.0.1:8766" in line
                ) and "LISTENING" in line:
                    parts = line.split()
                    pid = int(parts[-1])
                    if pid != my_pid and pid > 0 and pid not in checked_pids:
                        checked_pids.add(pid)
                        if _is_sim_server_process(pid):
                            print(
                                f"  [INFO] Stopping previous sim_server.py instance (PID {pid})..."
                            )
                            subprocess.run(
                                ["taskkill", "/F", "/PID", str(pid)],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                check=False,
                            )
        except Exception:
            pass
    time.sleep(0.25)


def main() -> None:
    global SIM_RUNTIME
    print("GhostBots 10070 - Local Python Robot Sim Server")
    try:
        import phoenix6.unmanaged

        phoenix6.unmanaged.set_phoenix_diagnostics_start_time(-1)
    except Exception:
        pass

    _free_sim_ports_if_in_use()
    SIM_RUNTIME = PythonSimRuntime()
    if "--autoplay" in sys.argv:
        SIM_RUNTIME.enable_interactive_autoplay()

    stop_event = threading.Event()

    def _physics_loop() -> None:
        while not stop_event.is_set():
            t0 = time.perf_counter()
            SIM_RUNTIME.step_20ms()
            elapsed = time.perf_counter() - t0
            sleep_s = max(0.002, 0.02 - elapsed)
            time.sleep(sleep_s)

    sim_thread = threading.Thread(target=_physics_loop, daemon=True)
    sim_thread.start()

    servers: List[ThreadingHTTPServer] = []
    bound_ports: List[int] = []
    for port in (8765, 8766, 8767, 8768):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), SimRequestHandler)
            servers.append(srv)
            bound_ports.append(port)
            if len(bound_ports) >= 2:
                break
        except OSError:
            pass

    if not servers:
        raise RuntimeError("Could not bind to 127.0.0.1:8765 or 127.0.0.1:8766")

    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    primary_port = bound_ports[0]
    url = f"http://127.0.0.1:{primary_port}/"
    print(f"  [OK] MyRobot Lifecycle & 50Hz Physics Loop running.")
    print(f"  [OK] Live 3D Simulator Server listening at: {url} (ports: {bound_ports})")
    print("  [INFO] Press Ctrl+C in this terminal to stop the Python robot.")
    print("=" * 68)

    if "--no-browser" not in sys.argv:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        print("\nStopping GhostBots Python Simulation Server...")
    finally:
        stop_event.set()
        for srv in servers:
            srv.server_close()


if __name__ == "__main__":
    main()
