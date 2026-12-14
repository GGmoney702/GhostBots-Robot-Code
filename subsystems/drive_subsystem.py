"""Differential drive subsystem with odometry, pose estimation, and simulation physics."""

import math
import time
from typing import Callable, Optional

import commands2
from pathplannerlib.auto import AutoBuilder
from pathplannerlib.config import RobotConfig
from pathplannerlib.controller import PPLTVController
from pathplannerlib.logging import PathPlannerLogging
from phoenix6.hardware import Pigeon2
import rev
import wpilib
import wpilib.drive
import wpilib.simulation
from wpimath.controller import ProfiledPIDController, SimpleMotorFeedforwardMeters
from wpimath.estimator import DifferentialDrivePoseEstimator
from wpimath.geometry import Pose2d, Rotation2d
from wpimath.kinematics import ChassisSpeeds, DifferentialDriveWheelSpeeds
from wpimath.system.plant import DCMotor, LinearSystemId
from wpimath.trajectory import TrapezoidProfile

from constants import DriveConstants, FieldConstants
from subsystems.camera_subsystem import CameraSubsystem, VisionUpdate


class DriveSubsystem(commands2.Subsystem):
    SIM_DT = 0.02

    def __init__(
        self,
        vision_supplier: Optional[Callable[[], Optional[VisionUpdate]]] = None,
        is_hanging_supplier: Optional[Callable[[], bool]] = None,
        motion_inhibited_supplier: Optional[Callable[[], bool]] = None,
    ) -> None:
        super().__init__()
        self.vision_supplier = vision_supplier or (lambda: None)
        self.is_hanging_supplier = is_hanging_supplier or (lambda: False)
        self._motion_inhibited_supplier = motion_inhibited_supplier or (lambda: False)
        self.motion_inhibited: bool = False

        # Driver mode flags & actuator telemetry
        self.closed_loop_mode: bool = False
        self.half_speed_mode: bool = False
        self.speed_multiplier: float = 1.0
        self.direction_inverted: bool = False
        self._loop_count: int = 0
        self.watchdog_fed_last_cycle: bool = False
        self.watchdog_feed_count: int = 0
        self.sim_step_count: int = 0
        self.last_applied_fwd: float = 0.0
        self.last_applied_rot: float = 0.0
        self.last_nonzero_drive_perf: Optional[float] = None
        self.pose_estimate_valid: bool = True
        self.rejected_vision_updates: int = 0
        self.is_colliding: bool = False
        self.collision_count: int = 0
        self._sim_left_pos_m: float = 0.0
        self._sim_right_pos_m: float = 0.0

        # Gyro & 2D Field Map
        self.gyro = Pigeon2(DriveConstants.PIGEON2_ID)
        self.gyro_sim_state = self.gyro.sim_state
        self.field = wpilib.Field2d()
        wpilib.SmartDashboard.putData("Field", self.field)

        # Drivetrain SparkMax motor controllers
        self.left_leader = rev.SparkMax(
            DriveConstants.LEFT_LEADER_ID, rev.SparkLowLevel.MotorType.kBrushless
        )
        self.left_follower = rev.SparkMax(
            DriveConstants.LEFT_FOLLOWER_ID, rev.SparkLowLevel.MotorType.kBrushless
        )
        self.right_leader = rev.SparkMax(
            DriveConstants.RIGHT_LEADER_ID, rev.SparkLowLevel.MotorType.kBrushless
        )
        self.right_follower = rev.SparkMax(
            DriveConstants.RIGHT_FOLLOWER_ID, rev.SparkLowLevel.MotorType.kBrushless
        )

        self.left_encoder = self.left_leader.getEncoder()
        self.right_encoder = self.right_leader.getEncoder()

        self.left_pid = self.left_leader.getClosedLoopController()
        self.right_pid = self.right_leader.getClosedLoopController()

        # Configure SparkMaxes
        base_config = rev.SparkMaxConfig()
        base_config.voltageCompensation(12.0)
        base_config.smartCurrentLimit(DriveConstants.DRIVE_MOTOR_CURRENT_LIMIT)
        base_config.encoder.velocityConversionFactor(
            DriveConstants.VELOCITY_CONVERSION_RATIO
        ).positionConversionFactor(DriveConstants.POSITION_CONVERSION_RATIO)

        base_config.closedLoop.pid(
            DriveConstants.KP_DRIVE_VEL,
            DriveConstants.KI_DRIVE_VEL,
            DriveConstants.KD_DRIVE_VEL,
            DriveConstants.VELOCITY_PID_SLOT,
        ).IZone(
            DriveConstants.KIZ_DRIVE_VEL, DriveConstants.VELOCITY_PID_SLOT
        ).outputRange(
            DriveConstants.MIN_OUTPUT_DRIVE,
            DriveConstants.MAX_OUTPUT_DRIVE,
            DriveConstants.VELOCITY_PID_SLOT,
        )

        self.left_leader.configure(
            rev.SparkMaxConfig().apply(base_config),
            rev.ResetMode.kResetSafeParameters,
            rev.PersistMode.kNoPersistParameters,
        )
        self.left_follower.configure(
            rev.SparkMaxConfig().apply(base_config).follow(self.left_leader),
            rev.ResetMode.kResetSafeParameters,
            rev.PersistMode.kNoPersistParameters,
        )
        self.right_leader.configure(
            rev.SparkMaxConfig().apply(base_config).inverted(True),
            rev.ResetMode.kResetSafeParameters,
            rev.PersistMode.kNoPersistParameters,
        )
        self.right_follower.configure(
            rev.SparkMaxConfig().apply(base_config).follow(self.right_leader),
            rev.ResetMode.kResetSafeParameters,
            rev.PersistMode.kNoPersistParameters,
        )

        self.diff_drive = wpilib.drive.DifferentialDrive(
            self.left_leader, self.right_leader
        )

        # Heading PID (continuous [-180, 180] degrees in field coordinates)
        max_deg_per_s = math.degrees(DriveConstants.MAX_ANGULAR_SPEED_RAD_PER_SEC)
        self.heading_pid = ProfiledPIDController(
            0.025,
            0.0,
            0.001,
            TrapezoidProfile.Constraints(max_deg_per_s, max_deg_per_s * 2.0),
        )
        self.heading_pid.enableContinuousInput(-180.0, 180.0)
        self.heading_pid.setTolerance(1.8, 8.0)

        self.feedforward = SimpleMotorFeedforwardMeters(
            DriveConstants.KS_DRIVE_VOLTS,
            DriveConstants.KV_DRIVE_VOLT_SECONDS_PER_METER,
            DriveConstants.KA_DRIVE_VOLT_SECONDS_SQUARED_PER_METER,
        )

        # Simulation setup
        self._left_sim: Optional[rev.SparkMaxSim] = None
        self._right_sim: Optional[rev.SparkMaxSim] = None
        self._drivetrain_sim: Optional[wpilib.simulation.DifferentialDrivetrainSim] = None
        self._left_encoder_sim: Optional[rev.SparkRelativeEncoderSim] = None
        self._right_encoder_sim: Optional[rev.SparkRelativeEncoderSim] = None

        if wpilib.RobotBase.isSimulation():
            self._left_sim = rev.SparkMaxSim(self.left_leader, DCMotor.NEO(2))
            self._right_sim = rev.SparkMaxSim(self.right_leader, DCMotor.NEO(2))
            plant = LinearSystemId.identifyDrivetrainSystem(
                DriveConstants.KV_DRIVE_VOLT_SECONDS_PER_METER,
                DriveConstants.KA_DRIVE_VOLT_SECONDS_SQUARED_PER_METER,
                DriveConstants.KV_DRIVE_ANGULAR,
                DriveConstants.KA_DRIVE_ANGULAR,
            )
            self._drivetrain_sim = wpilib.simulation.DifferentialDrivetrainSim(
                plant,
                DriveConstants.TRACKWIDTH_METERS,
                DCMotor.NEO(2),
                DriveConstants.GEAR_RATIO,
                DriveConstants.WHEEL_RADIUS_METERS,
            )
            self._left_encoder_sim = rev.SparkRelativeEncoderSim(self.left_leader)
            self._right_encoder_sim = rev.SparkRelativeEncoderSim(self.right_leader)

        self.reset_encoders()

        initial_pose = FieldConstants.START_IN_FRONT_OF_BLUE_HUB
        self._true_sim_pose: Pose2d = initial_pose
        self._last_valid_pose: Pose2d = initial_pose
        self._sim_raw_gyro_deg: float = initial_pose.rotation().degrees()
        self.odometry = DifferentialDrivePoseEstimator(
            DriveConstants.DRIVE_KINEMATICS,
            self.get_raw_gyro_rotation2d(),
            self.left_encoder.getPosition(),
            self.right_encoder.getPosition(),
            initial_pose,
        )
        self.reset_pose(initial_pose)

        # Configure PathPlanner AutoBuilder
        try:
            auto_config = RobotConfig.fromGUISettings()
            AutoBuilder.configure(
                self.get_pose,
                self.reset_pose,
                lambda: DriveConstants.DRIVE_KINEMATICS.toChassisSpeeds(
                    DifferentialDriveWheelSpeeds(
                        self.left_encoder.getVelocity(),
                        self.right_encoder.getVelocity(),
                    )
                ),
                lambda speeds, _feedforwards=None: self.set_wheel_velocities(
                    DriveConstants.DRIVE_KINEMATICS.toWheelSpeeds(speeds)
                ),
                PPLTVController(0.02),
                auto_config,
                lambda: wpilib.DriverStation.getAlliance()
                == wpilib.DriverStation.Alliance.kRed,
                self,
            )
            PathPlannerLogging.setLogActivePathCallback(
                lambda poses: self.field.getObject("path").setPoses(poses)
            )
        except Exception as exc:
            wpilib.DataLogManager.log(f"PathPlanner config skipped: {exc}")

        wpilib.SmartDashboard.putBoolean("Closed Loop Mode", self.closed_loop_mode)

    def toggle_drive_mode(self) -> None:
        self.closed_loop_mode = not self.closed_loop_mode
        wpilib.SmartDashboard.putBoolean("Closed Loop Mode", self.closed_loop_mode)

    def toggle_half_speed(self) -> None:
        self.half_speed_mode = not self.half_speed_mode
        wpilib.SmartDashboard.putBoolean("Slow Mode", self.half_speed_mode)

    def set_max_speed(self, percent: float) -> commands2.Command:
        def _set() -> None:
            self.speed_multiplier = max(0.1, min(1.0, percent))
            wpilib.SmartDashboard.putString(
                "Speed Multiplier", f"{int(self.speed_multiplier * 100)}%"
            )

        return self.runOnce(_set)

    def toggle_direction(self) -> None:
        self.direction_inverted = not self.direction_inverted
        wpilib.SmartDashboard.putBoolean("Inverted Direction", self.direction_inverted)

    def set_motion_inhibited_supplier(self, supplier: Callable[[], bool]) -> None:
        self._motion_inhibited_supplier = supplier

    def is_motion_inhibited(self) -> bool:
        return self.motion_inhibited or self._motion_inhibited_supplier()

    def stop(self) -> None:
        self.diff_drive.stopMotor()
        self.left_leader.set(0.0)
        self.right_leader.set(0.0)
        self.last_applied_fwd = 0.0
        self.last_applied_rot = 0.0
        self.watchdog_fed_last_cycle = True

    def drive(self, fwd_speed: float, rot_speed: float) -> None:
        # Unavoidable safety lock: do not spin drivetrain wheels if robot is hanging or motion inhibited
        if (
            self.is_hanging_supplier()
            or self.is_motion_inhibited()
            or not math.isfinite(fwd_speed)
            or not math.isfinite(rot_speed)
        ):
            self.stop()
            return

        if self.half_speed_mode:
            fwd_speed *= 0.5
            rot_speed *= 0.5

        fwd_speed *= self.speed_multiplier
        rot_speed *= self.speed_multiplier

        if self.direction_inverted:
            fwd_speed *= -1.0

        self.last_applied_fwd = fwd_speed
        self.last_applied_rot = rot_speed
        if abs(fwd_speed) > 1e-3 or abs(rot_speed) > 1e-3:
            self.last_nonzero_drive_perf = time.perf_counter()

        wpilib.SmartDashboard.putNumber("Drive/FwdInput", round(fwd_speed, 2))
        wpilib.SmartDashboard.putNumber("Drive/RotInput", round(rot_speed, 2))

        if self.closed_loop_mode:
            self._drive_velocity(fwd_speed, rot_speed)
        else:
            self.diff_drive.arcadeDrive(fwd_speed, rot_speed, False)
            self.watchdog_fed_last_cycle = True
            self.watchdog_feed_count += 1

        on_out = getattr(self, "_on_drive_output_callback", None)
        if on_out is not None:
            on_out()

    def _drive_velocity(self, x_speed: float, z_rotation: float) -> None:
        wheel_speeds = wpilib.drive.DifferentialDrive.arcadeDriveIK(
            x_speed, z_rotation, False
        )
        self.set_wheel_velocities(
            DifferentialDriveWheelSpeeds(
                wheel_speeds.left * DriveConstants.MAX_SPEED_MPS,
                wheel_speeds.right * DriveConstants.MAX_SPEED_MPS,
            )
        )

    def set_wheel_velocities(self, speeds: DifferentialDriveWheelSpeeds) -> None:
        if (
            self.is_hanging_supplier()
            or self.is_motion_inhibited()
            or not math.isfinite(speeds.left)
            or not math.isfinite(speeds.right)
        ):
            self.stop()
            return

        left_ff = self.feedforward.calculate(speeds.left)
        right_ff = self.feedforward.calculate(speeds.right)

        if wpilib.RobotBase.isSimulation():
            self.left_leader.setVoltage(left_ff)
            self.right_leader.setVoltage(right_ff)
        else:
            self.left_pid.setSetpoint(
                speeds.left,
                rev.SparkBase.ControlType.kVelocity,
                DriveConstants.VELOCITY_PID_SLOT,
                left_ff,
            )
            self.right_pid.setSetpoint(
                speeds.right,
                rev.SparkBase.ControlType.kVelocity,
                DriveConstants.VELOCITY_PID_SLOT,
                right_ff,
            )

        # Always feed the DifferentialDrive watchdog in BOTH hardware and simulation!
        self.diff_drive.feed()
        self.watchdog_fed_last_cycle = True
        self.watchdog_feed_count += 1

    def compute_hub_target_heading_deg(self) -> float:
        """
        Compute the field-relative heading (in [-180, 180] deg) that points the
        REAR launcher of the robot directly at the active alliance Hub.
        """
        current_pose = self.get_pose()
        hub_pose = FieldConstants.BLUE_HUB
        if wpilib.DriverStation.getAlliance() == wpilib.DriverStation.Alliance.kRed:
            hub_pose = FieldConstants.RED_HUB

        dx = hub_pose.X() - current_pose.X()
        dy = hub_pose.Y() - current_pose.Y()
        raw_deg = math.degrees(math.atan2(dy, dx)) - 180.0
        return ((raw_deg + 180.0) % 360.0) - 180.0

    def get_hub_alignment_error_deg(self) -> float:
        target = self.compute_hub_target_heading_deg()
        current = self.get_heading()
        return ((target - current + 180.0) % 360.0) - 180.0

    def get_linear_speed_mps(self) -> float:
        return 0.5 * (
            abs(self.left_encoder.getVelocity()) + abs(self.right_encoder.getVelocity())
        )

    def get_angular_velocity_dps(self) -> float:
        """Estimated chassis angular velocity in degrees/sec from wheel velocities."""
        omega_rad_s = (
            self.right_encoder.getVelocity() - self.left_encoder.getVelocity()
        ) / DriveConstants.TRACKWIDTH_METERS
        return math.degrees(omega_rad_s)

    def drive_distance_command(
        self, distance_meters: float, speed: float
    ) -> commands2.Command:
        cmd_speed = math.copysign(abs(speed), distance_meters)
        start_pos = [0.0, 0.0]

        def _init() -> None:
            start_pos[0] = self.left_encoder.getPosition()
            start_pos[1] = self.right_encoder.getPosition()

        def _reached() -> bool:
            traveled = max(
                abs(self.left_encoder.getPosition() - start_pos[0]),
                abs(self.right_encoder.getPosition() - start_pos[1]),
            )
            return traveled >= abs(distance_meters)

        return (
            self.runOnce(_init)
            .andThen(self.run(lambda: self.drive(cmd_speed, 0.0)))
            .until(_reached)
            .finallyDo(lambda _interrupted: self.stop())
            .withName(f"DriveDistance({distance_meters}m)")
        )

    def turn_to_angle_command(
        self, target_degrees: float, max_turn_speed: float = 0.35
    ) -> commands2.Command:
        limit = max(0.0, min(1.0, abs(max_turn_speed)))
        norm_target = ((target_degrees + 180.0) % 360.0) - 180.0

        def _init() -> None:
            # Uses field-relative get_heading() so target and feedback share the exact same frame
            self.heading_pid.reset(self.get_heading())
            self.heading_pid.setGoal(norm_target)

        def _step() -> None:
            turn_cmd = self.heading_pid.calculate(self.get_heading())
            turn_cmd = max(-limit, min(limit, turn_cmd))
            self.drive(0.0, turn_cmd)

        return (
            self.runOnce(_init)
            .andThen(self.run(_step))
            .until(self.heading_pid.atGoal)
            .finallyDo(lambda _interrupted: self.stop())
            .withName(f"TurnToAngle({norm_target:.0f}deg)")
        )

    def turn_to_hub_command(self) -> commands2.Command:
        def _create() -> commands2.Command:
            return self.turn_to_angle_command(
                self.compute_hub_target_heading_deg(), 0.45
            )

        return commands2.ProxyCommand(_create).withName("TurnToHub")

    def reset_encoders(self) -> None:
        self._sim_left_pos_m = 0.0
        self._sim_right_pos_m = 0.0
        self.left_encoder.setPosition(0.0)
        self.right_encoder.setPosition(0.0)
        if self._left_encoder_sim is not None and self._right_encoder_sim is not None:
            self._left_encoder_sim.setPosition(0.0)
            self._right_encoder_sim.setPosition(0.0)

    @staticmethod
    def is_pose_valid(pose: Optional[Pose2d]) -> bool:
        if pose is None:
            return False
        try:
            x = float(pose.X())
            y = float(pose.Y())
            rot = pose.rotation()
            rad = float(rot.radians())
            cos_v = float(rot.cos())
            sin_v = float(rot.sin())
        except Exception:
            return False
        if not (
            math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(rad)
            and math.isfinite(cos_v)
            and math.isfinite(sin_v)
        ):
            return False
        if abs(math.hypot(cos_v, sin_v) - 1.0) > 1e-2:
            return False
        if not (
            -1.0 <= x <= FieldConstants.FIELD_LENGTH_METERS + 1.0
            and -1.0 <= y <= FieldConstants.FIELD_WIDTH_METERS + 1.0
        ):
            return False
        return True

    def is_pose_estimate_healthy(self) -> bool:
        return self.pose_estimate_valid and self.is_pose_valid(
            self.odometry.getEstimatedPosition()
        )

    def reset_pose(self, pose: Pose2d, sync_sim_physics: bool = True) -> None:
        if not self.is_pose_valid(pose):
            self.pose_estimate_valid = False
            return
        self.pose_estimate_valid = True
        self._last_valid_pose = pose
        self.reset_encoders()
        if sync_sim_physics:
            self._true_sim_pose = pose
            if self._drivetrain_sim is not None:
                self._drivetrain_sim.setPose(pose)
                self._sim_dt_pos_zeroed = True
            self._sim_raw_gyro_deg = pose.rotation().degrees()
            self.gyro_sim_state.set_raw_yaw(self._sim_raw_gyro_deg)
        # Note: Odometry stores the offset between raw gyro rotation and field pose rotation
        self.odometry.resetPosition(
            self.get_raw_gyro_rotation2d(), 0.0, 0.0, pose
        )
        self.field.setRobotPose(pose)

    def get_pose(self) -> Pose2d:
        """
        Estimated robot field pose from DifferentialDrivePoseEstimator.
        Preserves and returns the last valid pose if the raw estimate ever becomes invalid.
        """
        raw = self.odometry.getEstimatedPosition()
        if self.is_pose_valid(raw):
            self._last_valid_pose = raw
            return raw
        self.pose_estimate_valid = False
        return self._last_valid_pose

    def get_true_sim_pose(self) -> Pose2d:
        """True ground-truth physics pose in simulation (kept separate from odometry)."""
        if self._drivetrain_sim is not None:
            return self._true_sim_pose
        return self.get_pose()

    def get_raw_gyro_rotation2d(self) -> Rotation2d:
        if wpilib.RobotBase.isSimulation():
            return Rotation2d.fromDegrees(self._sim_raw_gyro_deg)
        return self.gyro.getRotation2d()

    def get_rotation2d(self) -> Rotation2d:
        """Field-relative estimated rotation (consistent with get_pose())."""
        return self.get_pose().rotation()

    def reset_gyro(self) -> None:
        self.gyro.reset()
        self._sim_raw_gyro_deg = 0.0
        current_pose = self.get_pose()
        self.odometry.resetPosition(
            self.get_raw_gyro_rotation2d(),
            self.left_encoder.getPosition(),
            self.right_encoder.getPosition(),
            Pose2d(current_pose.X(), current_pose.Y(), Rotation2d(0.0)),
        )

    def get_heading(self) -> float:
        """Field-relative heading in degrees [-180, 180]."""
        deg = self.get_pose().rotation().degrees()
        return ((deg + 180.0) % 360.0) - 180.0

    def periodic(self) -> None:
        if self.is_motion_inhibited():
            self.stop()

        raw_gyro = self.get_raw_gyro_rotation2d()
        left_pos = self.left_encoder.getPosition()
        right_pos = self.right_encoder.getPosition()
        if (
            math.isfinite(raw_gyro.radians())
            and math.isfinite(left_pos)
            and math.isfinite(right_pos)
        ):
            self.odometry.update(raw_gyro, left_pos, right_pos)
        else:
            self.pose_estimate_valid = False

        vision_data = self.vision_supplier()
        if vision_data is not None:
            now = wpilib.Timer.getFPGATimestamp()
            if CameraSubsystem.is_valid_vision_update(vision_data, now):
                self.odometry.addVisionMeasurement(
                    vision_data.pose, vision_data.timestamp, vision_data.std_devs
                )
            else:
                self.rejected_vision_updates += 1

        raw_est = self.odometry.getEstimatedPosition()
        if self.is_pose_valid(raw_est):
            self._last_valid_pose = raw_est
        else:
            self.pose_estimate_valid = False
            self.odometry.resetPosition(
                raw_gyro if math.isfinite(raw_gyro.radians()) else Rotation2d(0.0),
                left_pos if math.isfinite(left_pos) else 0.0,
                right_pos if math.isfinite(right_pos) else 0.0,
                self._last_valid_pose,
            )

        pose = self._last_valid_pose
        self.field.setRobotPose(pose)

        self._loop_count += 1
        if self._loop_count % 5 == 0:
            wpilib.SmartDashboard.putNumber("Robot X (m)", round(pose.X(), 2))
            wpilib.SmartDashboard.putNumber("Robot Y (m)", round(pose.Y(), 2))
            wpilib.SmartDashboard.putNumber(
                "Robot Heading (deg)", round(self.get_heading(), 1)
            )

    @staticmethod
    def _compute_obb_vs_aabb_mtv(
        rx: float,
        ry: float,
        cos_t: float,
        sin_t: float,
        hx: float,
        hy: float,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
    ) -> Optional[tuple[float, float]]:
        """
        Exact 2D Separating Axis Theorem (SAT) intersection and Minimum Translation
        Vector (MTV) push-out for an oriented robot bumper (rx, ry, cos_t, sin_t, hx, hy)
        against an axis-aligned obstacle box (min_x, min_y, max_x, max_y).
        Returns (push_x, push_y) if intersecting, or None if separated.
        """
        ox = 0.5 * (min_x + max_x)
        oy = 0.5 * (min_y + max_y)
        ohx = 0.5 * (max_x - min_x)
        ohy = 0.5 * (max_y - min_y)
        dx = rx - ox
        dy = ry - oy

        abs_c = abs(cos_t)
        abs_s = abs(sin_t)

        # Axis 1: World X (1, 0)
        r_wx = hx * abs_c + hy * abs_s
        ov_wx = (r_wx + ohx) - abs(dx)
        if ov_wx <= 0.0:
            return None

        # Axis 2: World Y (0, 1)
        r_wy = hx * abs_s + hy * abs_c
        ov_wy = (r_wy + ohy) - abs(dy)
        if ov_wy <= 0.0:
            return None

        # Axis 3: Robot local X (cos_t, sin_t)
        proj_u = dx * cos_t + dy * sin_t
        r_obs_u = ohx * abs_c + ohy * abs_s
        ov_u = (hx + r_obs_u) - abs(proj_u)
        if ov_u <= 0.0:
            return None

        # Axis 4: Robot local Y (-sin_t, cos_t)
        proj_v = -dx * sin_t + dy * cos_t
        r_obs_v = ohx * abs_s + ohy * abs_c
        ov_v = (hy + r_obs_v) - abs(proj_v)
        if ov_v <= 0.0:
            return None

        # All 4 axes overlap -> pick the axis with the minimum penetration depth
        best_ov = ov_wx
        s_wx = 1.0 if dx >= 0.0 else -1.0
        nx, ny = s_wx, 0.0

        if ov_wy < best_ov:
            best_ov = ov_wy
            nx = 0.0
            ny = 1.0 if dy >= 0.0 else -1.0

        if ov_u < best_ov:
            best_ov = ov_u
            su = 1.0 if proj_u >= 0.0 else -1.0
            nx = cos_t * su
            ny = sin_t * su

        if ov_v < best_ov:
            best_ov = ov_v
            sv = 1.0 if proj_v >= 0.0 else -1.0
            nx = -sin_t * sv
            ny = cos_t * sv

        pad = best_ov + 1e-4
        return (nx * pad, ny * pad)

    @classmethod
    def _does_pose_collide_with_environment(cls, x: float, y: float, deg: float) -> bool:
        """
        Check whether the robot's physical 34 in x 34 in (0.8636 m) oriented bumper collides
        with the 4 field perimeter walls or any physical 3D field obstacle (Blue/Red
        Hubs, Blue/Red Towers, and the 4 field guard rails).
        """
        hx = DriveConstants.BUMPER_HALF_LENGTH_METERS
        hy = DriveConstants.BUMPER_HALF_WIDTH_METERS
        rad = math.radians(deg)
        cos_t = math.cos(rad)
        sin_t = math.sin(rad)
        abs_c = abs(cos_t)
        abs_s = abs(sin_t)
        ext_x = hx * abs_c + hy * abs_s
        ext_y = hx * abs_s + hy * abs_c
        if (
            x - ext_x < 0.0
            or x + ext_x > FieldConstants.FIELD_LENGTH_METERS
            or y - ext_y < 0.0
            or y + ext_y > FieldConstants.FIELD_WIDTH_METERS
        ):
            return True

        for min_x, min_y, max_x, max_y in FieldConstants.PHYSICAL_FIELD_OBSTACLES:
            if (
                cls._compute_obb_vs_aabb_mtv(
                    x, y, cos_t, sin_t, hx, hy, min_x, min_y, max_x, max_y
                )
                is not None
            ):
                return True
        return False

    def _resolve_environment_collision(
        self, prev_pose: Pose2d, cand_pose: Pose2d
    ) -> tuple[Pose2d, float]:
        """
        Continuous sub-stepped 2D OBB vs AABB Minimum Translation Vector (MTV)
        collision resolution and surface sliding against the 4 field perimeter
        walls, Blue/Red Hubs, Blue/Red Towers, and 4 field guard rails.
        """
        x0, y0 = prev_pose.X(), prev_pose.Y()
        deg0 = ((prev_pose.rotation().degrees() + 180.0) % 360.0) - 180.0
        x1, y1 = cand_pose.X(), cand_pose.Y()
        deg1 = ((cand_pose.rotation().degrees() + 180.0) % 360.0) - 180.0
        ddeg = ((deg1 - deg0 + 180.0) % 360.0) - 180.0

        hx = DriveConstants.BUMPER_HALF_LENGTH_METERS
        hy = DriveConstants.BUMPER_HALF_WIDTH_METERS

        xc, yc, degc = x0, y0, deg0
        substeps = 4
        step_dx = (x1 - x0) / substeps
        step_dy = (y1 - y0) / substeps
        step_ddeg = ddeg / substeps
        hit_any = False

        for _ in range(substeps):
            xc += step_dx
            yc += step_dy
            degc = ((degc + step_ddeg + 180.0) % 360.0) - 180.0

            rad = math.radians(degc)
            cos_t = math.cos(rad)
            sin_t = math.sin(rad)
            abs_c = abs(cos_t)
            abs_s = abs(sin_t)
            ext_x = hx * abs_c + hy * abs_s
            ext_y = hx * abs_s + hy * abs_c

            # 1. Clamp against the 4 perimeter walls
            if xc < ext_x:
                xc = ext_x
                hit_any = True
            elif xc > FieldConstants.FIELD_LENGTH_METERS - ext_x:
                xc = FieldConstants.FIELD_LENGTH_METERS - ext_x
                hit_any = True

            if yc < ext_y:
                yc = ext_y
                hit_any = True
            elif yc > FieldConstants.FIELD_WIDTH_METERS - ext_y:
                yc = FieldConstants.FIELD_WIDTH_METERS - ext_y
                hit_any = True

            # 2. Push out of any intersecting physical field obstacle along the MTV normal
            for _pass in range(2):
                pushed_in_pass = False
                for min_x, min_y, max_x, max_y in FieldConstants.PHYSICAL_FIELD_OBSTACLES:
                    mtv = self._compute_obb_vs_aabb_mtv(
                        xc, yc, cos_t, sin_t, hx, hy, min_x, min_y, max_x, max_y
                    )
                    if mtv is not None:
                        xc += mtv[0]
                        yc += mtv[1]
                        hit_any = True
                        pushed_in_pass = True
                if not pushed_in_pass:
                    break

            # 3. Re-clamp against perimeter walls in case obstacle push-out reached a wall
            xc = max(ext_x, min(FieldConstants.FIELD_LENGTH_METERS - ext_x, xc))
            yc = max(ext_y, min(FieldConstants.FIELD_WIDTH_METERS - ext_y, yc))

        if not hit_any:
            self.is_colliding = False
            return Pose2d(x1, y1, Rotation2d.fromDegrees(deg1)), 1.0

        self.is_colliding = True
        self.collision_count += 1
        resolved = Pose2d(xc, yc, Rotation2d.fromDegrees(degc))
        if self._drivetrain_sim is not None:
            self._drivetrain_sim.setPose(resolved)
            self._sim_dt_pos_zeroed = True

        lin_attempted = math.hypot(x1 - x0, y1 - y0)
        lin_achieved = math.hypot(xc - x0, yc - y0)
        if lin_attempted > 1e-4:
            scale = lin_achieved / lin_attempted
        else:
            scale = 1.0
        return resolved, max(0.0, min(1.0, scale))

    def simulationPeriodic(self) -> None:
        self.sim_step_count += 1
        if self.is_motion_inhibited() or self.is_hanging_supplier():
            self.stop()
        if (
            self._drivetrain_sim is None
            or self._left_sim is None
            or self._right_sim is None
            or self._left_encoder_sim is None
            or self._right_encoder_sim is None
        ):
            return

        battery_v = wpilib.simulation.RoboRioSim.getVInVoltage()
        if battery_v < 10.5:
            battery_v = 12.0

        if self.is_motion_inhibited() or self.is_hanging_supplier():
            left_v = 0.0
            right_v = 0.0
        elif self.closed_loop_mode:
            left_v = self.left_leader.getAppliedOutput() * battery_v
            right_v = self.right_leader.getAppliedOutput() * battery_v
        else:
            left_v = self.left_leader.get() * battery_v
            right_v = self.right_leader.get() * battery_v

        prev_pose = self._true_sim_pose
        # WPILib DifferentialDrivetrainSim.setPose() zeroes internal state m_x(kLeftPosition/kRightPosition)
        # while leaving output cache m_y unchanged until the next update(dt) call.
        if getattr(self, "_sim_dt_pos_zeroed", False):
            prev_left_pos = 0.0
            prev_right_pos = 0.0
            self._sim_dt_pos_zeroed = False
        else:
            prev_left_pos = self._drivetrain_sim.getLeftPosition()
            prev_right_pos = self._drivetrain_sim.getRightPosition()

        self._drivetrain_sim.setInputs(left_v, right_v)
        self._drivetrain_sim.update(self.SIM_DT)
        cand_pose = self._drivetrain_sim.getPose()

        # Capture incremental wheel motion BEFORE _resolve_environment_collision calls
        # _drivetrain_sim.setPose(), because WPILib's SetPose resets internal wheel positions to 0.
        raw_d_left = self._drivetrain_sim.getLeftPosition() - prev_left_pos
        raw_d_right = self._drivetrain_sim.getRightPosition() - prev_right_pos
        raw_left_vel = self._drivetrain_sim.getLeftVelocity()
        raw_right_vel = self._drivetrain_sim.getRightVelocity()

        resolved_pose, motion_scale = self._resolve_environment_collision(
            prev_pose, cand_pose
        )
        self._true_sim_pose = resolved_pose

        self._sim_left_pos_m += raw_d_left * motion_scale
        self._sim_right_pos_m += raw_d_right * motion_scale
        left_vel = raw_left_vel * motion_scale
        right_vel = raw_right_vel * motion_scale

        self._left_sim.iterate(left_vel, battery_v, self.SIM_DT)
        self._right_sim.iterate(right_vel, battery_v, self.SIM_DT)

        sim_vin = wpilib.simulation.BatterySim.calculate(
            [self._drivetrain_sim.getCurrentDraw()]
        )
        wpilib.simulation.RoboRioSim.setVInVoltage(max(10.5, min(12.6, sim_vin)))

        self.gyro_sim_state.set_supply_voltage(
            wpilib.simulation.RoboRioSim.getVInVoltage()
        )
        self._sim_raw_gyro_deg = self._true_sim_pose.rotation().degrees()
        self.gyro_sim_state.set_raw_yaw(self._sim_raw_gyro_deg)

        self._left_encoder_sim.setPosition(self._sim_left_pos_m)
        self._left_encoder_sim.setVelocity(left_vel)
        self._right_encoder_sim.setPosition(self._sim_right_pos_m)
        self._right_encoder_sim.setVelocity(right_vel)
