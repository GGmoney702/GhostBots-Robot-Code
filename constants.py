"""Robot hardware IDs, dimensions, tuning values, and field positions."""

import math
import rev
from wpimath.geometry import Pose2d, Rotation2d
from wpimath.kinematics import DifferentialDriveKinematics
from wpimath.units import inchesToMeters


class DriveConstants:
    # CAN IDs
    LEFT_LEADER_ID = 1
    LEFT_FOLLOWER_ID = 2
    RIGHT_LEADER_ID = 3
    RIGHT_FOLLOWER_ID = 4
    PIGEON2_ID = 9

    DRIVE_MOTOR_CURRENT_LIMIT = 60

    # Chassis dimensions with bumpers (34 in x 34 in; matches deploy/pathplanner/settings.json)
    ROBOT_WIDTH_METERS = inchesToMeters(34.0)   # 0.8636 m
    ROBOT_LENGTH_METERS = inchesToMeters(34.0)  # 0.8636 m
    BUMPER_HALF_LENGTH_METERS = ROBOT_LENGTH_METERS / 2.0  # 0.4318 m
    BUMPER_HALF_WIDTH_METERS = ROBOT_WIDTH_METERS / 2.0    # 0.4318 m
    BUMPER_HALF_EXTENT_METERS = BUMPER_HALF_WIDTH_METERS   # 0.4318 m
    BUMPER_HALF_DIAGONAL_METERS = math.hypot(
        BUMPER_HALF_LENGTH_METERS, BUMPER_HALF_WIDTH_METERS
    )  # ~0.61066 m (covers all orientations of the 34 in x 34 in square bumper)
    NAVIGATION_CLEARANCE_MARGIN_METERS = 0.05  # 5 cm margin past bumper corner
    BUMPER_SAFETY_MARGIN_METERS = NAVIGATION_CLEARANCE_MARGIN_METERS
    BUMPER_CLEARANCE_METERS = (
        BUMPER_HALF_DIAGONAL_METERS + NAVIGATION_CLEARANCE_MARGIN_METERS
    )  # ~0.66066 m orientation-independent clearance envelope

    WHEEL_DIAMETER_METERS = inchesToMeters(6.0)  # 0.1524 m
    WHEEL_RADIUS_METERS = WHEEL_DIAMETER_METERS / 2.0  # 0.0762 m
    TRACKWIDTH_METERS = inchesToMeters(21.5)  # 0.5461 m
    PULSES_PER_REV = 1.0
    GEAR_RATIO = 8.46

    POSITION_CONVERSION_RATIO = (
        math.pi * WHEEL_DIAMETER_METERS
    ) / PULSES_PER_REV / GEAR_RATIO
    VELOCITY_CONVERSION_RATIO = POSITION_CONVERSION_RATIO / 60.0

    # Feedforward constants (at 4.8 m/s: 0.21547 + 2.19005 * 4.8 = 10.73 V <= 12.0 V nominal)
    KS_DRIVE_VOLTS = 0.21547
    KV_DRIVE_VOLT_SECONDS_PER_METER = 2.19005
    KA_DRIVE_VOLT_SECONDS_SQUARED_PER_METER = 0.311935

    # Angular constants for drivetrain physics simulation
    KV_DRIVE_ANGULAR = 1.2
    KA_DRIVE_ANGULAR = 0.2

    # Output limits & PID constants
    MAX_OUTPUT_DRIVE = 0.9
    MIN_OUTPUT_DRIVE = -0.9

    KP_DRIVE_VEL = 0.055461
    KI_DRIVE_VEL = 0.0
    KD_DRIVE_VEL = 0.0
    KIZ_DRIVE_VEL = 0.0

    KP_DRIVE_POS = 3.71305
    KI_DRIVE_POS = 0.0
    KD_DRIVE_POS = 375.77
    KIZ_DRIVE_POS = 0.0

    # Realistic 12V max speed (matches PathPlanner maxDriveSpeed = 4.8 m/s)
    MAX_SPEED_MPS = 4.8
    MAX_ANGULAR_SPEED_RAD_PER_SEC = 2.0 * math.pi

    DRIVE_KINEMATICS = DifferentialDriveKinematics(TRACKWIDTH_METERS)

    VELOCITY_PID_SLOT = rev.ClosedLoopSlot.kSlot0
    POSITION_PID_SLOT = rev.ClosedLoopSlot.kSlot1


class FuelConstants:
    # CAN IDs
    LEFT_INTAKE_LAUNCHER_MOTOR_ID = 5
    RIGHT_INTAKE_LAUNCHER_MOTOR_ID = 6
    INDEXER_MOTOR_ID = 8

    INDEXER_MOTOR_CURRENT_LIMIT = 60
    LAUNCHER_MOTOR_CURRENT_LIMIT = 60

    # Roller duty cycles & RPM targets
    INDEXER_INTAKING_PERCENT = -0.8
    INDEXER_LAUNCHING_PERCENT = 0.6
    INDEXER_SPIN_UP_PRE_LAUNCH_PERCENT = -0.5

    INTAKE_INTAKING_PERCENT = 0.6
    LAUNCHING_LAUNCHER_PERCENT = 0.85
    INTAKE_EJECT_PERCENT = -0.8

    NEO_MAX_VOLTAGE = 12.0
    NEO_FREE_SPEED_RPM = 5676.0
    SPIN_UP_SECONDS = 1.0

    # Shooter velocity closed-loop values (hardware gains still need on-robot tuning)
    # Feedforward kV is in Volts / RPM: 12.0 V / 5676 RPM = 0.00211416 V/RPM
    LAUNCHER_KV_VOLTS_PER_RPM = NEO_MAX_VOLTAGE / NEO_FREE_SPEED_RPM
    LAUNCHER_KP_DUTY_PER_RPM = 0.00035
    LAUNCHER_KI_DUTY_PER_RPM = 0.00015
    LAUNCHER_KD_DUTY_PER_RPM = 0.00001
    LAUNCHER_IZONE_RPM = 400.0

    LAUNCHING_LAUNCHER_RPM = 4000.0
    LAUNCHING_RPM_TOLERANCE = 100.0
    STABLE_RPM_HOLD_SECONDS = 0.15
    SHOT_RPM_DROP = 380.0
    MAX_SHOOT_ALIGNMENT_ERROR_DEG = 4.0
    MAX_SHOOT_ROBOT_SPEED_MPS = 0.35
    MAX_SHOOT_ANGULAR_SPEED_DPS = 15.0
    MIN_SHOOT_DISTANCE_M = 0.75
    MAX_SHOOT_DISTANCE_M = 4.20

    # Short window after feeding stops to catch a ball still exiting the hopper sensor
    LAUNCH_ATTRIBUTION_WINDOW_SECONDS = 0.25
    MAX_LAUNCH_ATTRIBUTION_POLLS = 3


class ClimbConstants:
    # CAN & Analog IDs
    CLIMBER_MOTOR_ID = 7
    CLIMBER_POTENTIOMETER_CHANNEL = 0

    CLIMBER_MOTOR_CURRENT_LIMIT = 80
    CLIMBER_MOTOR_DOWN_PERCENT = -0.8
    CLIMBER_MOTOR_UP_PERCENT = 0.8

    DEFAULT_MAX_ANGLE = 170.0
    DEFAULT_MIN_ANGLE = 10.6
    DEFAULT_RESET_ANGLE = 99.0
    DEFAULT_PREP_ANGLE = 20.0
    DEFAULT_L1_CLIMB_ANGLE = 99.0

    MIN_VALID_SENSOR_VOLTAGE = 0.05
    MAX_VALID_SENSOR_VOLTAGE = 4.95


class OperatorConstants:
    DRIVER_CONTROLLER_PORT = 0
    OPERATOR_CONTROLLER_PORT = 1

    DRIVE_SCALING = 0.9
    ROTATION_SCALING = 0.7
    OVERRIDE_DEADBAND = 0.12
    VIRTUAL_INPUT_TIMEOUT_SECONDS = 0.25
    MANUAL_HOLD_LEASE_SECONDS = 0.25
    MANUAL_HOLD_RENEWAL_SECONDS = 0.05


class FieldConstants:
    FIELD_LENGTH_METERS = 16.54
    FIELD_WIDTH_METERS = 8.05

    BLUE_HUB = Pose2d(
        inchesToMeters(182.11), inchesToMeters(158.84), Rotation2d.fromDegrees(180.0)
    )
    BLUE_TOWER = Pose2d(
        inchesToMeters(27.00), inchesToMeters(147.47), Rotation2d.fromDegrees(180.0)
    )
    BLUE_DEPOT = Pose2d(
        inchesToMeters(13.50), inchesToMeters(234.78), Rotation2d.fromDegrees(180.0)
    )
    BLUE_CHUTE = Pose2d(
        0.0, inchesToMeters(26.22), Rotation2d.fromDegrees(180.0)
    )

    RED_HUB = Pose2d(
        inchesToMeters(469.11), inchesToMeters(158.84), Rotation2d.fromDegrees(180.0)
    )
    RED_TOWER = Pose2d(
        inchesToMeters(635.72), inchesToMeters(170.22), Rotation2d.fromDegrees(180.0)
    )
    RED_DEPOT = Pose2d(
        inchesToMeters(637.72), inchesToMeters(82.84), Rotation2d.fromDegrees(180.0)
    )
    RED_CHUTE = Pose2d(
        inchesToMeters(651.22), inchesToMeters(291.47), Rotation2d.fromDegrees(180.0)
    )

    # Clear-lane standoff (~2.08m from Hub center; >= 0.75m clearance to both Tower & Hub obstacles on navgrid.json)
    HUB_OFFSET_METERS = 2.075
    HUB_RADIUS_METERS = 0.75
    TOWER_STANDOFF_METERS = 1.86

    START_IN_FRONT_OF_BLUE_HUB = Pose2d(
        2.55,
        BLUE_HUB.Y(),
        Rotation2d.fromDegrees(180.0),
    )
    START_IN_FRONT_OF_RED_HUB = Pose2d(
        14.10,
        RED_HUB.Y(),
        Rotation2d.fromDegrees(0.0),
    )

    # Validated approach poses with >= 0.75m full bumper + margin clearance on deploy/pathplanner/navgrid.json
    BLUE_SHOOT_POSE = Pose2d(
        2.55, BLUE_HUB.Y(), Rotation2d.fromDegrees(180.0)
    )
    RED_SHOOT_POSE = Pose2d(
        14.10, RED_HUB.Y(), Rotation2d.fromDegrees(0.0)
    )
    BLUE_CLIMB_APPROACH_POSE = Pose2d(
        2.55,
        3.45,
        Rotation2d.fromDegrees(180.0),
    )
    RED_CLIMB_APPROACH_POSE = Pose2d(
        14.10,
        4.35,
        Rotation2d.fromDegrees(0.0),
    )

    # Field obstacle bounding boxes: (min_x, min_y, max_x, max_y) in meters.
    PHYSICAL_FIELD_OBSTACLES = (
        (3.80, 3.21, 5.45, 4.86),    # Blue Hub structure (centered at 4.625, 4.035)
        (11.09, 3.21, 12.74, 4.86),  # Red Hub structure (centered at 11.915, 4.035)
        (0.36, 3.30, 1.01, 4.20),    # Blue Tower structure (centered at 0.686, 3.746)
        (15.82, 3.87, 16.47, 4.77),  # Red Tower structure (centered at 16.147, 4.324)
        (3.60, 0.90, 5.70, 1.20),    # Blue South guard rail
        (3.60, 6.90, 5.70, 7.20),    # Blue North guard rail
        (11.10, 0.90, 12.90, 1.20),  # Red South guard rail
        (11.10, 6.90, 12.90, 7.20),  # Red North guard rail
    )
