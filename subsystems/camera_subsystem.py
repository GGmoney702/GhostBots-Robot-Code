"""Camera and vision subsystem for AprilTag poses and Fuel ball tracking."""

from dataclasses import dataclass
import math
import random
from typing import Callable, List, Optional, Tuple

import commands2
import wpilib
from wpimath.geometry import Pose2d, Rotation2d, Rotation3d, Transform3d, Translation3d

from constants import FieldConstants


@dataclass(frozen=True)
class VisionUpdate:
    pose: Pose2d
    timestamp: float
    std_devs: Tuple[float, float, float]
    source: str = "SIMULATED_ONLY"


@dataclass(frozen=True)
class ObservedFuelTarget:
    track_id: int
    bearing_deg: float  # Relative to robot front (+CCW, 0 = straight ahead)
    distance_m: float
    estimated_field_x: float
    estimated_field_y: float
    confidence: float
    timestamp: float
    source: str = "SIMULATED_ONLY"


class CameraSubsystem(commands2.Subsystem):
    # Logitech C270 plugged directly into roboRIO 2.0 USB, mounted low behind the front plate.
    # Exact height, pitch, and X/Y offsets have not been measured yet, so ROBOT_TO_CAMERA
    # is only used in sim for now.
    HARDWARE_CAMERA_MODEL = "Logitech C270 HD Webcam"
    HARDWARE_CAMERA_INTERFACE = "USB 2.0 direct to roboRIO 2.0"
    HARDWARE_CAMERA_USB_VID_PID = "046d:0825"
    HARDWARE_CAMERA_MOUNT_NOTES = (
        "Mounted low behind front metal plate; exact height, pitch angle, "
        "and robot-relative X/Y position are unmeasured"
    )
    HARDWARE_MOUNT_MEASURED: bool = False

    ROBOT_TO_CAMERA = Transform3d(
        Translation3d(0.3, -0.13, 0.19),
        Rotation3d(0.0, math.radians(-20.0), 0.0),
    )
    TAG_SIZE_METERS = 0.1651
    MAX_TAG_DISTANCE_M = 4.2
    CAMERA_FOV_HALF_DEG = 36.0
    MAX_BALL_DETECTION_M = 4.5
    STALE_TIMEOUT_S = 0.35
    OBSERVED_MEMORY_TIMEOUT_S = 8.0
    FIELD_MARGIN_M = 0.50

    def __init__(self) -> None:
        super().__init__()
        self._latest_update: Optional[VisionUpdate] = None
        self._latest_fuel_target: Optional[ObservedFuelTarget] = None
        self._visible_fuel_targets: List[ObservedFuelTarget] = []
        self._observed_ball_memory: dict[int, ObservedFuelTarget] = {}
        self.camera_lost_fault: bool = False
        self.sim_step_count: int = 0
        self.rejected_vision_count: int = 0
        self._rng = random.Random(10070)

        # Real hardware vision producer hooks (None until real camera pipeline is attached)
        self._hw_tag_producer: Optional[Callable[[], Optional[VisionUpdate]]] = None
        self._hw_fuel_producer: Optional[
            Callable[[], List[ObservedFuelTarget]]
        ] = None
        self.vision_mode: str = (
            "SIMULATED_ONLY"
            if wpilib.RobotBase.isSimulation()
            else "UNAVAILABLE (No Hardware Camera Producer)"
        )

        # Simulation ground-truth provider hooks (used ONLY for simulated camera FOV raycasting)
        self._true_pose_supplier: Optional[Callable[[], Pose2d]] = None
        self._true_balls_supplier: Optional[
            Callable[[], List[Tuple[int, float, float]]]
        ] = None

    def get_hardware_camera_metadata(self) -> dict[str, object]:
        """Return camera hardware info and whether vision is currently simulated."""
        return {
            "camera_model": self.HARDWARE_CAMERA_MODEL,
            "interface": self.HARDWARE_CAMERA_INTERFACE,
            "expected_usb_vid_pid": self.HARDWARE_CAMERA_USB_VID_PID,
            "mount_notes": self.HARDWARE_CAMERA_MOUNT_NOTES,
            "mount_geometry_measured": self.HARDWARE_MOUNT_MEASURED,
            "distance_estimation_calibrated": False,
            "active_vision_mode": self.vision_mode,
            "is_simulated": wpilib.RobotBase.isSimulation()
            and self._hw_tag_producer is None
            and self._hw_fuel_producer is None,
        }

    @staticmethod
    def estimate_ground_ball_distance_m(
        pixel_y: float,
        frame_height: int,
        camera_height_m: float,
        camera_pitch_deg: float,
        vfov_deg: float = 42.0,
        ball_radius_m: float = 0.135,
    ) -> Optional[float]:
        """
        Estimate floor distance to a Fuel ball center once camera height and pitch
        have been physically measured. Positive camera_pitch_deg means tilted upward.
        Returns None if the ray does not intersect the ball plane below the camera.
        """
        if (
            frame_height <= 0
            or not all(
                math.isfinite(v)
                for v in (pixel_y, camera_height_m, camera_pitch_deg, vfov_deg, ball_radius_m)
            )
            or vfov_deg <= 1.0
            or camera_height_m <= ball_radius_m
        ):
            return None

        half_h = frame_height / 2.0
        norm_y = (pixel_y - half_h) / half_h
        ray_below_center = math.atan(norm_y * math.tan(math.radians(vfov_deg / 2.0)))
        down_angle = math.radians(-camera_pitch_deg) + ray_below_center
        if down_angle <= math.radians(1.0) or down_angle >= math.radians(88.0):
            return None

        dist = (camera_height_m - ball_radius_m) / math.tan(down_angle)
        if not math.isfinite(dist) or dist < 0.10 or dist > 12.0:
            return None
        return round(dist, 3)

    def register_hardware_vision_producers(
        self,
        tag_producer: Optional[Callable[[], Optional[VisionUpdate]]] = None,
        fuel_producer: Optional[Callable[[], List[ObservedFuelTarget]]] = None,
    ) -> None:
        """Attach or remove real hardware AprilTag and Fuel detection producers."""
        self._hw_tag_producer = tag_producer
        self._hw_fuel_producer = fuel_producer
        self._observed_ball_memory.clear()
        if tag_producer is None:
            self._latest_update = None
        if fuel_producer is None:
            self._latest_fuel_target = None
            self._visible_fuel_targets = []
        if tag_producer is not None or fuel_producer is not None:
            self.vision_mode = "HARDWARE_PRODUCER"
        elif wpilib.RobotBase.isSimulation():
            self.vision_mode = "SIMULATED_ONLY"
        else:
            self.vision_mode = "UNAVAILABLE (No Hardware Camera Producer)"

    def set_hardware_vision_producers(
        self,
        tag_producer: Optional[Callable[[], Optional[VisionUpdate]]] = None,
        fuel_producer: Optional[Callable[[], List[ObservedFuelTarget]]] = None,
    ) -> None:
        """Alias for register_hardware_vision_producers."""
        self.register_hardware_vision_producers(tag_producer, fuel_producer)

    def publish_hardware_vision_pose(self, update: Optional[VisionUpdate]) -> bool:
        """Validate and stage a hardware AprilTag vision pose update."""
        now = wpilib.Timer.getFPGATimestamp()
        if not self.is_valid_vision_update(update, now):
            self.rejected_vision_count += 1
            return False
        self._latest_update = update
        return True

    def publish_hardware_fuel_targets(
        self, targets: Optional[List[ObservedFuelTarget]]
    ) -> int:
        """Validate and stage hardware Fuel ball detections."""
        now = wpilib.Timer.getFPGATimestamp()
        if not targets or self.camera_lost_fault:
            self._visible_fuel_targets = []
            self._latest_fuel_target = None
            return 0
        valid = [t for t in targets if self.is_valid_fuel_observation(t, now)]
        self._visible_fuel_targets = valid
        self._latest_fuel_target = valid[0] if valid else None
        for obs in valid:
            self._observed_ball_memory[obs.track_id] = obs
        return len(valid)

    set_hardware_fuel_observations = publish_hardware_fuel_targets

    def inject_vision_update(self, update: Optional[VisionUpdate]) -> None:
        """Allow unit tests to inject a candidate VisionUpdate (validated on read/fusion)."""
        self._latest_update = update

    def set_simulation_world_suppliers(
        self,
        true_pose_supplier: Callable[[], Pose2d],
        true_balls_supplier: Callable[[], List[Tuple[int, float, float]]],
    ) -> None:
        if not wpilib.RobotBase.isSimulation():
            self._true_pose_supplier = None
            self._true_balls_supplier = None
            return
        self._true_pose_supplier = true_pose_supplier
        self._true_balls_supplier = true_balls_supplier

    def set_camera_lost_fault(self, fault_active: bool) -> None:
        self.camera_lost_fault = fault_active
        if fault_active:
            self._latest_update = None
            self._latest_fuel_target = None
            self._visible_fuel_targets = []
            self._observed_ball_memory.clear()

    @classmethod
    def is_valid_vision_update(
        cls, upd: Optional[VisionUpdate], now: Optional[float] = None
    ) -> bool:
        """Check that an AprilTag update has finite in-bounds pose, valid std_devs, and a fresh timestamp."""
        if upd is None or upd.pose is None or upd.std_devs is None:
            return False
        try:
            if len(upd.std_devs) != 3:
                return False
            sx, sy, stheta = (
                float(upd.std_devs[0]),
                float(upd.std_devs[1]),
                float(upd.std_devs[2]),
            )
            if not (
                math.isfinite(sx)
                and math.isfinite(sy)
                and math.isfinite(stheta)
                and 1e-4 <= sx <= 50.0
                and 1e-4 <= sy <= 50.0
                and 1e-4 <= stheta <= 50.0
            ):
                return False

            x = float(upd.pose.X())
            y = float(upd.pose.Y())
            rot = upd.pose.rotation()
            rad = float(rot.radians())
            cos_v = float(rot.cos())
            sin_v = float(rot.sin())
            ts = float(upd.timestamp)
        except Exception:
            return False

        if not (
            math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(rad)
            and math.isfinite(cos_v)
            and math.isfinite(sin_v)
            and math.isfinite(ts)
        ):
            return False

        if abs(math.hypot(cos_v, sin_v) - 1.0) > 1e-2:
            return False

        if not (
            -cls.FIELD_MARGIN_M
            <= x
            <= FieldConstants.FIELD_LENGTH_METERS + cls.FIELD_MARGIN_M
            and -cls.FIELD_MARGIN_M
            <= y
            <= FieldConstants.FIELD_WIDTH_METERS + cls.FIELD_MARGIN_M
        ):
            return False

        if ts < 0.0:
            return False

        current_time = wpilib.Timer.getFPGATimestamp() if now is None else float(now)
        age = current_time - ts
        if age < -0.005 or age > cls.STALE_TIMEOUT_S:
            return False

        return True

    @classmethod
    def is_valid_fuel_observation(
        cls, obs: Optional[ObservedFuelTarget], now: float
    ) -> bool:
        if obs is None:
            return False
        if not (
            math.isfinite(obs.bearing_deg)
            and math.isfinite(obs.distance_m)
            and math.isfinite(obs.estimated_field_x)
            and math.isfinite(obs.estimated_field_y)
            and math.isfinite(obs.confidence)
            and math.isfinite(obs.timestamp)
        ):
            return False
        if not (
            -cls.FIELD_MARGIN_M
            <= obs.estimated_field_x
            <= FieldConstants.FIELD_LENGTH_METERS + cls.FIELD_MARGIN_M
            and -cls.FIELD_MARGIN_M
            <= obs.estimated_field_y
            <= FieldConstants.FIELD_WIDTH_METERS + cls.FIELD_MARGIN_M
        ):
            return False
        age = now - obs.timestamp
        if age < -0.005 or age > cls.STALE_TIMEOUT_S:
            return False
        if not (0.05 <= obs.distance_m <= cls.MAX_BALL_DETECTION_M):
            return False
        if not (0.0 <= obs.confidence <= 1.0):
            return False
        return True

    def get_latest_vision_data(self) -> Optional[VisionUpdate]:
        if self.camera_lost_fault or self._latest_update is None:
            return None
        now = wpilib.Timer.getFPGATimestamp()
        upd = self._latest_update
        self._latest_update = None
        if not self.is_valid_vision_update(upd, now):
            self.rejected_vision_count += 1
            return None
        return upd

    def get_latest_fuel_target(
        self, current_time: Optional[float] = None
    ) -> Optional[ObservedFuelTarget]:
        if self.camera_lost_fault:
            return None
        now = wpilib.Timer.getFPGATimestamp() if current_time is None else current_time
        if not self.is_valid_fuel_observation(self._latest_fuel_target, now):
            return None
        return self._latest_fuel_target

    def get_best_available_fuel_target(
        self,
        excluded_track_ids: Optional[set] = None,
        current_time: Optional[float] = None,
    ) -> Optional[ObservedFuelTarget]:
        """
        Return the highest-priority valid Fuel observation in the camera FOV whose
        track_id is not in excluded_track_ids.
        """
        if self.camera_lost_fault:
            return None
        now = wpilib.Timer.getFPGATimestamp() if current_time is None else current_time
        excluded = excluded_track_ids or set()
        for obs in self._visible_fuel_targets:
            if obs.track_id not in excluded and self.is_valid_fuel_observation(obs, now):
                return obs
        if (
            self._latest_fuel_target is not None
            and self._latest_fuel_target.track_id not in excluded
            and self.is_valid_fuel_observation(self._latest_fuel_target, now)
        ):
            return self._latest_fuel_target
        return None

    def get_nearest_field_ball_hint(
        self,
        robot_pose: Pose2d,
        excluded_track_ids: Optional[set] = None,
        current_time: Optional[float] = None,
    ) -> Optional[Tuple[int, float, float, float, float]]:
        """
        Return (track_id, ball_x, ball_y, distance_m, bearing_deg) derived strictly
        from valid camera observations or timestamped memory of actual camera
        observations. Never reads simulated ground-truth balls (_true_balls_supplier)
        so hardware or non-demo mission logic never consumes canned coordinates.
        """
        if self.camera_lost_fault:
            return None
        if not wpilib.RobotBase.isSimulation() and self._hw_fuel_producer is None:
            self._observed_ball_memory.clear()
            return None

        now = wpilib.Timer.getFPGATimestamp() if current_time is None else current_time
        excluded = excluded_track_ids or set()

        # Prune expired observation memory entries
        expired = [
            tid
            for tid, obs in self._observed_ball_memory.items()
            if (now - obs.timestamp) < -0.005
            or (now - obs.timestamp) > self.OBSERVED_MEMORY_TIMEOUT_S
        ]
        for tid in expired:
            self._observed_ball_memory.pop(tid, None)

        candidates: dict[int, ObservedFuelTarget] = dict(self._observed_ball_memory)
        for obs in self._visible_fuel_targets:
            if self.is_valid_fuel_observation(obs, now):
                candidates[obs.track_id] = obs

        if not candidates:
            return None

        rx = robot_pose.X()
        ry = robot_pose.Y()
        heading_deg = robot_pose.rotation().degrees()
        best: Optional[Tuple[int, float, float, float, float]] = None
        for bid, obs in candidates.items():
            if bid in excluded:
                continue
            bx = obs.estimated_field_x
            by = obs.estimated_field_y
            dx = bx - rx
            dy = by - ry
            dist = math.hypot(dx, dy)
            world_angle = math.degrees(math.atan2(dy, dx))
            bearing = ((world_angle - heading_deg + 180.0) % 360.0) - 180.0
            if best is None or dist < best[3]:
                best = (bid, bx, by, dist, bearing)
        return best

    def get_fuel_target_by_id(
        self,
        track_id: Optional[int],
        current_time: Optional[float] = None,
    ) -> Optional[ObservedFuelTarget]:
        """
        Return the observation matching track_id if still valid in FOV; if track_id
        is None, return the best valid target.
        """
        if self.camera_lost_fault:
            return None
        now = wpilib.Timer.getFPGATimestamp() if current_time is None else current_time
        if track_id is None:
            return self.get_latest_fuel_target(now)

        for obs in self._visible_fuel_targets:
            if obs.track_id == track_id and self.is_valid_fuel_observation(obs, now):
                return obs
        if (
            self._latest_fuel_target is not None
            and self._latest_fuel_target.track_id == track_id
            and self.is_valid_fuel_observation(self._latest_fuel_target, now)
        ):
            return self._latest_fuel_target
        return None

    def forget_observed_ball(self, track_id: Optional[int]) -> None:
        """Remove a collected or invalidated ball from observation memory immediately."""
        if track_id is not None:
            self._observed_ball_memory.pop(int(track_id), None)

    @staticmethod
    def _is_line_of_sight_occluded(
        x1: float, y1: float, x2: float, y2: float
    ) -> bool:
        """Check whether the ray from (x1, y1) to (x2, y2) passes through a solid Hub or Tower structure."""
        # Solid full-height structures that block camera line-of-sight: Blue/Red Hubs and Towers
        solid_boxes = (
            (3.85, 3.25, 5.35, 4.75),    # Blue Hub core
            (11.19, 3.25, 12.69, 4.75),  # Red Hub core
            (0.82, 3.32, 1.38, 4.68),    # Blue Tower
            (15.16, 3.32, 15.72, 4.68),  # Red Tower
        )
        steps = 12
        for i in range(1, steps):
            u = i / steps
            px = x1 + (x2 - x1) * u
            py = y1 + (y2 - y1) * u
            for min_x, min_y, max_x, max_y in solid_boxes:
                if min_x <= px <= max_x and min_y <= py <= max_y:
                    return True
        return False

    def inject_fuel_observation(self, observation: Optional[ObservedFuelTarget]) -> None:
        """Allow unit tests to supply controlled Fuel ball observations."""
        self._latest_fuel_target = observation
        self._visible_fuel_targets = [observation] if observation is not None else []
        if observation is not None:
            self._observed_ball_memory[observation.track_id] = observation
        else:
            self._observed_ball_memory.clear()

    def inject_vision_measurement(self, update: Optional[VisionUpdate]) -> None:
        """Allow unit tests to supply a candidate AprilTag VisionUpdate."""
        self._latest_update = update

    @staticmethod
    def get_vision_std_devs(distance_meters: float) -> Tuple[float, float, float]:
        base_std = 0.08
        err = base_std + (distance_meters ** 2) * 0.04
        return (err, err, err)

    def periodic(self) -> None:
        # Poll real hardware vision producers when attached
        if self.camera_lost_fault:
            self._latest_update = None
            self._latest_fuel_target = None
            self._visible_fuel_targets = []
            self._observed_ball_memory.clear()
            return
        now = wpilib.Timer.getFPGATimestamp()
        if self._hw_tag_producer is not None:
            try:
                candidate = self._hw_tag_producer()
            except Exception:
                candidate = None
            if candidate is not None:
                if self.is_valid_vision_update(candidate, now):
                    self._latest_update = candidate
                else:
                    self._latest_update = None
                    self.rejected_vision_count += 1
            else:
                self._latest_update = None
        if self._hw_fuel_producer is not None:
            try:
                raw_targets = self._hw_fuel_producer() or []
            except Exception:
                raw_targets = []
            valid_targets = [
                t for t in raw_targets if self.is_valid_fuel_observation(t, now)
            ]
            self._visible_fuel_targets = valid_targets
            self._latest_fuel_target = valid_targets[0] if valid_targets else None
            if valid_targets:
                for obs in valid_targets:
                    self._observed_ball_memory[obs.track_id] = obs
            else:
                self._observed_ball_memory.clear()

    def simulationPeriodic(self) -> None:
        self.sim_step_count += 1
        if (
            not wpilib.RobotBase.isSimulation()
            or self.camera_lost_fault
            or self._true_pose_supplier is None
        ):
            self._latest_update = None
            self._latest_fuel_target = None
            self._visible_fuel_targets = []
            return

        now = wpilib.Timer.getFPGATimestamp()
        true_pose = self._true_pose_supplier()
        rx, ry = true_pose.X(), true_pose.Y()
        r_heading = true_pose.rotation().radians()

        # 1. Simulate AprilTag localization from nearest Hub tags if within range
        if self._hw_tag_producer is None:
            for hub_pose in (FieldConstants.BLUE_HUB, FieldConstants.RED_HUB):
                dist = math.hypot(hub_pose.X() - rx, hub_pose.Y() - ry)
                if dist <= self.MAX_TAG_DISTANCE_M:
                    std_devs = self.get_vision_std_devs(dist)
                    noisy_x = rx + self._rng.gauss(0.0, std_devs[0] * 0.15)
                    noisy_y = ry + self._rng.gauss(0.0, std_devs[1] * 0.15)
                    noisy_rot = r_heading + self._rng.gauss(0.0, std_devs[2] * 0.10)
                    candidate = VisionUpdate(
                        pose=Pose2d(noisy_x, noisy_y, Rotation2d(noisy_rot)),
                        timestamp=now,
                        std_devs=std_devs,
                        source="SIMULATED_ONLY",
                    )
                    if self.is_valid_vision_update(candidate, now):
                        self._latest_update = candidate
                    break

        # 2. Simulate Front Camera Fuel Ball Detection (within ±36 deg FOV & <= 4.5m)
        if self._true_balls_supplier is None or self._hw_fuel_producer is not None:
            return

        scored_targets: List[Tuple[float, ObservedFuelTarget]] = []

        for track_id, bx, by in self._true_balls_supplier():
            dx = bx - rx
            dy = by - ry
            dist = math.hypot(dx, dy)
            if dist < 0.18 or dist > self.MAX_BALL_DETECTION_M:
                continue

            world_angle = math.atan2(dy, dx)
            rel_rad = math.atan2(
                math.sin(world_angle - r_heading), math.cos(world_angle - r_heading)
            )
            bearing_deg = math.degrees(rel_rad)

            if abs(bearing_deg) <= self.CAMERA_FOV_HALF_DEG:
                score = dist + abs(bearing_deg) * 0.025
                noisy_dist = max(0.18, dist + self._rng.gauss(0.0, 0.02))
                noisy_bearing = bearing_deg + self._rng.gauss(0.0, 0.4)
                est_rad = r_heading + math.radians(noisy_bearing)
                est_x = rx + math.cos(est_rad) * noisy_dist
                est_y = ry + math.sin(est_rad) * noisy_dist
                conf = max(
                    0.50,
                    min(
                        0.99,
                        1.0 - (dist / (self.MAX_BALL_DETECTION_M * 1.3)),
                    ),
                )
                obs = ObservedFuelTarget(
                    track_id=track_id,
                    bearing_deg=round(noisy_bearing, 2),
                    distance_m=round(noisy_dist, 2),
                    estimated_field_x=round(est_x, 2),
                    estimated_field_y=round(est_y, 2),
                    confidence=round(conf, 2),
                    timestamp=now,
                    source="SIMULATED_ONLY",
                )
                scored_targets.append((score, obs))

        scored_targets.sort(key=lambda item: item[0])
        self._visible_fuel_targets = [item[1] for item in scored_targets]
        self._latest_fuel_target = (
            self._visible_fuel_targets[0] if self._visible_fuel_targets else None
        )
        visible_ids = {obs.track_id for obs in self._visible_fuel_targets}
        for obs in self._visible_fuel_targets:
            self._observed_ball_memory[obs.track_id] = obs

        # Evict any remembered observation that is inside the current camera FOV cone
        # and detection range but is no longer present (e.g. already collected).
        for mem_id, mem_obs in list(self._observed_ball_memory.items()):
            if mem_id in visible_ids:
                continue
            mdx = mem_obs.estimated_field_x - rx
            mdy = mem_obs.estimated_field_y - ry
            mdist = math.hypot(mdx, mdy)
            m_ang = math.atan2(mdy, mdx)
            m_rel = math.degrees(
                math.atan2(math.sin(m_ang - r_heading), math.cos(m_ang - r_heading))
            )
            if (
                0.22 <= mdist <= (self.MAX_BALL_DETECTION_M - 0.25)
                and abs(m_rel) <= (self.CAMERA_FOV_HALF_DEG - 4.0)
            ):
                self._observed_ball_memory.pop(mem_id, None)
