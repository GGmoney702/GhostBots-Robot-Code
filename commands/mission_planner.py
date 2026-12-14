"""Path planning, vision-assisted collection, shooting, and autonomous cycle commands."""

import heapq
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import commands2
import wpilib
from wpimath.geometry import Pose2d, Rotation2d

from constants import DriveConstants, FieldConstants, FuelConstants
from match_status import MatchStatusPublisher
from subsystems.camera_subsystem import CameraSubsystem, ObservedFuelTarget
from subsystems.climber_subsystem import ClimberSubsystem
from subsystems.control_supervisor import ActionOutcome, ControlSupervisor
from subsystems.drive_subsystem import DriveSubsystem
from subsystems.fuel_subsystem import FuelSubsystem


class NavGridPlanner:
    """A* path planner using deploy/pathplanner/navgrid.json with bumper clearance checks."""

    DEFAULT_NAVGRID_PATH = (
        Path(__file__).resolve().parent.parent
        / "deploy"
        / "pathplanner"
        / "navgrid.json"
    )
    DEFAULT_CLEARANCE_M = DriveConstants.BUMPER_CLEARANCE_METERS  # 0.6364m half-diagonal + 0.05m margin = 0.6864m
    SEGMENT_SAMPLE_STEP_M = 0.02
    ROTATION_SAMPLE_STEP_DEG = 1.0

    _loaded: bool = False
    _map_valid: bool = False
    _node_size: float = 0.3
    _rows: int = 0
    _cols: int = 0
    _grid: List[List[bool]] = []
    _clearance_cache: Dict[float, List[List[bool]]] = {}

    @classmethod
    def reload_from_path(cls, nav_path: Optional[Path] = None) -> bool:
        """Load or reload navgrid.json from disk and validate its structure."""
        cls._loaded = True
        cls._map_valid = False
        cls._grid = []
        cls._rows = 0
        cls._cols = 0
        cls._clearance_cache.clear()

        target_path = cls.DEFAULT_NAVGRID_PATH if nav_path is None else Path(nav_path)
        if not target_path.exists() or not target_path.is_file():
            return False

        try:
            data = json.loads(target_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return False
            node_size = float(data.get("nodeSizeMeters", 0.0))
            if not math.isfinite(node_size) or node_size <= 0.05:
                return False
            raw_grid = data.get("grid")
            if not isinstance(raw_grid, list) or len(raw_grid) == 0:
                return False
            cols = len(raw_grid[0]) if isinstance(raw_grid[0], list) else 0
            if cols == 0:
                return False

            parsed_grid: List[List[bool]] = []
            for row in raw_grid:
                if not isinstance(row, list) or len(row) != cols:
                    return False
                parsed_row: List[bool] = []
                for cell in row:
                    if not isinstance(cell, bool):
                        return False
                    parsed_row.append(cell)
                parsed_grid.append(parsed_row)

            cls._node_size = node_size
            cls._rows = len(parsed_grid)
            cls._cols = cols
            cls._grid = parsed_grid
            cls._map_valid = True
            return True
        except Exception:
            cls._map_valid = False
            cls._grid = []
            return False

    @classmethod
    def _ensure_loaded(cls) -> None:
        if not cls._loaded:
            cls.reload_from_path(cls.DEFAULT_NAVGRID_PATH)

    @classmethod
    def is_map_available(cls) -> bool:
        cls._ensure_loaded()
        return cls._map_valid and cls._rows > 0 and cls._cols > 0

    @classmethod
    def is_point_blocked(cls, x: float, y: float) -> bool:
        """Check whether a single point (0m clearance) lies in a blocked cell or outside the map."""
        if not cls.is_map_available():
            return True
        if not (math.isfinite(x) and math.isfinite(y)):
            return True
        if x < 0.0 or y < 0.0:
            return True
        col = int(x / cls._node_size)
        row = int(y / cls._node_size)
        if row < 0 or row >= cls._rows or col < 0 or col >= cls._cols:
            return True
        return cls._grid[row][col]

    @classmethod
    def get_bumper_corners(
        cls,
        x: float,
        y: float,
        heading_deg: float,
        half_length_m: float = DriveConstants.BUMPER_HALF_LENGTH_METERS,
        half_width_m: float = DriveConstants.BUMPER_HALF_WIDTH_METERS,
    ) -> List[Tuple[float, float]]:
        """
        Return the 4 world-frame corners of the oriented 0.90m x 0.90m bumper footprint
        at (x, y, heading_deg).
        """
        rad = math.radians(float(heading_deg))
        cos_t = math.cos(rad)
        sin_t = math.sin(rad)
        corners: List[Tuple[float, float]] = []
        for lx, ly in (
            (half_length_m, half_width_m),
            (half_length_m, -half_width_m),
            (-half_length_m, -half_width_m),
            (-half_length_m, half_width_m),
        ):
            wx = x + lx * cos_t - ly * sin_t
            wy = y + lx * sin_t + ly * cos_t
            corners.append((wx, wy))
        return corners

    @classmethod
    def does_oriented_bumper_collide(
        cls,
        x: float,
        y: float,
        heading_deg: float,
        margin_m: float = 0.0,
    ) -> bool:
        """Does oriented bumper collide."""
        if not cls.is_map_available():
            return True
        if not (
            math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(heading_deg)
            and math.isfinite(margin_m)
        ):
            return True

        hx = DriveConstants.BUMPER_HALF_LENGTH_METERS + max(0.0, float(margin_m))
        hy = DriveConstants.BUMPER_HALF_WIDTH_METERS + max(0.0, float(margin_m))
        rad = math.radians(float(heading_deg))
        cos_t = math.cos(rad)
        sin_t = math.sin(rad)
        abs_cos = abs(cos_t)
        abs_sin = abs(sin_t)

        # World-aligned bounding box half-extents of the rotated bumper rectangle
        aabb_hx = hx * abs_cos + hy * abs_sin
        aabb_hy = hx * abs_sin + hy * abs_cos

        ns = cls._node_size
        max_x = cls._cols * ns
        max_y = cls._rows * ns
        eps = 1e-7

        if (
            x - aabb_hx < -eps
            or y - aabb_hy < -eps
            or x + aabb_hx > max_x + eps
            or y + aabb_hy > max_y + eps
        ):
            return True

        c0 = max(0, int(math.floor((x - aabb_hx + eps) / ns)))
        c1 = min(cls._cols - 1, int(math.floor((x + aabb_hx - eps) / ns)))
        r0 = max(0, int(math.floor((y - aabb_hy + eps) / ns)))
        r1 = min(cls._rows - 1, int(math.floor((y + aabb_hy - eps) / ns)))

        hc = ns * 0.5
        for r in range(r0, r1 + 1):
            row_cells = cls._grid[r]
            mcy = (r + 0.5) * ns
            dy = mcy - y
            for c in range(c0, c1 + 1):
                if not row_cells[c]:
                    continue
                mcx = (c + 0.5) * ns
                dx = mcx - x
                # SAT axes 1 & 2 (world X, Y)
                if abs(dx) > hc + aabb_hx - eps:
                    continue
                if abs(dy) > hc + aabb_hy - eps:
                    continue
                # SAT axes 3 & 4 (bumper local axes u, v)
                proj_u = abs(dx * cos_t + dy * sin_t)
                if proj_u > hx + hc * (abs_cos + abs_sin) - eps:
                    continue
                proj_v = abs(-dx * sin_t + dy * cos_t)
                if proj_v > hy + hc * (abs_sin + abs_cos) - eps:
                    continue
                return True
        return False

    @classmethod
    def is_rotation_sweep_clear(
        cls,
        x: float,
        y: float,
        start_deg: float,
        end_deg: float,
        margin_m: float = DriveConstants.BUMPER_SAFETY_MARGIN_METERS,
    ) -> bool:
        """Is rotation sweep clear."""
        if not cls.is_map_available():
            return False
        if cls.does_oriented_bumper_collide(x, y, start_deg, margin_m=margin_m):
            return False
        if cls.does_oriented_bumper_collide(x, y, end_deg, margin_m=margin_m):
            return False
        delta = ((float(end_deg) - float(start_deg) + 180.0) % 360.0) - 180.0
        steps = max(1, int(math.ceil(abs(delta) / cls.ROTATION_SAMPLE_STEP_DEG)))
        for i in range(1, steps):
            h = float(start_deg) + delta * (i / steps)
            if cls.does_oriented_bumper_collide(x, y, h, margin_m=margin_m):
                return False
        return True

    @classmethod
    def is_footprint_clear(
        cls,
        x: float,
        y: float,
        clearance_m: float = DEFAULT_CLEARANCE_M,
    ) -> bool:
        """Is footprint clear."""
        if not cls.is_map_available():
            return False
        if not (
            math.isfinite(x) and math.isfinite(y) and math.isfinite(clearance_m)
        ):
            return False
        r_clear = max(0.0, float(clearance_m))
        ns = cls._node_size
        max_x = cls._cols * ns
        max_y = cls._rows * ns

        # Require full swept footprint to stay within grid boundaries
        if (
            x - r_clear < 0.0
            or y - r_clear < 0.0
            or x + r_clear > max_x
            or y + r_clear > max_y
        ):
            return False

        eps = 1e-7
        c0 = int(math.floor((x - r_clear + eps) / ns))
        c1 = int(math.floor((x + r_clear - eps) / ns))
        r0 = int(math.floor((y - r_clear + eps) / ns))
        r1 = int(math.floor((y + r_clear - eps) / ns))

        if r0 < 0 or r1 >= cls._rows or c0 < 0 or c1 >= cls._cols:
            return False

        for r in range(r0, r1 + 1):
            row_cells = cls._grid[r]
            ry0 = r * ns
            ry1 = (r + 1) * ns
            cy = max(ry0, min(y, ry1))
            dy = y - cy
            for c in range(c0, c1 + 1):
                if row_cells[c]:
                    cx0 = c * ns
                    cx1 = (c + 1) * ns
                    cx = max(cx0, min(x, cx1))
                    if math.hypot(x - cx, dy) < r_clear - eps:
                        return False
        return True

    @classmethod
    def _get_inflated_free_grid(
        cls, clearance_m: float = DEFAULT_CLEARANCE_M
    ) -> List[List[bool]]:
        key = round(max(0.0, float(clearance_m)), 4)
        if key not in cls._clearance_cache:
            ns = cls._node_size
            grid_ok = [
                [
                    cls.is_footprint_clear((c + 0.5) * ns, (r + 0.5) * ns, key)
                    for c in range(cls._cols)
                ]
                for r in range(cls._rows)
            ]
            cls._clearance_cache[key] = grid_ok
        return cls._clearance_cache[key]

    @classmethod
    def is_segment_clear(
        cls,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        clearance_m: float = DEFAULT_CLEARANCE_M,
    ) -> bool:
        """
        Conservative swept-footprint collision check along the line segment
        from (x0, y0) to (x1, y1).
        """
        if not cls.is_map_available():
            return False
        if not (
            cls.is_footprint_clear(x0, y0, clearance_m)
            and cls.is_footprint_clear(x1, y1, clearance_m)
        ):
            return False

        dist = math.hypot(x1 - x0, y1 - y0)
        if dist <= 1e-6:
            return True

        steps = max(2, int(math.ceil(dist / cls.SEGMENT_SAMPLE_STEP_M)))
        for i in range(1, steps):
            t = i / steps
            px = x0 + (x1 - x0) * t
            py = y0 + (y1 - y0) * t
            if not cls.is_footprint_clear(px, py, clearance_m):
                return False
        return True

    @classmethod
    def is_route_clear(
        cls,
        start_x: float,
        start_y: float,
        waypoints: Optional[List[Tuple[float, float]]],
        clearance_m: float = DEFAULT_CLEARANCE_M,
    ) -> bool:
        """Verify that every consecutive segment of a planned route is collision-free."""
        if not waypoints or not cls.is_map_available():
            return False
        curr_x, curr_y = start_x, start_y
        for wx, wy in waypoints:
            if not cls.is_segment_clear(curr_x, curr_y, wx, wy, clearance_m):
                return False
            curr_x, curr_y = wx, wy
        return True

    @classmethod
    def plan_waypoints(
        cls,
        start_x: float,
        start_y: float,
        goal_x: float,
        goal_y: float,
        clearance_m: float = DEFAULT_CLEARANCE_M,
    ) -> Optional[List[Tuple[float, float]]]:
        """Plan waypoints."""
        if not cls.is_map_available():
            return None

        if not (
            cls.is_footprint_clear(start_x, start_y, clearance_m)
            and cls.is_footprint_clear(goal_x, goal_y, clearance_m)
        ):
            return None

        # Fast path: if straight line is completely clear for the swept footprint
        if cls.is_segment_clear(start_x, start_y, goal_x, goal_y, clearance_m):
            return [(goal_x, goal_y)]

        ns = cls._node_size
        free_grid = cls._get_inflated_free_grid(clearance_m)

        sc = max(0, min(cls._cols - 1, int(start_x / ns)))
        sr = max(0, min(cls._rows - 1, int(start_y / ns)))
        gc = max(0, min(cls._cols - 1, int(goal_x / ns)))
        gr = max(0, min(cls._rows - 1, int(goal_y / ns)))

        # If start/goal cell centers are slightly offset from start/goal, find nearest clear cell
        start_cell = cls._find_nearest_reachable_cell(
            start_x, start_y, sr, sc, free_grid, clearance_m
        )
        goal_cell = cls._find_nearest_reachable_cell(
            goal_x, goal_y, gr, gc, free_grid, clearance_m
        )
        if start_cell is None or goal_cell is None:
            return None

        sr, sc = start_cell
        gr, gc = goal_cell

        open_heap: List[Tuple[float, Tuple[int, int]]] = [(0.0, (sr, sc))]
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {(sr, sc): 0.0}
        neighbors = [
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)),
            (1, 1, math.sqrt(2.0)),
        ]

        found = False
        while open_heap:
            _f, current = heapq.heappop(open_heap)
            if current == (gr, gc):
                found = True
                break
            cr, cc = current
            for dr, dc, step_cost in neighbors:
                nr, nc = cr + dr, cc + dc
                if nr < 0 or nr >= cls._rows or nc < 0 or nc >= cls._cols:
                    continue
                if not free_grid[nr][nc]:
                    continue
                # Safe diagonal move requirement: both cardinal neighbors must also be clear!
                if dr != 0 and dc != 0:
                    if not (free_grid[cr + dr][cc] and free_grid[cr][cc + dc]):
                        continue
                    if not cls.is_segment_clear(
                        (cc + 0.5) * ns,
                        (cr + 0.5) * ns,
                        (nc + 0.5) * ns,
                        (nr + 0.5) * ns,
                        clearance_m,
                    ):
                        continue

                tentative_g = g_score[current] + step_cost
                if tentative_g < g_score.get((nr, nc), 1e9):
                    came_from[(nr, nc)] = current
                    g_score[(nr, nc)] = tentative_g
                    h = math.hypot(gr - nr, gc - nc)
                    heapq.heappush(open_heap, (tentative_g + h, (nr, nc)))

        if not found:
            return None

        # Reconstruct dense cell-center chain
        cells: List[Tuple[int, int]] = []
        curr = (gr, gc)
        while curr != (sr, sc):
            cells.append(curr)
            curr = came_from[curr]
        cells.append((sr, sc))
        cells.reverse()

        raw_points: List[Tuple[float, float]] = [
            ((c + 0.5) * ns, (r + 0.5) * ns) for r, c in cells
        ]
        raw_points.append((goal_x, goal_y))

        # Validated line-of-sight string-pulling simplification
        waypoints: List[Tuple[float, float]] = []
        anchor_x, anchor_y = start_x, start_y
        idx = 0
        n_pts = len(raw_points)
        while idx < n_pts:
            # Find the furthest point reachable from (anchor_x, anchor_y) via a clear swept segment
            furthest = idx
            for cand in range(n_pts - 1, idx, -1):
                cx, cy = raw_points[cand]
                if cls.is_segment_clear(anchor_x, anchor_y, cx, cy, clearance_m):
                    furthest = cand
                    break
            wx, wy = raw_points[furthest]
            if math.hypot(wx - anchor_x, wy - anchor_y) > 1e-4 or furthest == n_pts - 1:
                if not cls.is_segment_clear(anchor_x, anchor_y, wx, wy, clearance_m):
                    return None
                waypoints.append((round(wx, 4), round(wy, 4)))
                anchor_x, anchor_y = waypoints[-1]
            idx = furthest + 1

        if not waypoints:
            waypoints.append((goal_x, goal_y))

        # Final post-simplification validation of the complete swept footprint along all segments
        if not cls.is_route_clear(start_x, start_y, waypoints, clearance_m):
            return None

        return waypoints

    @classmethod
    def _find_nearest_reachable_cell(
        cls,
        px: float,
        py: float,
        base_r: int,
        base_c: int,
        free_grid: List[List[bool]],
        clearance_m: float,
    ) -> Optional[Tuple[int, int]]:
        ns = cls._node_size
        best_cell: Optional[Tuple[int, int]] = None
        best_dist = 1e9
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                r, c = base_r + dr, base_c + dc
                if 0 <= r < cls._rows and 0 <= c < cls._cols and free_grid[r][c]:
                    cx, cy = (c + 0.5) * ns, (r + 0.5) * ns
                    if cls.is_segment_clear(px, py, cx, cy, clearance_m):
                        d = math.hypot(cx - px, cy - py)
                        if d < best_dist:
                            best_dist = d
                            best_cell = (r, c)
        return best_cell

    @classmethod
    def find_best_shooting_pose(
        cls,
        start_pose: Pose2d,
        start_heading_deg: float,
        alliance: wpilib.DriverStation.Alliance,
    ) -> Pose2d:
        """Find the closest collision-free shooting pose on the Hub arc."""
        is_red = alliance == wpilib.DriverStation.Alliance.kRed
        default_pose = (
            FieldConstants.RED_SHOOT_POSE
            if is_red
            else FieldConstants.BLUE_SHOOT_POSE
        )
        if not cls.is_map_available():
            return default_pose

        sx, sy = start_pose.X(), start_pose.Y()
        if math.hypot(sx - default_pose.X(), sy - default_pose.Y()) <= 0.45:
            return default_pose

        hub_pose = FieldConstants.RED_HUB if is_red else FieldConstants.BLUE_HUB
        hx, hy = hub_pose.X(), hub_pose.Y()
        dist_to_hub = math.hypot(sx - hx, sy - hy)
        base_ang_rad = math.atan2(sy - hy, sx - hx)

        # 1. If the robot is ALREADY inside the sweet-spot shooting ring (1.70m - 3.15m)
        # with full bumper & rotation sweep clearance, pivot & shoot right in place!
        if 1.70 <= dist_to_hub <= 3.15 and cls.is_footprint_clear(sx, sy):
            aim_deg = math.degrees(base_ang_rad)
            if not cls.does_oriented_bumper_collide(
                sx,
                sy,
                aim_deg,
                margin_m=DriveConstants.BUMPER_SAFETY_MARGIN_METERS,
            ) and cls.is_rotation_sweep_clear(
                sx,
                sy,
                start_heading_deg,
                aim_deg,
                margin_m=DriveConstants.BUMPER_SAFETY_MARGIN_METERS,
            ):
                return Pose2d(sx, sy, Rotation2d.fromDegrees(aim_deg))

        # 2. Evaluate candidate poses along the 2.08m / 2.35m / 2.65m radial shooting rings around the Hub
        best_pose = default_pose
        best_cost = 1e9

        candidates: List[Tuple[float, float, float]] = [
            (
                default_pose.X(),
                default_pose.Y(),
                default_pose.rotation().degrees(),
            )
        ]
        for radius_m in (2.08, 2.35, 2.65):
            for offset_deg in (
                0.0,
                18.0,
                -18.0,
                36.0,
                -36.0,
                54.0,
                -54.0,
                72.0,
                -72.0,
                90.0,
                -90.0,
            ):
                ang_rad = base_ang_rad + math.radians(offset_deg)
                cx = round(hx + radius_m * math.cos(ang_rad), 3)
                cy = round(hy + radius_m * math.sin(ang_rad), 3)
                aim_deg = round(math.degrees(ang_rad), 1)
                candidates.append((cx, cy, aim_deg))

        for cx, cy, aim_deg in candidates:
            if not cls.is_footprint_clear(cx, cy):
                continue
            if cls.does_oriented_bumper_collide(
                cx,
                cy,
                aim_deg,
                margin_m=DriveConstants.BUMPER_SAFETY_MARGIN_METERS,
            ):
                continue
            if not cls.is_rotation_sweep_clear(
                cx,
                cy,
                start_heading_deg,
                aim_deg,
                margin_m=DriveConstants.BUMPER_SAFETY_MARGIN_METERS,
            ):
                continue
            wps = cls.plan_waypoints(sx, sy, cx, cy)
            if not wps:
                continue
            # Sum actual path distance along planned waypoints + turn penalty
            path_len = 0.0
            px, py = sx, sy
            for wx, wy in wps:
                path_len += math.hypot(wx - px, wy - py)
                px, py = wx, wy
            ang_diff = abs(((aim_deg - start_heading_deg + 180.0) % 360.0) - 180.0)
            cost = path_len + 0.003 * ang_diff
            if cost < best_cost:
                best_cost = cost
                best_pose = Pose2d(cx, cy, Rotation2d.fromDegrees(aim_deg))

        return best_pose


class CollectObservedBallCommand(commands2.Command):
    """Drives toward a visible Fuel ball while running intake until pickup is confirmed."""

    MAX_PICKUP_CONFIRM_TICKS = 5
    CLOSE_DISAPPEARANCE_DISTANCE_M = 0.85

    def __init__(
        self,
        drive: DriveSubsystem,
        fuel: FuelSubsystem,
        camera: CameraSubsystem,
        supervisor: ControlSupervisor,
        timeout_seconds: float = 4.0,
        is_substage: bool = False,
        initial_track_id: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.drive = drive
        self.fuel = fuel
        self.camera = camera
        self.supervisor = supervisor
        self.timeout_seconds = timeout_seconds
        self.is_substage = is_substage
        self.initial_track_id = initial_track_id
        self.addRequirements(drive, fuel)

        self._timer = wpilib.Timer()
        self._initial_acquired = 0
        self._locked_track_id: Optional[int] = initial_track_id
        self._last_seen_distance_m: float = 99.0
        self._pickup_confirm_ticks: int = 0
        self.outcome: ActionOutcome = ActionOutcome.NONE

    def initialize(self) -> None:
        self._timer.restart()
        self.fuel._hopper_polled_in_periodic = False
        self._initial_acquired = self.fuel.get_confirmed_pickup_count()
        self._locked_track_id = self.initial_track_id
        self._last_seen_distance_m = 99.0
        self._pickup_confirm_ticks = 0
        self.outcome = ActionOutcome.RUNNING
        self.supervisor.current_task = "Collect Observed Fuel Ball"
        self.supervisor.wait_or_stop_reason = "Searching camera FOV for Fuel ball..."

    def execute(self) -> None:
        if self.outcome != ActionOutcome.RUNNING:
            return

        if not self.drive.is_pose_estimate_healthy():
            self.drive.stop()
            self.fuel.stop()
            self.outcome = ActionOutcome.SENSOR_FAULT
            self.supervisor.report_command_outcome(
                ActionOutcome.SENSOR_FAULT,
                "Stopped: Robot pose estimate is invalid",
                "Collect Aborted (Pose Fault)",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        # 1. Ensure hardware hopper sensor is polled once this tick, then check unified
        # confirmed pickup contract FIRST so acquiring the last visible floor ball never
        # misclassifies its disappearance as TARGET_LOST!
        if self.fuel._hopper_polled_in_periodic:
            self.fuel._hopper_polled_in_periodic = False
        else:
            self.fuel.poll_hopper_sensor()
        if self.fuel.get_confirmed_pickup_count() > self._initial_acquired:
            self.camera.forget_observed_ball(self._locked_track_id)
            self.drive.stop()
            self.fuel.stop()
            self.outcome = ActionOutcome.SUCCEEDED
            self.supervisor.report_command_outcome(
                ActionOutcome.SUCCEEDED,
                f"Pickup confirmed (Inventory: {self.fuel.estimated_balls} balls)",
                "Collect Succeeded",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        # 2. Check route block fault
        if self.supervisor.route_blocked_fault:
            self.drive.stop()
            self.fuel.stop()
            self.outcome = ActionOutcome.BLOCKED
            self.supervisor.report_command_outcome(
                ActionOutcome.BLOCKED,
                "Stopped: Route Blocked ahead of intake",
                "Collect Aborted (Blocked)",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        # 3. Query locked target track_id if already locked, else acquire initial lock
        target: Optional[ObservedFuelTarget] = self.camera.get_fuel_target_by_id(
            self._locked_track_id
        )
        if target is None or target.confidence < 0.45:
            # If a hopper pickup debounce sample is already pending, or a locked close ball
            # just disappeared at the intake mouth, hold position while keeping intake active
            # for a bounded window so the 2-tick sensor debounce can complete cleanly.
            awaiting_pickup_debounce = self.fuel.is_pickup_candidate_pending() or (
                self._locked_track_id is not None
                and self._last_seen_distance_m <= self.CLOSE_DISAPPEARANCE_DISTANCE_M
            )
            if (
                awaiting_pickup_debounce
                and self._pickup_confirm_ticks < self.MAX_PICKUP_CONFIRM_TICKS
            ):
                self._pickup_confirm_ticks += 1
                self.drive.stop()
                self.fuel.set_intake_launcher_roller(
                    FuelConstants.INTAKE_INTAKING_PERCENT
                )
                self.fuel.set_feeder_roller(FuelConstants.INDEXER_INTAKING_PERCENT)
                self.supervisor.wait_or_stop_reason = (
                    f"Awaiting hopper pickup confirmation "
                    f"({self._pickup_confirm_ticks}/{self.MAX_PICKUP_CONFIRM_TICKS})..."
                )
                if self._timer.hasElapsed(self.timeout_seconds):
                    self.drive.stop()
                    self.fuel.stop()
                    self.outcome = ActionOutcome.TIMED_OUT
                    self.supervisor.report_command_outcome(
                        ActionOutcome.TIMED_OUT,
                        "Stopped: Approach timed out without pickup confirmation",
                        "Collect Timed Out",
                        source_command=self,
                        is_substage=self.is_substage,
                    )
                return

            self.drive.stop()
            self.fuel.stop()
            self.outcome = ActionOutcome.TARGET_LOST
            self.supervisor.report_command_outcome(
                ActionOutcome.TARGET_LOST,
                "Stopped: Locked Fuel target lost or camera observation stale",
                "Collect Aborted (Target Lost)",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        if self._locked_track_id is None:
            self._locked_track_id = target.track_id
        self._last_seen_distance_m = target.distance_m
        self._pickup_confirm_ticks = 0

        self.supervisor.wait_or_stop_reason = (
            f"Approaching Ball #{target.track_id} "
            f"({target.distance_m:.2f}m, {target.bearing_deg:+.1f}°, conf={int(target.confidence*100)}%)"
        )

        # Steer toward locked ball bearing with PD angular-rate damping, proactive
        # stopping-distance & swept-bumper NavGrid clearance guard, and intake rollers
        pose = self.drive.get_pose()
        heading_deg = self.drive.get_heading()
        heading_rad = math.radians(heading_deg)
        # Conservative stopping distance d_stop = v^2 / (2 * a_brake) + v * dt_latency + margin
        # so high-speed ball approaches brake before coasting out of the NavGrid safe envelope.
        speed_mps = max(0.0, abs(self.drive.get_linear_speed_mps()))
        stop_lookahead_m = (
            (speed_mps * speed_mps) / (2.0 * 3.0)
            + speed_mps * 0.14
            + 0.24
        )
        # Intake roller sits 0.42 m forward of robot center with 0.48 m capture radius (~0.90 m total reach).
        needed_travel_m = max(0.0, target.distance_m - 0.78)

        look_x = pose.X() + 0.26 * math.cos(heading_rad)
        look_y = pose.Y() + 0.26 * math.sin(heading_rad)
        currently_swept_clear = (
            NavGridPlanner.is_map_available()
            and NavGridPlanner.is_footprint_clear(
                pose.X(), pose.Y(), clearance_m=NavGridPlanner.DEFAULT_CLEARANCE_M
            )
        )

        # Check whether advancing toward the ball would violate oriented bumper clearance
        # or coast the robot out of the conservative 0.6864 m NavGrid planning envelope.
        bumper_lookahead_hit = (
            NavGridPlanner.is_map_available()
            and target.distance_m > 0.60
            and NavGridPlanner.does_oriented_bumper_collide(
                look_x, look_y, heading_deg, margin_m=0.02
            )
            and abs(target.bearing_deg) < 12.0
        )
        target_ray_rad = heading_rad + math.radians(target.bearing_deg)
        envelope_lookahead_hit = False
        if currently_swept_clear and needed_travel_m > 0.02:
            # 1. Verify the straight-line segment to the pickup stand-off pose stays inside the 0.6864 m envelope
            standoff_d = max(0.08, needed_travel_m)
            tx = pose.X() + standoff_d * math.cos(target_ray_rad)
            ty = pose.Y() + standoff_d * math.sin(target_ray_rad)
            if not NavGridPlanner.is_segment_clear(
                pose.X(),
                pose.Y(),
                tx,
                ty,
                clearance_m=NavGridPlanner.DEFAULT_CLEARANCE_M,
            ):
                envelope_lookahead_hit = True
            # 2. If moving at speed toward the target, also verify stopping distance along target_ray_rad
            elif speed_mps > 0.35 and abs(target.bearing_deg) < 12.0:
                stop_check_d = min(needed_travel_m + 0.12, stop_lookahead_m)
                sx = pose.X() + stop_check_d * math.cos(target_ray_rad)
                sy = pose.Y() + stop_check_d * math.sin(target_ray_rad)
                if not NavGridPlanner.is_footprint_clear(
                    sx, sy, clearance_m=NavGridPlanner.DEFAULT_CLEARANCE_M
                ):
                    envelope_lookahead_hit = True

        lookahead_blocked = bumper_lookahead_hit or envelope_lookahead_hit
        if lookahead_blocked:
            self.drive.stop()
            self.fuel.stop()
            self.outcome = ActionOutcome.BLOCKED
            self.supervisor.report_command_outcome(
                ActionOutcome.BLOCKED,
                "Stopped: Bumper lookahead guard prevented obstacle collision during ball approach",
                "Collect Aborted (Obstacle Guard)",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        omega_dps = self.drive.get_angular_velocity_dps()
        turn_cmd = max(
            -0.40,
            min(0.40, target.bearing_deg * 0.016 - omega_dps * 0.0018),
        )
        step_d = max(0.18, min(needed_travel_m + 0.10, stop_lookahead_m))
        heading_step_clear = (
            not currently_swept_clear
            or (
                needed_travel_m > 0.02
                and NavGridPlanner.is_segment_clear(
                    pose.X(),
                    pose.Y(),
                    pose.X() + step_d * math.cos(heading_rad),
                    pose.Y() + step_d * math.sin(heading_rad),
                    clearance_m=NavGridPlanner.DEFAULT_CLEARANCE_M,
                )
            )
        )
        if (
            not lookahead_blocked
            and heading_step_clear
            and abs(target.bearing_deg) < 32.0
        ):
            far_x = pose.X() + 0.68 * math.cos(heading_rad)
            far_y = pose.Y() + 0.68 * math.sin(heading_rad)
            near_boundary = currently_swept_clear and not NavGridPlanner.is_footprint_clear(
                far_x, far_y, clearance_m=NavGridPlanner.DEFAULT_CLEARANCE_M + 0.05
            )
            base_fwd = (
                0.30
                if near_boundary
                else (0.54 if target.distance_m > 0.90 else 0.45)
            )
            fwd_cmd = base_fwd * max(
                0.50, math.cos(math.radians(target.bearing_deg))
            )
        else:
            fwd_cmd = 0.0
        self.drive.drive(fwd_cmd, turn_cmd)
        self.fuel.set_intake_launcher_roller(FuelConstants.INTAKE_INTAKING_PERCENT)
        self.fuel.set_feeder_roller(FuelConstants.INDEXER_INTAKING_PERCENT)

        # Check again if pickup occurred during this tick
        if self.fuel.get_confirmed_pickup_count() > self._initial_acquired:
            self.camera.forget_observed_ball(self._locked_track_id)
            self.drive.stop()
            self.fuel.stop()
            self.outcome = ActionOutcome.SUCCEEDED
            self.supervisor.report_command_outcome(
                ActionOutcome.SUCCEEDED,
                f"Pickup confirmed (Inventory: {self.fuel.estimated_balls} balls)",
                "Collect Succeeded",
                source_command=self,
                is_substage=self.is_substage,
            )
        elif self._timer.hasElapsed(self.timeout_seconds):
            self.drive.stop()
            self.fuel.stop()
            self.outcome = ActionOutcome.TIMED_OUT
            self.supervisor.report_command_outcome(
                ActionOutcome.TIMED_OUT,
                "Stopped: Approach timed out without pickup confirmation",
                "Collect Timed Out",
                source_command=self,
                is_substage=self.is_substage,
            )

    def isFinished(self) -> bool:
        return self.outcome != ActionOutcome.RUNNING

    def end(self, interrupted: bool) -> None:
        self.drive.stop()
        self.fuel.stop()
        if interrupted and self.outcome == ActionOutcome.RUNNING:
            self.outcome = ActionOutcome.CANCELLED


class ValidatedAimAndShootCommand(commands2.Command):
    """Aligns the rear shooter to the Hub, spins up to target RPM, and feeds once settled."""

    def __init__(
        self,
        drive: DriveSubsystem,
        fuel: FuelSubsystem,
        supervisor: ControlSupervisor,
        timeout_seconds: float = 5.0,
        is_substage: bool = False,
    ) -> None:
        super().__init__()
        self.drive = drive
        self.fuel = fuel
        self.supervisor = supervisor
        self.timeout_seconds = timeout_seconds
        self.is_substage = is_substage
        self.addRequirements(drive, fuel)

        self._timer = wpilib.Timer()
        self._active_shot_elapsed_s: float = 0.0
        self._rpm_unready_elapsed_s: float = 0.0
        self._last_exec_fpga_time: Optional[float] = None
        self.waiting_for_active_hub: bool = False
        self._initial_shots = 0
        self._balls_to_shoot = 1
        self.outcome: ActionOutcome = ActionOutcome.NONE

    def initialize(self) -> None:
        self._timer.restart()
        self._active_shot_elapsed_s = 0.0
        self._rpm_unready_elapsed_s = 0.0
        self._last_exec_fpga_time = wpilib.Timer.getFPGATimestamp()
        self.waiting_for_active_hub = False
        self._initial_shots = self.fuel.shots_fired
        self._balls_to_shoot = max(1, self.fuel.estimated_balls)
        self.outcome = ActionOutcome.RUNNING
        self.supervisor.current_task = "Aim & Shoot at Hub"
        self.supervisor.wait_or_stop_reason = (
            "Aligning with Hub & spinning up flywheel..."
        )
        self.fuel.set_shooter_rpm(FuelConstants.LAUNCHING_LAUNCHER_RPM)

    def execute(self) -> None:
        if self.outcome != ActionOutcome.RUNNING:
            return

        # 0. Verify pose estimate health
        if not self.drive.is_pose_estimate_healthy():
            self.drive.stop()
            self.fuel.stop()
            self.outcome = ActionOutcome.SENSOR_FAULT
            self.supervisor.report_command_outcome(
                ActionOutcome.SENSOR_FAULT,
                "Stopped: Robot pose estimate is invalid; cannot aim safely",
                "Shoot Aborted (Pose Fault)",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        # 1. Verify alliance is known
        alliance = wpilib.DriverStation.getAlliance()
        if alliance not in (
            wpilib.DriverStation.Alliance.kBlue,
            wpilib.DriverStation.Alliance.kRed,
        ):
            self.drive.stop()
            self.fuel.stop()
            self.outcome = ActionOutcome.SENSOR_FAULT
            self.supervisor.report_command_outcome(
                ActionOutcome.SENSOR_FAULT,
                "Stopped: Alliance is unknown; cannot select target Hub",
                "Shoot Aborted (Alliance Unknown)",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        # 2. Check range to alliance Hub from estimated pose
        est_pose = self.drive.get_pose()
        hub_pose = (
            FieldConstants.RED_HUB
            if alliance == wpilib.DriverStation.Alliance.kRed
            else FieldConstants.BLUE_HUB
        )
        dist_to_hub = math.hypot(
            hub_pose.X() - est_pose.X(), hub_pose.Y() - est_pose.Y()
        )
        in_range = (
            FuelConstants.MIN_SHOOT_DISTANCE_M
            <= dist_to_hub
            <= FuelConstants.MAX_SHOOT_DISTANCE_M
        )

        # 3. Check if alliance Hub is currently ACTIVE
        match_snap = MatchStatusPublisher.compute_snapshot(alliance=alliance)
        hub_active = match_snap.is_hub_active

        self.fuel.set_shooter_rpm(FuelConstants.LAUNCHING_LAUNCHER_RPM)

        # 4. Align rear shooter with Hub using field-relative heading + PD angular damping
        align_err = self.drive.get_hub_alignment_error_deg()
        omega_dps = self.drive.get_angular_velocity_dps()
        aligned = abs(align_err) <= FuelConstants.MAX_SHOOT_ALIGNMENT_ERROR_DEG
        if not aligned or abs(omega_dps) > FuelConstants.MAX_SHOOT_ANGULAR_SPEED_DPS:
            turn_cmd = max(
                -0.35,
                min(0.35, align_err * 0.016 - omega_dps * 0.0018),
            )
            self.drive.drive(0.0, turn_cmd)
        else:
            self.drive.stop()

        # 5. Check full readiness gate before feeding
        rpm_ready = self.fuel.is_shooter_sustained_ready(
            FuelConstants.LAUNCHING_LAUNCHER_RPM, FuelConstants.LAUNCHING_RPM_TOLERANCE
        )
        linear_settled = (
            self.drive.get_linear_speed_mps() <= FuelConstants.MAX_SHOOT_ROBOT_SPEED_MPS
        )
        angular_settled = (
            abs(self.drive.get_angular_velocity_dps())
            <= FuelConstants.MAX_SHOOT_ANGULAR_SPEED_DPS
        )
        settled = linear_settled and angular_settled

        # Normal scheduled Hub shift inactivity is a nonterminal wait when in valid range.
        # Inactive-Hub waiting time is completely excluded from both active-shot and
        # RPM-unready timeout accumulators so multi-ball post-wait RPM recovery never faults.
        now_fpga = wpilib.Timer.getFPGATimestamp()
        if self._last_exec_fpga_time is None:
            dt = DriveSubsystem.SIM_DT
        else:
            dt = max(DriveSubsystem.SIM_DT, now_fpga - self._last_exec_fpga_time)
        self._last_exec_fpga_time = now_fpga

        scheduled_hub_wait = in_range and match_snap.time_valid and not hub_active
        self.waiting_for_active_hub = scheduled_hub_wait
        if scheduled_hub_wait:
            self._rpm_unready_elapsed_s = 0.0
        else:
            self._active_shot_elapsed_s += dt
            if rpm_ready:
                self._rpm_unready_elapsed_s = 0.0
            else:
                self._rpm_unready_elapsed_s += dt

        if aligned and rpm_ready and settled and in_range and hub_active:
            self.supervisor.wait_or_stop_reason = (
                f"Firing! (RPM={int(self.fuel.get_left_rpm())}, err={align_err:+.1f}°, dist={dist_to_hub:.2f}m)"
            )
            self.fuel.set_feeder_roller(FuelConstants.INDEXER_LAUNCHING_PERCENT)
        else:
            self.fuel.set_feeder_roller(0.0)
            reasons = []
            if not hub_active:
                reasons.append(f"Hub {match_snap.hub_status} (Shift Wait)")
            if not in_range:
                reasons.append(f"Out of range ({dist_to_hub:.2f}m)")
            if not aligned:
                reasons.append(f"Aim error {align_err:+.1f}°")
            if not rpm_ready:
                cur_rpm = int(self.fuel.get_left_rpm())
                tgt_rpm = int(FuelConstants.LAUNCHING_LAUNCHER_RPM)
                if (
                    abs(self.fuel.get_left_rpm() - FuelConstants.LAUNCHING_LAUNCHER_RPM)
                    <= FuelConstants.LAUNCHING_RPM_TOLERANCE
                    and abs(
                        self.fuel.get_right_rpm() - FuelConstants.LAUNCHING_LAUNCHER_RPM
                    )
                    <= FuelConstants.LAUNCHING_RPM_TOLERANCE
                ):
                    reasons.append(
                        f"At speed ({cur_rpm} RPM) - checking 0.15s dwell"
                    )
                else:
                    reasons.append(f"Spinning up shooter ({cur_rpm}/{tgt_rpm} RPM)")
            if not settled:
                reasons.append("Chassis settling")
            self.supervisor.wait_or_stop_reason = "Waiting: " + ", ".join(reasons)

        shots_completed = self.fuel.shots_fired - self._initial_shots
        if shots_completed >= self._balls_to_shoot or (
            self.fuel.inventory_known and self.fuel.estimated_balls == 0 and shots_completed > 0
        ):
            self.outcome = ActionOutcome.SUCCEEDED
            self.supervisor.report_command_outcome(
                ActionOutcome.SUCCEEDED,
                f"All {shots_completed} ball(s) fired at validated RPM & heading",
                "Aim & Shoot Succeeded",
                source_command=self,
                is_substage=self.is_substage,
            )
        elif not scheduled_hub_wait and (
            self._active_shot_elapsed_s >= self.timeout_seconds
            or self._rpm_unready_elapsed_s >= self.timeout_seconds
        ):
            if not rpm_ready:
                self.outcome = ActionOutcome.SENSOR_FAULT
                self.supervisor.report_command_outcome(
                    ActionOutcome.SENSOR_FAULT,
                    f"Stopped: Shooter failed to reach 4000 RPM (stuck at {int(self.fuel.get_left_rpm())} RPM; feeder stayed inhibited)",
                    "Shoot Aborted (Shooter Weak)",
                    source_command=self,
                    is_substage=self.is_substage,
                )
            elif not hub_active or not in_range:
                self.outcome = ActionOutcome.BLOCKED
                self.supervisor.report_command_outcome(
                    ActionOutcome.BLOCKED,
                    f"Stopped: Shooting prohibited (Hub={match_snap.hub_status}, dist={dist_to_hub:.2f}m)",
                    "Shoot Aborted (Hub Inactive / Range)",
                    source_command=self,
                    is_substage=self.is_substage,
                )
            else:
                self.outcome = ActionOutcome.TIMED_OUT
                self.supervisor.report_command_outcome(
                    ActionOutcome.TIMED_OUT,
                    "Stopped: Aim & Shoot timed out before completing shots",
                    "Shoot Timed Out",
                    source_command=self,
                    is_substage=self.is_substage,
                )

    def isFinished(self) -> bool:
        return self.outcome != ActionOutcome.RUNNING

    def end(self, interrupted: bool) -> None:
        self.drive.stop()
        self.fuel.stop()
        if interrupted and self.outcome == ActionOutcome.RUNNING:
            self.outcome = ActionOutcome.CANCELLED


class NavigateToPoseCommand(commands2.Command):
    """Follows an A* waypoint path to target_pose and waits until position, heading, and speeds settle."""

    MAX_SETTLED_LINEAR_MPS = 0.20
    MAX_SETTLED_ANGULAR_DPS = 15.0
    ARRIVAL_DWELL_SECONDS = 0.06  # 3 consecutive 20ms ticks settled at pose & heading

    def __init__(
        self,
        drive: DriveSubsystem,
        supervisor: ControlSupervisor,
        target_pose: Pose2d,
        task_label: str = "Navigate to Pose",
        timeout_seconds: float = 5.0,
        position_tolerance_m: float = 0.28,
        angle_tolerance_deg: float = 5.0,
        is_substage: bool = False,
        required_dwell_seconds: Optional[float] = None,
        pre_spin_fuel: Optional[FuelSubsystem] = None,
    ) -> None:
        super().__init__()
        self.drive = drive
        self.supervisor = supervisor
        self.target_pose = target_pose
        self.task_label = task_label
        self.timeout_seconds = timeout_seconds
        self.position_tolerance_m = position_tolerance_m
        self.angle_tolerance_deg = angle_tolerance_deg
        self.is_substage = is_substage
        self.pre_spin_fuel = pre_spin_fuel
        self.required_dwell_seconds = (
            self.ARRIVAL_DWELL_SECONDS
            if required_dwell_seconds is None
            else float(required_dwell_seconds)
        )
        self.addRequirements(drive)

        self._timer = wpilib.Timer()
        self._waypoints: List[Tuple[float, float]] = []
        self._wp_index: int = 0
        self._last_progress_pose: Optional[Pose2d] = None
        self._last_progress_time: float = 0.0
        self._settled_dwell_s: float = 0.0
        self.outcome: ActionOutcome = ActionOutcome.NONE

    def initialize(self) -> None:
        self._timer.restart()
        self._settled_dwell_s = 0.0
        self.outcome = ActionOutcome.RUNNING
        self.supervisor.current_task = self.task_label

        if not self.drive.is_pose_estimate_healthy():
            self._waypoints = []
            self.drive.stop()
            self.outcome = ActionOutcome.SENSOR_FAULT
            self.supervisor.report_command_outcome(
                ActionOutcome.SENSOR_FAULT,
                f"Stopped: Invalid robot pose estimate before {self.task_label}",
                f"{self.task_label} Pose Fault",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        if not NavGridPlanner.is_map_available():
            self._waypoints = []
            self.drive.stop()
            self.outcome = ActionOutcome.BLOCKED
            self.supervisor.report_command_outcome(
                ActionOutcome.BLOCKED,
                f"Stopped: NavGrid map is missing or corrupt for {self.task_label}",
                f"{self.task_label} Map Unavailable",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        start_pose = self.drive.get_pose()
        self._last_progress_pose = start_pose
        self._last_progress_time = 0.0

        start_heading_deg = self.drive.get_heading()
        target_heading_deg = self.target_pose.rotation().degrees()

        # Verify complete oriented bumper + safety margin clearance at start, target, and rotation sweep
        if (
            NavGridPlanner.does_oriented_bumper_collide(
                start_pose.X(),
                start_pose.Y(),
                start_heading_deg,
                margin_m=DriveConstants.BUMPER_SAFETY_MARGIN_METERS,
            )
            or NavGridPlanner.does_oriented_bumper_collide(
                self.target_pose.X(),
                self.target_pose.Y(),
                target_heading_deg,
                margin_m=DriveConstants.BUMPER_SAFETY_MARGIN_METERS,
            )
            or not NavGridPlanner.is_rotation_sweep_clear(
                self.target_pose.X(),
                self.target_pose.Y(),
                start_heading_deg,
                target_heading_deg,
                margin_m=DriveConstants.BUMPER_SAFETY_MARGIN_METERS,
            )
        ):
            self._waypoints = []
            self.drive.stop()
            self.outcome = ActionOutcome.BLOCKED
            self.supervisor.report_command_outcome(
                ActionOutcome.BLOCKED,
                f"Stopped: Oriented bumper footprint or rotation sweep at ({self.target_pose.X():.2f}m, {self.target_pose.Y():.2f}m, {target_heading_deg:.0f}°) collides with obstacle",
                f"{self.task_label} Blocked",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        planned = NavGridPlanner.plan_waypoints(
            start_pose.X(),
            start_pose.Y(),
            self.target_pose.X(),
            self.target_pose.Y(),
            clearance_m=NavGridPlanner.DEFAULT_CLEARANCE_M,
        )
        if planned is None:
            self._waypoints = []
            self.drive.stop()
            self.outcome = ActionOutcome.BLOCKED
            self.supervisor.report_command_outcome(
                ActionOutcome.BLOCKED,
                f"Stopped: Route to ({self.target_pose.X():.2f}m, {self.target_pose.Y():.2f}m) is blocked or violates bumper clearance",
                f"{self.task_label} Blocked",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        first_wx, first_wy = planned[0]
        if math.hypot(first_wx - start_pose.X(), first_wy - start_pose.Y()) > self.position_tolerance_m:
            initial_seg_heading = math.degrees(
                math.atan2(first_wy - start_pose.Y(), first_wx - start_pose.X())
            )
            if not NavGridPlanner.is_rotation_sweep_clear(
                start_pose.X(),
                start_pose.Y(),
                start_heading_deg,
                initial_seg_heading,
                margin_m=DriveConstants.BUMPER_SAFETY_MARGIN_METERS,
            ):
                self._waypoints = []
                self.drive.stop()
                self.outcome = ActionOutcome.BLOCKED
                self.supervisor.report_command_outcome(
                    ActionOutcome.BLOCKED,
                    f"Stopped: Initial rotation sweep at ({start_pose.X():.2f}m, {start_pose.Y():.2f}m) violates bumper clearance",
                    f"{self.task_label} Blocked",
                    source_command=self,
                    is_substage=self.is_substage,
                )
                return

        self._waypoints = planned
        self._wp_index = 0
        self.supervisor.wait_or_stop_reason = (
            f"Navigating to ({self.target_pose.X():.2f}m, {self.target_pose.Y():.2f}m, "
            f"{self.target_pose.rotation().degrees():.0f}°) via {len(self._waypoints)} waypoint(s)"
        )

    def execute(self) -> None:
        if self.outcome != ActionOutcome.RUNNING:
            return

        if not self.drive.is_pose_estimate_healthy():
            self.drive.stop()
            self.outcome = ActionOutcome.SENSOR_FAULT
            self.supervisor.report_command_outcome(
                ActionOutcome.SENSOR_FAULT,
                f"Stopped: Pose estimate became invalid during {self.task_label}",
                f"{self.task_label} Pose Fault",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        if self.supervisor.route_blocked_fault or not NavGridPlanner.is_map_available():
            self.drive.stop()
            self.outcome = ActionOutcome.BLOCKED
            self.supervisor.report_command_outcome(
                ActionOutcome.BLOCKED,
                f"Stopped: Route blocked during {self.task_label}",
                f"{self.task_label} Blocked",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        pose = self.drive.get_pose()
        current_heading_deg = self.drive.get_heading()
        now_elapsed = self._timer.get()

        # Verify bumper footprint is collision-free at current pose & heading
        in_obstacle_collision = (
            not NavGridPlanner.is_footprint_clear(
                pose.X(),
                pose.Y(),
                clearance_m=DriveConstants.BUMPER_HALF_EXTENT_METERS,
            )
            or NavGridPlanner.does_oriented_bumper_collide(
                pose.X(), pose.Y(), current_heading_deg, margin_m=0.0
            )
        )
        if in_obstacle_collision:
            self.drive.stop()
            self.outcome = ActionOutcome.BLOCKED
            self.supervisor.report_command_outcome(
                ActionOutcome.BLOCKED,
                f"Stopped: Oriented bumper collided with obstacle during {self.task_label}",
                f"{self.task_label} Blocked",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        # Advance intermediate waypoints ONLY if the direct segment to the next waypoint
        # is verified collision-free for the full bumper footprint!
        while self._wp_index < len(self._waypoints) - 1:
            wx, wy = self._waypoints[self._wp_index]
            if math.hypot(wx - pose.X(), wy - pose.Y()) <= max(
                0.35, self.position_tolerance_m
            ):
                next_wx, next_wy = self._waypoints[self._wp_index + 1]
                if NavGridPlanner.is_segment_clear(
                    pose.X(), pose.Y(), next_wx, next_wy
                ):
                    self._wp_index += 1
                else:
                    break
            else:
                break

        goal_dx = self.target_pose.X() - pose.X()
        goal_dy = self.target_pose.Y() - pose.Y()
        goal_dist = math.hypot(goal_dx, goal_dy)

        if self.pre_spin_fuel is not None and goal_dist <= 2.8:
            self.pre_spin_fuel.set_shooter_rpm(FuelConstants.LAUNCHING_LAUNCHER_RPM)
            self.pre_spin_fuel.set_feeder_roller(0.0)

        target_rot_deg = self.target_pose.rotation().degrees()
        final_heading_err = (
            (target_rot_deg - current_heading_deg + 180.0) % 360.0
        ) - 180.0

        in_pos = goal_dist <= self.position_tolerance_m
        in_heading = abs(final_heading_err) <= self.angle_tolerance_deg
        linear_settled = (
            abs(self.drive.get_linear_speed_mps()) <= self.MAX_SETTLED_LINEAR_MPS
        )
        angular_settled = (
            abs(self.drive.get_angular_velocity_dps()) <= self.MAX_SETTLED_ANGULAR_DPS
        )

        # Require position, heading, linear speed, AND angular speed together for the arrival dwell!
        if in_pos and in_heading:
            self.drive.stop()
            if linear_settled and angular_settled:
                self._settled_dwell_s += DriveSubsystem.SIM_DT
                if self._settled_dwell_s >= self.required_dwell_seconds - 1e-6:
                    self.outcome = ActionOutcome.SUCCEEDED
                    self.supervisor.report_command_outcome(
                        ActionOutcome.SUCCEEDED,
                        f"Reached {self.task_label} pose & heading ({target_rot_deg:.0f}°) settled",
                        f"{self.task_label} Complete",
                        source_command=self,
                        is_substage=self.is_substage,
                    )
                    return
                self.supervisor.wait_or_stop_reason = (
                    f"Settling at {self.task_label} ({self._settled_dwell_s:.2f}s / {self.required_dwell_seconds:.2f}s)"
                )
            else:
                self._settled_dwell_s = 0.0
                self.supervisor.wait_or_stop_reason = (
                    f"Waiting for chassis to settle (v={self.drive.get_linear_speed_mps():.2f} m/s, "
                    f"omega={self.drive.get_angular_velocity_dps():.1f}°/s)"
                )
            if self._timer.hasElapsed(self.timeout_seconds):
                self.outcome = ActionOutcome.TIMED_OUT
                self.supervisor.report_command_outcome(
                    ActionOutcome.TIMED_OUT,
                    f"Stopped: {self.task_label} timed out while settling (omega={self.drive.get_angular_velocity_dps():.1f}°/s)",
                    f"{self.task_label} Timed Out",
                    source_command=self,
                    is_substage=self.is_substage,
                )
            return

        self._settled_dwell_s = 0.0

        # Progress / stall check while moving toward pose/heading
        if self._last_progress_pose is not None:
            moved_m = math.hypot(
                pose.X() - self._last_progress_pose.X(),
                pose.Y() - self._last_progress_pose.Y(),
            )
            turned_deg = abs(
                (
                    (
                        pose.rotation().degrees()
                        - self._last_progress_pose.rotation().degrees()
                        + 180.0
                    )
                    % 360.0
                )
                - 180.0
            )
            if moved_m >= 0.03 or turned_deg >= 3.0:
                self._last_progress_pose = pose
                self._last_progress_time = now_elapsed
            elif now_elapsed - self._last_progress_time >= 1.2:
                self.drive.stop()
                self.outcome = ActionOutcome.BLOCKED
                self.supervisor.report_command_outcome(
                    ActionOutcome.BLOCKED,
                    f"Stopped: Robot stalled / failed to make progress during {self.task_label}",
                    f"{self.task_label} Blocked (Stall)",
                    source_command=self,
                    is_substage=self.is_substage,
                )
                return

        if self._timer.hasElapsed(self.timeout_seconds):
            self.drive.stop()
            self.outcome = ActionOutcome.TIMED_OUT
            self.supervisor.report_command_outcome(
                ActionOutcome.TIMED_OUT,
                f"Stopped: {self.task_label} timed out (dist={goal_dist:.2f}m, heading_err={final_heading_err:+.1f}°)",
                f"{self.task_label} Timed Out",
                source_command=self,
                is_substage=self.is_substage,
            )
            return

        # If already within position tolerance and rotation sweep at current pose is clear, brake linear
        # speed first so the robot pivots cleanly in place without drifting sideways out of the corridor.
        omega_dps = self.drive.get_angular_velocity_dps()
        if in_pos and NavGridPlanner.is_rotation_sweep_clear(
            pose.X(),
            pose.Y(),
            current_heading_deg,
            target_rot_deg,
            margin_m=0.0,
        ):
            if abs(self.drive.get_linear_speed_mps()) > 0.35:
                self.drive.stop()
                self.supervisor.wait_or_stop_reason = (
                    f"Braking before arrival heading alignment (v={self.drive.get_linear_speed_mps():.2f} m/s)"
                )
                return
            turn_cmd = max(
                -0.35,
                min(0.35, final_heading_err * 0.016 - omega_dps * 0.0018),
            )
            self.drive.drive(0.0, turn_cmd)
            self.supervisor.wait_or_stop_reason = (
                f"Aligning arrival heading ({final_heading_err:+.1f}° to {target_rot_deg:.0f}°)"
            )
            return

        # Otherwise steer toward current waypoint with smooth cosine-scaled arc pursuit
        wx, wy = self._waypoints[self._wp_index]
        dx = wx - pose.X()
        dy = wy - pose.Y()
        wp_dist = math.hypot(dx, dy)
        desired_heading = math.degrees(math.atan2(dy, dx))
        heading_err = (
            (desired_heading - current_heading_deg + 180.0) % 360.0
        ) - 180.0

        turn_cmd = max(
            -0.44,
            min(0.44, heading_err * 0.017 - omega_dps * 0.0015),
        )
        head_rad = math.radians(current_heading_deg)
        look_x = pose.X() + 0.22 * math.cos(head_rad)
        look_y = pose.Y() + 0.22 * math.sin(head_rad)
        lookahead_clear = NavGridPlanner.is_footprint_clear(
            look_x, look_y, clearance_m=NavGridPlanner.DEFAULT_CLEARANCE_M
        )
        if abs(heading_err) < 20.0 or (lookahead_clear and abs(heading_err) < 32.0):
            base_fwd = max(0.24, min(0.68, wp_dist * 0.55))
            fwd_cmd = base_fwd * max(0.55, math.cos(math.radians(heading_err)))
        else:
            fwd_cmd = 0.0
        self.drive.drive(fwd_cmd, turn_cmd)

    def isFinished(self) -> bool:
        return self.outcome != ActionOutcome.RUNNING

    def end(self, interrupted: bool) -> None:
        self.drive.stop()
        if self.pre_spin_fuel is not None and (
            interrupted or self.outcome != ActionOutcome.SUCCEEDED
        ):
            self.pre_spin_fuel.stop()
        if interrupted and self.outcome == ActionOutcome.RUNNING:
            self.outcome = ActionOutcome.CANCELLED


class AutonomousCycleCommand(commands2.Command):
    """Loops collect -> navigate to Hub -> shoot, and switches to tower climb during Endgame."""

    CLIMB_STAGE_TIMEOUT_S = 4.5
    SEARCH_TURN_SPEED = 0.36
    SEARCH_REPOSITION_AFTER_S = 3.0

    BLUE_PATROL_POSES = (
        Pose2d(6.80, 2.10, Rotation2d.fromDegrees(20.0)),
        Pose2d(6.80, 5.95, Rotation2d.fromDegrees(-20.0)),
        Pose2d(2.55, 2.10, Rotation2d.fromDegrees(45.0)),
        Pose2d(2.55, 5.95, Rotation2d.fromDegrees(-45.0)),
    )
    RED_PATROL_POSES = (
        Pose2d(9.74, 2.10, Rotation2d.fromDegrees(160.0)),
        Pose2d(9.74, 5.95, Rotation2d.fromDegrees(-160.0)),
        Pose2d(14.00, 2.10, Rotation2d.fromDegrees(135.0)),
        Pose2d(14.00, 5.95, Rotation2d.fromDegrees(-135.0)),
    )

    def __init__(
        self,
        drive: DriveSubsystem,
        fuel: FuelSubsystem,
        climber: ClimberSubsystem,
        camera: CameraSubsystem,
        supervisor: ControlSupervisor,
        max_cycles: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.drive = drive
        self.fuel = fuel
        self.climber = climber
        self.camera = camera
        self.supervisor = supervisor
        self.max_cycles = max_cycles
        self.addRequirements(drive, fuel, climber)

        self.stage: str = "IDLE"
        self.cycles_completed: int = 0
        self.outcome: ActionOutcome = ActionOutcome.NONE
        self._subcommand: Optional[commands2.Command] = None
        self._stage_timer = wpilib.Timer()
        self._patrol_index: int = 0
        self._blocked_target_cooldowns: dict = {}
        self._search_min_scan_s: float = 0.0
        self._search_reposition_after_s: float = self.SEARCH_REPOSITION_AFTER_S

    def _get_unblocked_visible_target(self) -> Optional[ObservedFuelTarget]:
        now = wpilib.Timer.getFPGATimestamp()
        expired = [
            tid
            for tid, until_ts in self._blocked_target_cooldowns.items()
            if now >= until_ts
        ]
        for tid in expired:
            del self._blocked_target_cooldowns[tid]
        return self.camera.get_best_available_fuel_target(
            excluded_track_ids=set(self._blocked_target_cooldowns.keys()),
            current_time=now,
        )

    def _is_target_approachable(self, target: ObservedFuelTarget) -> bool:
        """Check whether approaching target from the current pose keeps the robot inside the safe NavGrid envelope."""
        if not NavGridPlanner.is_map_available():
            return True
        pose = self.drive.get_pose()
        heading_deg = self.drive.get_heading()
        heading_rad = math.radians(heading_deg)
        if not NavGridPlanner.is_footprint_clear(
            pose.X(), pose.Y(), clearance_m=NavGridPlanner.DEFAULT_CLEARANCE_M
        ):
            return True
        needed_travel_m = max(0.0, target.distance_m - 0.78)
        if needed_travel_m <= 0.02:
            return True
        target_ray_rad = heading_rad + math.radians(target.bearing_deg)
        standoff_d = max(0.08, needed_travel_m)
        tx = pose.X() + standoff_d * math.cos(target_ray_rad)
        ty = pose.Y() + standoff_d * math.sin(target_ray_rad)
        if not NavGridPlanner.is_segment_clear(
            pose.X(),
            pose.Y(),
            tx,
            ty,
            clearance_m=NavGridPlanner.DEFAULT_CLEARANCE_M,
        ):
            return False
        speed_mps = max(0.0, abs(self.drive.get_linear_speed_mps()))
        if speed_mps > 0.35 and abs(target.bearing_deg) < 12.0:
            stop_d = (speed_mps * speed_mps) / (2.0 * 3.0) + speed_mps * 0.14 + 0.24
            stop_check_d = min(needed_travel_m + 0.12, stop_d)
            if not NavGridPlanner.is_footprint_clear(
                pose.X() + stop_check_d * math.cos(target_ray_rad),
                pose.Y() + stop_check_d * math.sin(target_ray_rad),
                clearance_m=NavGridPlanner.DEFAULT_CLEARANCE_M,
            ):
                return False
        return True

    def _start_sub(self, cmd: commands2.Command, stage_name: str) -> None:
        self._end_current_sub(interrupted=True)
        self.stage = stage_name
        self._subcommand = cmd
        self._stage_timer.restart()
        self.supervisor.last_outcome = ActionOutcome.RUNNING
        cmd.initialize()

    def _end_current_sub(self, interrupted: bool) -> Optional[ActionOutcome]:
        if self._subcommand is None:
            return None
        sub = self._subcommand
        self._subcommand = None
        sub.end(interrupted)
        raw_outcome = getattr(sub, "outcome", ActionOutcome.NONE)
        try:
            return ActionOutcome(raw_outcome)
        except ValueError:
            return ActionOutcome.NONE

    def _should_transition_to_endgame(self) -> bool:
        if not self.supervisor.endgame_armed:
            return False
        if self.stage in ("NAV_TO_TOWER", "PREP_CLIMB", "CLIMB_L1"):
            return False
        snap = MatchStatusPublisher.compute_snapshot()
        return snap.time_valid and snap.is_endgame

    def _begin_endgame_sequence(self) -> None:
        alliance = wpilib.DriverStation.getAlliance()
        if alliance not in (
            wpilib.DriverStation.Alliance.kBlue,
            wpilib.DriverStation.Alliance.kRed,
        ):
            self.outcome = ActionOutcome.SENSOR_FAULT
            self.supervisor.finish_top_level_mission(
                self,
                ActionOutcome.SENSOR_FAULT,
                "Stopped: Alliance unknown for Endgame Tower approach",
                "Endgame Aborted (Alliance Unknown)",
            )
            return

        climb_pose = (
            FieldConstants.RED_CLIMB_APPROACH_POSE
            if alliance == wpilib.DriverStation.Alliance.kRed
            else FieldConstants.BLUE_CLIMB_APPROACH_POSE
        )
        self._start_sub(
            NavigateToPoseCommand(
                self.drive,
                self.supervisor,
                climb_pose,
                task_label="Navigate to Tower",
                timeout_seconds=12.0,
                is_substage=True,
            ),
            "NAV_TO_TOWER",
        )

    def _enter_search_for_ball(
        self,
        reason: str,
        min_scan_s: float = 0.0,
        reposition_after_s: Optional[float] = None,
    ) -> None:
        self._end_current_sub(interrupted=True)
        self.stage = "SEARCH_FOR_BALL"
        self._stage_timer.restart()
        self._search_min_scan_s = min_scan_s
        self._search_reposition_after_s = (
            reposition_after_s
            if reposition_after_s is not None
            else self.SEARCH_REPOSITION_AFTER_S
        )
        self.supervisor.last_outcome = ActionOutcome.RUNNING
        self.supervisor.current_task = "Searching / Waiting for Fuel Target"
        self.supervisor.wait_or_stop_reason = reason

    def _begin_reposition_for_ball(
        self, target_ball_xy: Optional[Tuple[float, float]] = None
    ) -> None:
        vantage_pose: Optional[Pose2d] = None
        pose = self.drive.get_pose()
        if target_ball_xy is None:
            hint = self.camera.get_nearest_field_ball_hint(
                pose,
                excluded_track_ids=set(self._blocked_target_cooldowns.keys()),
            )
            if hint is not None:
                target_ball_xy = (hint[1], hint[2])

        if target_ball_xy is not None and NavGridPlanner.is_map_available():
            bx, by = target_ball_xy
            base_ang = math.atan2(pose.Y() - by, pose.X() - bx)
            best_cand: Optional[Pose2d] = None
            best_dist = float("inf")
            for deg_off in (0, 35, -35, 70, -70, 110, -110, 150, -150, 180):
                ang = base_ang + math.radians(deg_off)
                for dist_r in (1.15, 1.45):
                    cx = bx + dist_r * math.cos(ang)
                    cy = by + dist_r * math.sin(ang)
                    face_deg = math.degrees(math.atan2(by - cy, bx - cx))
                    if not NavGridPlanner.is_footprint_clear(
                        cx, cy, clearance_m=NavGridPlanner.DEFAULT_CLEARANCE_M
                    ):
                        continue
                    if NavGridPlanner.does_oriented_bumper_collide(
                        cx, cy, face_deg, margin_m=DriveConstants.BUMPER_SAFETY_MARGIN_METERS
                    ):
                        continue
                    if not NavGridPlanner.is_rotation_sweep_clear(
                        cx, cy, pose.rotation().degrees(), face_deg, margin_m=DriveConstants.BUMPER_SAFETY_MARGIN_METERS
                    ):
                        continue
                    d_robot = math.hypot(cx - pose.X(), cy - pose.Y())
                    if d_robot < best_dist:
                        best_dist = d_robot
                        best_cand = Pose2d(cx, cy, Rotation2d.fromDegrees(face_deg))
            vantage_pose = best_cand

        if vantage_pose is None:
            alliance = wpilib.DriverStation.getAlliance()
            patrols = (
                self.RED_PATROL_POSES
                if alliance == wpilib.DriverStation.Alliance.kRed
                else self.BLUE_PATROL_POSES
            )
            vantage_pose = patrols[self._patrol_index % len(patrols)]
            self._patrol_index += 1

        self._start_sub(
            NavigateToPoseCommand(
                self.drive,
                self.supervisor,
                vantage_pose,
                task_label="Patrol to Midfield Vantage",
                timeout_seconds=7.5,
                is_substage=True,
            ),
            "REPOSITION_FOR_BALL",
        )

    def _select_next_cycle_stage(self) -> None:
        if self._should_transition_to_endgame():
            self._begin_endgame_sequence()
            return

        if self.camera.camera_lost_fault and self.fuel.estimated_balls == 0:
            self.outcome = ActionOutcome.TARGET_LOST
            self.supervisor.finish_top_level_mission(
                self,
                ActionOutcome.TARGET_LOST,
                "Stopped: Camera fault active and no balls in hopper",
                "Cycle Aborted (Camera Fault)",
            )
            return

        candidate_ball = self._get_unblocked_visible_target()
        if self.fuel.estimated_balls < 2 and candidate_ball is not None:
            self._start_sub(
                CollectObservedBallCommand(
                    self.drive,
                    self.fuel,
                    self.camera,
                    self.supervisor,
                    timeout_seconds=4.5,
                    is_substage=True,
                    initial_track_id=candidate_ball.track_id,
                ),
                "COLLECT_BALL",
            )
        elif self.fuel.estimated_balls > 0:
            self._begin_nav_to_shoot()
        else:
            # Stay engaged in SEARCH_FOR_BALL so match-long autonomy keeps scanning
            # for new targets and continues monitoring for Endgame!
            # After completing >=1 scoring cycle at the Hub, shorten the local scan
            # window (1.05s) so the robot quickly drives out to midfield when the local zone is clear.
            self._enter_search_for_ball(
                f"Completed {self.cycles_completed} cycle(s); scanning FOV for Fuel targets & monitoring Endgame",
                reposition_after_s=(
                    1.55
                    if self.cycles_completed == 1
                    else (
                        1.15
                        if self.cycles_completed >= 2
                        else self.SEARCH_REPOSITION_AFTER_S
                    )
                ),
            )

    def _begin_nav_to_shoot(self) -> None:
        alliance = wpilib.DriverStation.getAlliance()
        if alliance not in (
            wpilib.DriverStation.Alliance.kBlue,
            wpilib.DriverStation.Alliance.kRed,
        ):
            self.outcome = ActionOutcome.SENSOR_FAULT
            self.supervisor.finish_top_level_mission(
                self,
                ActionOutcome.SENSOR_FAULT,
                "Stopped: Alliance unknown for shooting navigation",
                "Cycle Aborted (Alliance Unknown)",
            )
            return

        shoot_pose = NavGridPlanner.find_best_shooting_pose(
            self.drive.get_pose(),
            self.drive.get_heading(),
            alliance,
        )
        # Pre-spin shooter flywheel during navigation so it is already at 4000 RPM on arrival
        self.fuel.set_shooter_rpm(FuelConstants.LAUNCHING_LAUNCHER_RPM)
        self.fuel.set_feeder_roller(0.0)
        self._start_sub(
            NavigateToPoseCommand(
                self.drive,
                self.supervisor,
                shoot_pose,
                task_label="Navigate to Shoot Spot",
                timeout_seconds=8.0,
                is_substage=True,
                pre_spin_fuel=self.fuel,
            ),
            "NAV_TO_SHOOT",
        )

    def initialize(self) -> None:
        self.outcome = ActionOutcome.RUNNING
        self.cycles_completed = 0
        self.stage = "IDLE"
        self._subcommand = None
        self._patrol_index = 0
        self._blocked_target_cooldowns.clear()
        self._search_min_scan_s = 0.0
        self._search_reposition_after_s = self.SEARCH_REPOSITION_AFTER_S
        self._select_next_cycle_stage()

    def execute(self) -> None:
        if self.outcome != ActionOutcome.RUNNING:
            return

        if not self.drive.is_pose_estimate_healthy():
            self._end_current_sub(interrupted=True)
            self.drive.stop()
            self.fuel.stop()
            self.outcome = ActionOutcome.SENSOR_FAULT
            self.supervisor.finish_top_level_mission(
                self,
                ActionOutcome.SENSOR_FAULT,
                "Stopped: Robot pose estimate is invalid",
                "Cycle Aborted (Pose Fault)",
            )
            return

        # Continuously re-evaluate armed Endgame transition during ALL active stages
        if self._should_transition_to_endgame():
            self._begin_endgame_sequence()
            return

        # Handle active SEARCH_FOR_BALL recovery/scan stage
        if self.stage == "SEARCH_FOR_BALL":
            if self.camera.camera_lost_fault:
                self.drive.stop()
                self.outcome = ActionOutcome.TARGET_LOST
                self.supervisor.finish_top_level_mission(
                    self,
                    ActionOutcome.TARGET_LOST,
                    "Stopped: Camera lost fault during target search",
                    "Cycle Aborted (Camera Fault)",
                )
                return
            if self.fuel.estimated_balls > 0:
                self.drive.stop()
                self._begin_nav_to_shoot()
                return
            if (
                self._stage_timer.hasElapsed(self._search_min_scan_s)
                and self._get_unblocked_visible_target() is not None
            ):
                self.drive.stop()
                self._select_next_cycle_stage()
                return
            if self._stage_timer.hasElapsed(self._search_reposition_after_s):
                self.drive.stop()
                self._begin_reposition_for_ball()
                return

            # Turn in the shortest angular direction toward the nearest unblocked field ball
            # (or reposition immediately if all remaining balls are beyond camera range)
            hint = self.camera.get_nearest_field_ball_hint(
                self.drive.get_pose(),
                excluded_track_ids=set(self._blocked_target_cooldowns.keys()),
            )
            if hint is not None:
                _bid, bx, by, dist_m, bearing_deg = hint
                if (
                    dist_m > self.camera.MAX_BALL_DETECTION_M - 0.35
                    and self._stage_timer.hasElapsed(max(0.20, self._search_min_scan_s))
                ):
                    self.drive.stop()
                    self._begin_reposition_for_ball(target_ball_xy=(bx, by))
                    return
                omega_dps = self.drive.get_angular_velocity_dps()
                raw_turn = bearing_deg * 0.015 - omega_dps * 0.0015
                turn_sign = 1.0 if bearing_deg >= 0.0 else -1.0
                turn_mag = max(0.22, min(self.SEARCH_TURN_SPEED, abs(raw_turn)))
                self.drive.drive(0.0, turn_sign * turn_mag)
            else:
                self.drive.drive(0.0, self.SEARCH_TURN_SPEED)
            return

        # While repositioning to a midfield vantage point, lock onto any unblocked approachable ball that enters the FOV
        if self.stage == "REPOSITION_FOR_BALL":
            cand_ball = self._get_unblocked_visible_target()
            if cand_ball is not None:
                if self._is_target_approachable(cand_ball):
                    self._end_current_sub(interrupted=True)
                    self.drive.stop()
                    self._select_next_cycle_stage()
                    return
                else:
                    self._blocked_target_cooldowns[int(cand_ball.track_id)] = (
                        wpilib.Timer.getFPGATimestamp() + 8.0
                    )

        if self._subcommand is None:
            self._select_next_cycle_stage()
            return

        # Enforce bounded timeout on CLIMB_L1 / PREP_CLIMB stages
        if self.stage in ("PREP_CLIMB", "CLIMB_L1") and self._stage_timer.hasElapsed(
            self.CLIMB_STAGE_TIMEOUT_S
        ):
            self._end_current_sub(interrupted=True)
            self.outcome = ActionOutcome.TIMED_OUT
            self.supervisor.finish_top_level_mission(
                self,
                ActionOutcome.TIMED_OUT,
                f"Stopped: {self.stage} timed out after {self.CLIMB_STAGE_TIMEOUT_S}s",
                "Climb Timed Out",
            )
            return

        self._subcommand.execute()
        if not self._subcommand.isFinished():
            return

        # Child finished: call end(False) exactly once and inspect explicit outcome
        finished_sub = self._subcommand
        sub_outcome = self._end_current_sub(interrupted=False)

        if sub_outcome != ActionOutcome.SUCCEEDED:
            if self.stage == "REPOSITION_FOR_BALL":
                # Preserve _blocked_target_cooldowns so obstacle-guarded targets are not retried in a loop
                self._enter_search_for_ball(
                    "Scanning midfield vantage for Fuel targets",
                    min_scan_s=0.45,
                )
                return
            # If a target temporarily left the FOV or was guarded by obstacle lookahead
            # during COLLECT_BALL (without a hard camera or route_blocked fault), put that
            # target track_id on temporary cooldown and recover into SEARCH_FOR_BALL
            # instead of rapid-looping or aborting the match!
            if (
                self.stage == "COLLECT_BALL"
                and sub_outcome
                in (ActionOutcome.TARGET_LOST, ActionOutcome.BLOCKED, ActionOutcome.TIMED_OUT)
                and not self.camera.camera_lost_fault
                and not self.supervisor.route_blocked_fault
            ):
                failed_track_id = getattr(finished_sub, "_locked_track_id", None)
                if failed_track_id is None:
                    latest_obs = self.camera.get_latest_fuel_target()
                    if latest_obs is not None:
                        failed_track_id = latest_obs.track_id
                if failed_track_id is not None:
                    cooldown_s = (
                        10.0 if sub_outcome == ActionOutcome.BLOCKED else 3.5
                    )
                    self._blocked_target_cooldowns[int(failed_track_id)] = (
                        wpilib.Timer.getFPGATimestamp() + cooldown_s
                    )
                if self.fuel.estimated_balls > 0:
                    self._begin_nav_to_shoot()
                else:
                    self._enter_search_for_ball(
                        "Target left FOV or obstacle-guarded; scanning for next Fuel ball",
                        min_scan_s=0.65,
                        reposition_after_s=1.35,
                    )
                return

            failure = (
                sub_outcome
                if sub_outcome not in (None, ActionOutcome.NONE, ActionOutcome.RUNNING)
                else ActionOutcome.SENSOR_FAULT
            )
            self.outcome = failure
            self.supervisor.finish_top_level_mission(
                self,
                failure,
                self.supervisor.wait_or_stop_reason,
                self.supervisor.current_task,
            )
            return

        # Advance state machine on explicit SUCCEEDED outcome
        if self.stage == "REPOSITION_FOR_BALL":
            self._select_next_cycle_stage()
        elif self.stage == "COLLECT_BALL":
            self._begin_nav_to_shoot()
        elif self.stage == "NAV_TO_SHOOT":
            self._start_sub(
                ValidatedAimAndShootCommand(
                    self.drive,
                    self.fuel,
                    self.supervisor,
                    timeout_seconds=5.0,
                    is_substage=True,
                ),
                "AIM_AND_SHOOT",
            )
        elif self.stage == "AIM_AND_SHOOT":
            self.cycles_completed += 1
            if (
                self.max_cycles is not None
                and self.cycles_completed >= self.max_cycles
            ):
                self.outcome = ActionOutcome.SUCCEEDED
                self.supervisor.finish_top_level_mission(
                    self,
                    ActionOutcome.SUCCEEDED,
                    f"Completed {self.cycles_completed} autonomous scoring cycle(s)",
                    "Cycle Complete",
                )
            else:
                # Continue cycling! Re-evaluate Endgame, inventory, and visible targets
                self._select_next_cycle_stage()
        elif self.stage == "NAV_TO_TOWER":
            if not self.climber.is_sensor_healthy():
                self.outcome = ActionOutcome.SENSOR_FAULT
                self.supervisor.finish_top_level_mission(
                    self,
                    ActionOutcome.SENSOR_FAULT,
                    "Stopped: Climber sensor fault before climb",
                    "Climb Aborted (Sensor Fault)",
                )
                return
            self._start_sub(self.climber.prep_climber(), "PREP_CLIMB")
        elif self.stage == "PREP_CLIMB":
            if not self.climber.is_sensor_healthy():
                self.outcome = ActionOutcome.SENSOR_FAULT
                self.supervisor.finish_top_level_mission(
                    self,
                    ActionOutcome.SENSOR_FAULT,
                    "Stopped: Climber sensor fault during prep",
                    "Climb Aborted (Sensor Fault)",
                )
                return
            self._start_sub(self.climber.auto_l1_climb(), "CLIMB_L1")
        elif self.stage == "CLIMB_L1":
            if not self.climber.is_sensor_healthy():
                self.outcome = ActionOutcome.SENSOR_FAULT
                self.supervisor.finish_top_level_mission(
                    self,
                    ActionOutcome.SENSOR_FAULT,
                    "Stopped: Climber sensor fault at target angle",
                    "Climb Aborted (Sensor Fault)",
                )
            elif self.climber.climb_verified:
                self.outcome = ActionOutcome.SUCCEEDED
                self.supervisor.finish_top_level_mission(
                    self,
                    ActionOutcome.SUCCEEDED,
                    "L1 Climb verified with engagement & sensor health",
                    "Endgame Climb Verified",
                )
            elif self.climber.arm_at_target:
                self.outcome = ActionOutcome.SUCCEEDED
                self.supervisor.finish_top_level_mission(
                    self,
                    ActionOutcome.SUCCEEDED,
                    "Climber arm at L1 target angle (Unverified - No Engagement Sensor)",
                    "Climber Arm at Target (Unverified)",
                )
            else:
                self.outcome = ActionOutcome.SENSOR_FAULT
                self.supervisor.finish_top_level_mission(
                    self,
                    ActionOutcome.SENSOR_FAULT,
                    "Stopped: Climber did not reach target angle",
                    "Climb Incomplete",
                )

    def isFinished(self) -> bool:
        return self.outcome != ActionOutcome.RUNNING

    def end(self, interrupted: bool) -> None:
        self._end_current_sub(interrupted=interrupted)
        self.drive.stop()
        self.fuel.stop()
        self.climber.stop()
        if interrupted and self.outcome == ActionOutcome.RUNNING:
            self.outcome = ActionOutcome.CANCELLED
            self.supervisor.finish_top_level_mission(
                self,
                ActionOutcome.CANCELLED,
                self.supervisor.wait_or_stop_reason,
                self.supervisor.current_task,
            )
