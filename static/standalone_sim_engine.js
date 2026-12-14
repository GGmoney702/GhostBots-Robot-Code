/* Standalone browser 50 Hz physics and mission engine for offline simulation. */
(function () {
  "use strict";

  const FIELD_L = 16.54;
  const FIELD_W = 8.05;
  const HALF_BUMPER = 0.4318;
  const SWEPT_RADIUS = 0.6607;

  // Matches FieldConstants.PHYSICAL_FIELD_OBSTACLES in constants.py
  const OBSTACLES = [
    [3.80, 3.21, 5.45, 4.86],   // Blue Hub structure
    [11.09, 3.21, 12.74, 4.86], // Red Hub structure
    [0.36, 3.30, 1.01, 4.20],   // Blue Tower structure
    [15.82, 3.87, 16.47, 4.77], // Red Tower structure
    [3.60, 0.90, 5.70, 1.20],   // Blue South guard rail
    [3.60, 6.90, 5.70, 7.20],   // Blue North guard rail
    [11.10, 0.90, 12.90, 1.20], // Red South guard rail
    [11.10, 6.90, 12.90, 7.20], // Red North guard rail
  ];

  // Solid full-height structures that block camera line-of-sight
  const SOLID_VISION_BOXES = [
    [3.85, 3.25, 5.40, 4.80],
    [11.14, 3.25, 12.69, 4.80],
    [0.38, 3.32, 0.99, 4.18],
    [15.84, 3.89, 16.45, 4.75],
  ];

  const DEFAULT_BALLS = [
    { id: 1, x: 3.10, y: 2.30 },
    { id: 2, x: 6.40, y: 2.40 },
    { id: 3, x: 1.88, y: 5.14 },
    { id: 4, x: 6.40, y: 5.60 },
    { id: 5, x: 7.92, y: 3.00 },
    { id: 6, x: 7.92, y: 4.035 },
    { id: 7, x: 7.92, y: 5.07 },
    { id: 8, x: 8.62, y: 3.00 },
    { id: 9, x: 8.62, y: 4.035 },
    { id: 10, x: 8.62, y: 5.07 },
  ];

  function wrapDeg(deg) {
    return (((deg + 180) % 360) + 360) % 360 - 180;
  }

  function degToRad(d) {
    return (d * Math.PI) / 180;
  }

  function radToDeg(r) {
    return (r * 180) / Math.PI;
  }

  function isLineOfSightOccluded(x1, y1, x2, y2) {
    const steps = 14;
    for (let i = 1; i < steps; i++) {
      const u = i / steps;
      const px = x1 + (x2 - x1) * u;
      const py = y1 + (y2 - y1) * u;
      for (let j = 0; j < SOLID_VISION_BOXES.length; j++) {
        const [minX, minY, maxX, maxY] = SOLID_VISION_BOXES[j];
        if (px >= minX && px <= maxX && py >= minY && py <= maxY) {
          return true;
        }
      }
    }
    return false;
  }

  function isPointClear(x, y, clearance = SWEPT_RADIUS) {
    const wallMargin = Math.max(HALF_BUMPER, clearance * 0.72);
    if (
      x < wallMargin ||
      x > FIELD_L - wallMargin ||
      y < wallMargin ||
      y > FIELD_W - wallMargin
    ) {
      return false;
    }
    for (let i = 0; i < OBSTACLES.length; i++) {
      const [minX, minY, maxX, maxY] = OBSTACLES[i];
      const cx = Math.max(minX, Math.min(x, maxX));
      const cy = Math.max(minY, Math.min(y, maxY));
      if (Math.hypot(x - cx, y - cy) < clearance) {
        return false;
      }
    }
    return true;
  }

  function isSegmentClear(x1, y1, x2, y2, clearance = SWEPT_RADIUS) {
    const dist = Math.hypot(x2 - x1, y2 - y1);
    const steps = Math.max(2, Math.ceil(dist / 0.08));
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      if (!isPointClear(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, clearance)) {
        return false;
      }
    }
    return true;
  }

  // Precompute 0.30m 2D NavGrid for fast A* pathfinding in browser
  const GRID_STEP = 0.30;
  const GRID_COLS = Math.ceil(FIELD_L / GRID_STEP);
  const GRID_ROWS = Math.ceil(FIELD_W / GRID_STEP);
  const FREE_GRID = [];
  for (let r = 0; r < GRID_ROWS; r++) {
    const row = [];
    const cy = (r + 0.5) * GRID_STEP;
    for (let c = 0; c < GRID_COLS; c++) {
      const cx = (c + 0.5) * GRID_STEP;
      row.push(isPointClear(cx, cy, SWEPT_RADIUS - 0.03));
    }
    FREE_GRID.push(row);
  }

  function findNearestFreeCell(px, py) {
    const baseC = Math.max(0, Math.min(GRID_COLS - 1, Math.floor(px / GRID_STEP)));
    const baseR = Math.max(0, Math.min(GRID_ROWS - 1, Math.floor(py / GRID_STEP)));
    if (FREE_GRID[baseR][baseC]) return [baseR, baseC];
    let best = null;
    let bestD = Infinity;
    for (let dr = -4; dr <= 4; dr++) {
      for (let dc = -4; dc <= 4; dc++) {
        const r = baseR + dr;
        const c = baseC + dc;
        if (r >= 0 && r < GRID_ROWS && c >= 0 && c < GRID_COLS && FREE_GRID[r][c]) {
          const cx = (c + 0.5) * GRID_STEP;
          const cy = (r + 0.5) * GRID_STEP;
          const d = Math.hypot(cx - px, cy - py);
          if (d < bestD) {
            bestD = d;
            best = [r, c];
          }
        }
      }
    }
    return best;
  }

  function planPath(sx, sy, gx, gy) {
    if (isSegmentClear(sx, sy, gx, gy, SWEPT_RADIUS - 0.04)) {
      return [
        [Number(sx.toFixed(3)), Number(sy.toFixed(3))],
        [Number(gx.toFixed(3)), Number(gy.toFixed(3))],
      ];
    }

    const startCell = findNearestFreeCell(sx, sy);
    const goalCell = findNearestFreeCell(gx, gy);
    if (startCell && goalCell) {
      const [sr, sc] = startCell;
      const [gr, gc] = goalCell;
      const key = (r, c) => r * GRID_COLS + c;
      const startKey = key(sr, sc);
      const goalKey = key(gr, gc);

      const open = [[0, sr, sc]];
      const cameFrom = new Map();
      const gScore = new Map([[startKey, 0]]);
      const closed = new Set();
      const dirs = [
        [-1, 0, 1.0],
        [1, 0, 1.0],
        [0, -1, 1.0],
        [0, 1, 1.0],
        [-1, -1, 1.4142],
        [-1, 1, 1.4142],
        [1, -1, 1.4142],
        [1, 1, 1.4142],
      ];

      let found = false;
      while (open.length > 0) {
        open.sort((a, b) => a[0] - b[0]);
        const [, cr, cc] = open.shift();
        const ck = key(cr, cc);
        if (ck === goalKey) {
          found = true;
          break;
        }
        if (closed.has(ck)) continue;
        closed.add(ck);

        const curG = gScore.get(ck) || 0;
        for (let i = 0; i < dirs.length; i++) {
          const [dr, dc, stepCost] = dirs[i];
          const nr = cr + dr;
          const nc = cc + dc;
          if (nr < 0 || nr >= GRID_ROWS || nc < 0 || nc >= GRID_COLS) continue;
          if (!FREE_GRID[nr][nc]) continue;
          if (dr !== 0 && dc !== 0 && (!FREE_GRID[cr + dr][cc] || !FREE_GRID[cr][cc + dc])) {
            continue;
          }
          const nk = key(nr, nc);
          if (closed.has(nk)) continue;
          const tenG = curG + stepCost;
          if (tenG < (gScore.get(nk) ?? Infinity)) {
            cameFrom.set(nk, [cr, cc]);
            gScore.set(nk, tenG);
            const h = Math.hypot(gr - nr, gc - nc);
            open.push([tenG + h, nr, nc]);
          }
        }
      }

      if (found) {
        const rawPts = [[gx, gy]];
        let cur = [gr, gc];
        while (key(cur[0], cur[1]) !== startKey) {
          rawPts.push([(cur[1] + 0.5) * GRID_STEP, (cur[0] + 0.5) * GRID_STEP]);
          const prev = cameFrom.get(key(cur[0], cur[1]));
          if (!prev) break;
          cur = prev;
        }
        rawPts.push([sx, sy]);
        rawPts.reverse();

        // String-pulling line-of-sight simplification
        const simplified = [[Number(sx.toFixed(3)), Number(sy.toFixed(3))]];
        let anchorIdx = 0;
        while (anchorIdx < rawPts.length - 1) {
          let nextIdx = anchorIdx + 1;
          for (let probe = rawPts.length - 1; probe > anchorIdx + 1; probe--) {
            if (
              isSegmentClear(
                rawPts[anchorIdx][0],
                rawPts[anchorIdx][1],
                rawPts[probe][0],
                rawPts[probe][1],
                SWEPT_RADIUS - 0.04
              )
            ) {
              nextIdx = probe;
              break;
            }
          }
          simplified.push([
            Number(rawPts[nextIdx][0].toFixed(3)),
            Number(rawPts[nextIdx][1].toFixed(3)),
          ]);
          anchorIdx = nextIdx;
        }
        return simplified;
      }
    }

    return [
      [Number(sx.toFixed(3)), Number(sy.toFixed(3))],
      [Number(gx.toFixed(3)), Number(gy.toFixed(3))],
    ];
  }

  function findBestShootingPose(rx, ry, alliance) {
    const hubX = alliance === "Red" ? 11.915 : 4.625;
    const hubY = 4.035;
    const defX = alliance === "Red" ? 14.10 : 2.55;
    const defY = 4.035;
    const defHeading = alliance === "Red" ? 0.0 : 180.0;
    let best = { x: defX, y: defY, headingDeg: defHeading };
    let bestDist = Math.hypot(defX - rx, defY - ry);
    const radii = [2.05, 2.25, 2.45];
    for (const r of radii) {
      for (let deg = -75; deg <= 75; deg += 15) {
        const ang = alliance === "Red" ? degToRad(deg) : degToRad(180 + deg);
        const cx = hubX + r * Math.cos(ang);
        const cy = hubY + r * Math.sin(ang);
        if (!isPointClear(cx, cy, SWEPT_RADIUS)) continue;
        const d = Math.hypot(cx - rx, cy - ry);
        if (d + 0.15 < bestDist) {
          bestDist = d;
          const toHubDeg = radToDeg(Math.atan2(hubY - cy, hubX - cx));
          best = {
            x: cx,
            y: cy,
            headingDeg: wrapDeg(toHubDeg + 180),
          };
        }
      }
    }
    return best;
  }

  class StandaloneSimEngine {
    constructor() {
      this.activeSessionId = null;
      this.stepCount = 0;
      this.lastTickWallMs = Date.now();
      this.alliance = "Blue";
      this.simMode = "teleop";
      this.autoRoutine = "do_nothing";
      this.interactiveAutoplay = false;
      this.fullMatchAuto = false;
      this.autoContinuationAuthorized = false;
      this.periodStartSec = Date.now() / 1000;
      this.periodDurationSec = 140.0;

      this.targetRpm = 4000;
      this.maxSpeedPct = 100;

      this.faults = {
        camera_lost: false,
        route_blocked: false,
        shooter_weak: false,
        climber_sensor: false,
        unavailable_time: false,
        loop_stall: false,
      };

      this.lifecycle = {
        disabled_periodic_count: 0,
        auto_periodic_count: 0,
        teleop_periodic_count: 0,
        test_periodic_count: 0,
      };

      this.resetScenario("Blue");
      this._timer = setInterval(() => this.step20ms(), 20);
    }

    resetScenario(allianceOpt) {
      if (allianceOpt === "Red" || allianceOpt === "Blue") {
        this.alliance = allianceOpt;
      }
      const isRed = this.alliance === "Red";
      this.x = isRed ? 14.10 : 2.55;
      this.y = 4.035;
      this.headingDeg = isRed ? 0.0 : 180.0;
      this.speedMps = 0.0;
      this.angularVelDps = 0.0;
      this.fwdCmd = 0.0;
      this.turnCmd = 0.0;
      this.isColliding = false;
      this.collisionCount = 0;

      this.manualFwd = 0.0;
      this.manualTurn = 0.0;
      this.manualInputExpireMs = 0;
      this.activeHold = null;
      this.holdExpireMs = 0;

      this.simMode = "teleop";
      this.interactiveAutoplay = false;
      this.fullMatchAuto = false;
      this.autoContinuationAuthorized = false;
      this.periodStartSec = Date.now() / 1000;
      this.periodDurationSec = 140.0;

      this.owner = "Driver (Manual Control)";
      this.task = "Manual Drive";
      this.reason = "Nominal - Ready for Driver or Shared-Autonomy Commands";
      this.lastOutcome = "IDLE";
      this.endgameArmed = false;
      this.motionInhibited = false;
      this.overrideCount = 0;

      this.leftRpm = 0;
      this.rightRpm = 0;
      this.activeTargetRpm = 0;
      this.dwellSec = 0;
      this.intakePct = 0;
      this.feederPct = 0;
      this.estimatedBalls = 2;
      this.shotsFired = 0;
      this.ballsAcquired = 0;
      this.scoreBlue = 0;
      this.scoreRed = 0;
      this.inactiveHubShots = 0;
      this.recentShots = [];
      this.shotIdCounter = 0;
      this.shotCooldownSec = 0;

      this.climberAngleDeg = 99.0;
      this.climberMotorPct = 0.0;
      this.climberTargetDeg = null;
      this.armAtTarget = false;

      this.balls = DEFAULT_BALLS.map((b) => ({ ...b }));
      this.mission = null;
      this.planner = {
        active: false,
        stage: "IDLE",
        goal_x: this.x,
        goal_y: this.y,
        goal_heading_deg: this.headingDeg,
        waypoint_index: 0,
        waypoints: [],
      };
    }

    _startMission(type, stageOpt) {
      const shootPose = findBestShootingPose(this.x, this.y, this.alliance);
      const isRed = this.alliance === "Red";
      // Matches FieldConstants.BLUE_CLIMB_APPROACH_POSE / RED_CLIMB_APPROACH_POSE
      const towerPose = {
        x: isRed ? 14.10 : 2.55,
        y: isRed ? 4.35 : 3.45,
        headingDeg: isRed ? 0.0 : 180.0,
      };
      this.motionInhibited = false;
      this.lastOutcome = "RUNNING";
      this.mission = {
        type,
        stage:
          stageOpt ||
          (type === "collect"
            ? "COLLECT"
            : type === "aim_shoot"
            ? "AIM_SHOOT"
            : "DECIDE"),
        shootPose,
        towerPose,
        waypoints: [],
        wpIndex: 0,
        stageTimerSec: 0,
      };
    }

    _computeObservedBall() {
      if (this.faults.camera_lost) return null;
      let best = null;
      let bestScore = Infinity;
      for (const b of this.balls) {
        const dx = b.x - this.x;
        const dy = b.y - this.y;
        const dist = Math.hypot(dx, dy);
        if (dist < 0.18 || dist > 4.8) continue;
        const worldDeg = radToDeg(Math.atan2(dy, dx));
        const bearingDeg = wrapDeg(worldDeg - this.headingDeg);
        if (Math.abs(bearingDeg) <= 36.0) {
          if (isLineOfSightOccluded(this.x, this.y, b.x, b.y)) continue;
          const score = dist + Math.abs(bearingDeg) * 0.025;
          if (score < bestScore) {
            bestScore = score;
            best = {
              id: b.id,
              distance_m: Number(dist.toFixed(2)),
              bearing_deg: Number(bearingDeg.toFixed(1)),
              x: Number(b.x.toFixed(2)),
              y: Number(b.y.toFixed(2)),
              confidence: Number(Math.max(0.55, 0.98 - dist * 0.06).toFixed(2)),
            };
          }
        }
      }
      return best;
    }

    _computeMatchSnapshot() {
      if (this.faults.unavailable_time) {
        return {
          game_state: "TELEOP (Clock Unavailable)",
          time_valid: false,
          hub_status: "UNVERIFIED (Clock Invalid)",
          is_hub_active: false,
          is_endgame: false,
          period_time: -1.0,
          total_remaining: -1.0,
          time_until_shift: 0.0,
          shift_progress: 0.0,
        };
      }
      const elapsed = Math.max(0, Date.now() / 1000 - this.periodStartSec);
      const rem = Math.max(0, this.periodDurationSec - elapsed);
      if (this.simMode === "disabled") {
        return {
          game_state: "DISABLED",
          time_valid: true,
          hub_status: "INACTIVE",
          is_hub_active: false,
          is_endgame: false,
          period_time: 0.0,
          total_remaining: 0.0,
          time_until_shift: 0.0,
          shift_progress: 0.0,
        };
      }
      if (this.simMode === "auto") {
        return {
          game_state: "AUTONOMOUS (20s)",
          time_valid: true,
          hub_status: "ACTIVE",
          is_hub_active: true,
          is_endgame: false,
          period_time: Number(rem.toFixed(1)),
          total_remaining: Number((rem + 140.0).toFixed(1)),
          time_until_shift: Number(rem.toFixed(1)),
          shift_progress: Number((1.0 - rem / 20.0).toFixed(2)),
        };
      }
      const isEndgame = rem <= 30.0 || this.simMode === "endgame";
      return {
        game_state: isEndgame ? "ENDGAME (Last 30s)" : "TELEOP - Transition",
        time_valid: true,
        hub_status: "ACTIVE",
        is_hub_active: true,
        is_endgame: isEndgame,
        period_time: Number(rem.toFixed(1)),
        total_remaining: Number(rem.toFixed(1)),
        time_until_shift: Number(rem.toFixed(1)),
        shift_progress: Number((1.0 - rem / this.periodDurationSec).toFixed(2)),
      };
    }

    _launchSimulatedBall() {
      const hubX = this.alliance === "Red" ? 11.915 : 4.625;
      const hubY = 4.035;
      const shootRad = degToRad(wrapDeg(this.headingDeg + 180));
      const sx = this.x + 0.35 * Math.cos(shootRad);
      const sy = this.y + 0.35 * Math.sin(shootRad);
      const dist = Math.max(1.4, Math.min(4.2, Math.hypot(hubX - sx, hubY - sy)));
      const endX = sx + Math.cos(shootRad) * dist;
      const endY = sy + Math.sin(shootRad) * dist;
      const hitHub = Math.hypot(endX - hubX, endY - hubY) <= 0.85;
      if (hitHub) {
        if (this.alliance === "Red") this.scoreRed += 1;
        else this.scoreBlue += 1;
      }
      this.shotIdCounter += 1;
      this.recentShots.push({
        id: this.shotIdCounter,
        alliance: this.alliance,
        scored: hitHub,
        hub_active: true,
        from_x: Number(sx.toFixed(3)),
        from_y: Number(sy.toFixed(3)),
        to_x: Number((hitHub ? hubX : endX).toFixed(3)),
        to_y: Number((hitHub ? hubY : endY).toFixed(3)),
        timestamp: Number((Date.now() / 1000).toFixed(3)),
      });
      if (this.recentShots.length > 8) {
        this.recentShots.shift();
      }
    }

    _formatPlannerTelemetry(stage, wps, wpIdx, gx, gy, ghDeg) {
      const rem = (wps || []).slice(Math.max(0, wpIdx || 0)).map((pt) => ({
        x: Number(pt[0].toFixed(3)),
        y: Number(pt[1].toFixed(3)),
      }));
      return {
        active: rem.length > 0,
        task: stage,
        stage,
        goal_x: Number(gx.toFixed(3)),
        goal_y: Number(gy.toFixed(3)),
        goal_heading_deg: Number(ghDeg.toFixed(1)),
        waypoint_index: wpIdx,
        waypoints: rem,
        target_pose: {
          x: Number(gx.toFixed(3)),
          y: Number(gy.toFixed(3)),
          heading_deg: Number(ghDeg.toFixed(1)),
        },
      };
    }

    _driveToward(gx, gy, goalHeadingDeg, speedScale = 0.72) {
      const dx = gx - this.x;
      const dy = gy - this.y;
      const dist = Math.hypot(dx, dy);
      if (dist <= 0.16) {
        if (goalHeadingDeg === null || goalHeadingDeg === undefined) {
          this.fwdCmd = 0;
          this.turnCmd = 0;
          return true;
        }
        const hErr = wrapDeg(goalHeadingDeg - this.headingDeg);
        if (Math.abs(hErr) <= 4.5) {
          this.fwdCmd = 0;
          this.turnCmd = 0;
          return true;
        }
        this.fwdCmd = 0;
        this.turnCmd = Math.max(-0.52, Math.min(0.52, hErr * 0.035));
        return false;
      }
      const pathHeading = radToDeg(Math.atan2(dy, dx));
      const hErr = wrapDeg(pathHeading - this.headingDeg);
      this.turnCmd = Math.max(-0.62, Math.min(0.62, hErr * 0.035));
      if (Math.abs(hErr) > 32.0) {
        this.fwdCmd = 0.0;
      } else {
        this.fwdCmd =
          Math.min(speedScale, Math.max(0.24, dist * 0.65)) *
          Math.max(0.55, Math.cos(degToRad(hErr)));
      }
      return false;
    }

    step20ms() {
      if (this.faults.loop_stall) {
        return;
      }
      const dt = 0.02;
      const nowMs = Date.now();
      this.lastTickWallMs = nowMs;
      this.stepCount += 1;

      if (this.simMode === "disabled") this.lifecycle.disabled_periodic_count += 1;
      else if (this.simMode === "auto") this.lifecycle.auto_periodic_count += 1;
      else if (this.simMode === "test") this.lifecycle.test_periodic_count += 1;
      else this.lifecycle.teleop_periodic_count += 1;

      const matchSnap = this._computeMatchSnapshot();

      // Automatic period transitions for Full Match Auto / Auto (preserving Stop / Cancel / Override gating)
      if (this.simMode === "auto" && matchSnap.period_time <= 0.0) {
        if (
          this.fullMatchAuto &&
          this.autoContinuationAuthorized &&
          !this.motionInhibited
        ) {
          this.simMode = "teleop";
          this.periodStartSec = Date.now() / 1000;
          this.periodDurationSec = 140.0;
          this.endgameArmed = true;
          this._startMission("cycle", "DECIDE");
        } else {
          this.simMode = "teleop";
          this.periodStartSec = Date.now() / 1000;
          this.periodDurationSec = 140.0;
          this.mission = null;
          if (!this.motionInhibited) {
            this.owner = "Driver (Manual Control)";
            this.task = "Manual Drive";
            this.reason = "Nominal - Ready for Driver or Shared-Autonomy Commands";
          }
        }
      } else if (
        (this.simMode === "teleop" || this.simMode === "endgame") &&
        this.fullMatchAuto &&
        matchSnap.period_time <= 0.0
      ) {
        this.fullMatchAuto = false;
        this.autoContinuationAuthorized = false;
        this.simMode = "disabled";
        this.mission = null;
      }

      if (this.simMode === "disabled" || this.motionInhibited) {
        this.fwdCmd = 0;
        this.turnCmd = 0;
        this.speedMps = 0;
        this.angularVelDps = 0;
        this.activeTargetRpm = 0;
        this.intakePct = 0;
        this.feederPct = 0;
        this.climberMotorPct = 0;
        this.leftRpm = Math.max(0, this.leftRpm - 180);
        this.rightRpm = Math.max(0, this.rightRpm - 180);
        return;
      }

      // Check driver override during Teleop assisted routines
      const hasManualStick =
        nowMs < this.manualInputExpireMs &&
        (Math.abs(this.manualFwd) > 0.12 || Math.abs(this.manualTurn) > 0.12);
      if (hasManualStick && this.simMode !== "auto" && this.mission) {
        this.mission = null;
        this.fullMatchAuto = false;
        this.autoContinuationAuthorized = false;
        this.overrideCount += 1;
        this.owner = "Driver (Manual Control)";
        this.task = "Manual Drive (Driver Override)";
        this.reason = "Driver joystick input overrode assisted routine";
        this.lastOutcome = "ABORTED_OVERRIDE";
      }

      // Fault check on route_blocked during navigation
      if (this.faults.route_blocked && this.mission) {
        this.mission = null;
        this.fullMatchAuto = false;
        this.autoContinuationAuthorized = false;
        this.fwdCmd = 0;
        this.turnCmd = 0;
        this.planner.active = false;
        this.owner = "Fault";
        this.task = "Navigation Blocked (Obstacle Fault)";
        this.reason = "Stopped: Route blocked fault injected";
        this.lastOutcome = "BLOCKED";
      }

      // Execute active mission or manual control
      if (this.mission) {
        const m = this.mission;
        m.stageTimerSec += dt;
        const obs = this._computeObservedBall();

        if (
          m.type === "cycle" &&
          matchSnap.is_endgame &&
          this.endgameArmed &&
          !["NAV_TO_TOWER", "PREP_CLIMB", "CLIMB_L1", "COMPLETE"].includes(m.stage)
        ) {
          m.stage = "NAV_TO_TOWER";
          m.waypoints = planPath(this.x, this.y, m.towerPose.x, m.towerPose.y);
          m.wpIndex = 1;
        }

        if (m.stage === "DECIDE") {
          if (this.estimatedBalls > 0) {
            m.stage = "NAV_TO_SHOOT";
            m.shootPose = findBestShootingPose(this.x, this.y, this.alliance);
            m.waypoints = planPath(this.x, this.y, m.shootPose.x, m.shootPose.y);
            m.wpIndex = 1;
          } else {
            m.stage = "SEARCH_BALL";
          }
        } else if (m.stage === "NAV_TO_SHOOT") {
          this.owner = "Autonomous Cycle";
          this.task = "Navigate to Shoot Spot";
          this.reason =
            "Following obstacle-cleared route & pre-spinning shooter (4000 RPM)";
          this.activeTargetRpm = this.targetRpm;
          this.planner = this._formatPlannerTelemetry(
            "Navigate to Shoot Spot",
            m.waypoints,
            m.wpIndex,
            m.shootPose.x,
            m.shootPose.y,
            m.shootPose.headingDeg
          );
          const isLastWp = m.wpIndex >= m.waypoints.length - 1;
          const wp = m.waypoints[Math.min(m.wpIndex, m.waypoints.length - 1)] || [
            m.shootPose.x,
            m.shootPose.y,
          ];
          const reached = this._driveToward(
            wp[0],
            wp[1],
            isLastWp ? m.shootPose.headingDeg : null,
            0.78
          );
          if (reached) {
            if (!isLastWp) {
              m.wpIndex += 1;
            } else {
              m.stage = "AIM_SHOOT";
              m.stageTimerSec = 0;
              this.planner.active = false;
            }
          }
        } else if (m.stage === "AIM_SHOOT") {
          this.owner =
            m.type === "aim_shoot" ? "Assisted" : "Autonomous Cycle";
          this.task = "Aim & Shoot at Hub";
          this.activeTargetRpm = this.targetRpm;
          const hubX = this.alliance === "Red" ? 11.915 : 4.625;
          const hubY = 4.035;
          const desiredHeading = wrapDeg(
            radToDeg(Math.atan2(hubY - this.y, hubX - this.x)) + 180
          );
          const hErr = wrapDeg(desiredHeading - this.headingDeg);
          this.fwdCmd = 0;
          this.turnCmd =
            Math.abs(hErr) > 1.8
              ? Math.max(-0.45, Math.min(0.45, hErr * 0.04))
              : 0;
          const sustained = this.dwellSec >= 0.15;
          if (!sustained) {
            this.reason =
              this.leftRpm >= this.targetRpm - 100
                ? `At speed (${Math.round(this.leftRpm)} RPM) - verifying 0.15s stability dwell`
                : `Spinning up shooter (${Math.round(this.leftRpm)}/${this.targetRpm} RPM)`;
          } else {
            this.feederPct = 0.85;
            this.reason = `Firing! (RPM=${Math.round(this.leftRpm)}, err=${hErr.toFixed(1)}°)`;
            if (this.shotCooldownSec <= 0 && this.estimatedBalls > 0) {
              this.estimatedBalls -= 1;
              this.shotsFired += 1;
              this.shotCooldownSec = 0.34;
              this._launchSimulatedBall();
            }
          }
          if (this.estimatedBalls <= 0 && this.shotCooldownSec <= 0.08) {
            this.feederPct = 0;
            if (m.type === "aim_shoot") {
              this.lastOutcome = "SUCCEEDED";
              this.mission = null;
              this.owner = "Manual";
              this.task = "Manual Drive";
              this.reason = "Aim & Shoot complete - Hopper empty";
            } else if (m.type === "full_auto") {
              m.stage = "NAV_TO_TOWER";
              m.waypoints = planPath(this.x, this.y, m.towerPose.x, m.towerPose.y);
              m.wpIndex = 1;
            } else {
              m.stage = "SEARCH_BALL";
            }
          }
        } else if (m.stage === "SEARCH_BALL" || m.stage === "COLLECT") {
          this.owner =
            m.type === "collect" ? "Assisted" : "Autonomous Cycle";
          this.activeTargetRpm = 0;
          if (obs && isSegmentClear(this.x, this.y, obs.x, obs.y, HALF_BUMPER + 0.03)) {
            this.planner.active = false;
            this.task = "Collect Fuel (Vision Assist)";
            this.reason = `Approaching Fuel Ball #${obs.id} (${obs.distance_m.toFixed(2)} m, ${obs.bearing_deg >= 0 ? "+" : ""}${obs.bearing_deg.toFixed(1)}°)`;
            this.intakePct = 0.85;
            this.feederPct = 0.5;
            this.turnCmd = Math.max(-0.55, Math.min(0.55, obs.bearing_deg * 0.032));
            this.fwdCmd = Math.abs(obs.bearing_deg) < 26 ? 0.58 : 0.14;
          } else if (this.balls.length > 0) {
            // Find nearest remaining field ball and route around obstacles via A*
            let nearest = this.balls[0];
            let bestD = Infinity;
            for (const b of this.balls) {
              const d = Math.hypot(b.x - this.x, b.y - this.y);
              if (d < bestD) {
                bestD = d;
                nearest = b;
              }
            }
            const wps = planPath(this.x, this.y, nearest.x, nearest.y);
            this.planner = this._formatPlannerTelemetry(
              "Patrol to Midfield Vantage",
              wps,
              1,
              nearest.x,
              nearest.y,
              this.headingDeg
            );
            const wp = wps.length > 1 ? wps[1] : [nearest.x, nearest.y];
            this._driveToward(wp[0], wp[1], null, 0.72);
            this.task = "Patrol to Midfield Vantage";
            this.reason = `Following obstacle-cleared route to Fuel Ball #${nearest.id}`;
            this.intakePct = 0.80;
            this.feederPct = 0.45;
          } else {
            this.planner.active = false;
            if (m.type === "cycle" && this.endgameArmed) {
              m.stage = "NAV_TO_TOWER";
              m.waypoints = planPath(this.x, this.y, m.towerPose.x, m.towerPose.y);
              m.wpIndex = 1;
            } else {
              this.fwdCmd = 0;
              this.turnCmd = 0;
              this.task = "All Field Fuel Scored - Standing By";
              this.reason = "Waiting for Endgame window or manual command";
            }
          }
          if (
            this.estimatedBalls >= 2 ||
            (m.type === "collect" && this.estimatedBalls >= 1) ||
            (this.balls.length === 0 && this.estimatedBalls >= 1)
          ) {
            this.intakePct = 0;
            this.feederPct = 0;
            this.planner.active = false;
            if (m.type === "collect") {
              this.lastOutcome = "SUCCEEDED";
              this.mission = null;
              this.owner = "Manual";
              this.task = "Manual Drive";
              this.reason = "Fuel pickup confirmed in hopper";
            } else {
              m.stage = "NAV_TO_SHOOT";
              m.shootPose = findBestShootingPose(this.x, this.y, this.alliance);
              m.waypoints = planPath(this.x, this.y, m.shootPose.x, m.shootPose.y);
              m.wpIndex = 1;
            }
          }
        } else if (m.stage === "NAV_TO_TOWER") {
          this.owner =
            this.simMode === "auto" ? "Autonomous Cycle" : "Endgame Climb";
          this.task = "Navigate to Tower";
          this.reason = "Following obstacle-cleared route to Tower standoff pose";
          this.activeTargetRpm = 0;
          this.planner = this._formatPlannerTelemetry(
            "Navigate to Tower",
            m.waypoints,
            m.wpIndex,
            m.towerPose.x,
            m.towerPose.y,
            m.towerPose.headingDeg
          );
          const isLastWp = m.wpIndex >= m.waypoints.length - 1;
          const wp = m.waypoints[Math.min(m.wpIndex, m.waypoints.length - 1)] || [
            m.towerPose.x,
            m.towerPose.y,
          ];
          const reached = this._driveToward(
            wp[0],
            wp[1],
            isLastWp ? m.towerPose.headingDeg : null,
            0.72
          );
          if (reached) {
            if (!isLastWp) {
              m.wpIndex += 1;
            } else {
              m.stage = "PREP_CLIMB";
              this.planner.active = false;
            }
          }
        } else if (m.stage === "PREP_CLIMB") {
          this.fwdCmd = 0;
          this.turnCmd = 0;
          this.task = "Preparing Climber Arm (20.0°)";
          this.reason = "Moving climber arm to L1 prep angle (20.0°)";
          this.climberTargetDeg = 20.0;
          if (Math.abs(this.climberAngleDeg - 20.0) <= 2.2) {
            m.stage = "CLIMB_L1";
          }
        } else if (m.stage === "CLIMB_L1") {
          this.fwdCmd = 0;
          this.turnCmd = 0;
          this.task = "Climb L1";
          this.reason = "Pulling climber arm to L1 target angle (99.0°)";
          this.climberTargetDeg = 99.0;
          if (Math.abs(this.climberAngleDeg - 99.0) <= 2.2) {
            this.armAtTarget = true;
            this.climberMotorPct = 0;
            this.lastOutcome = "SUCCEEDED";
            this.task = "Endgame L1 Climb Complete (Arm at 99.0°)";
            this.reason =
              "Arm at Target (Unverified - No Load/Engagement Sensor)";
            this.mission = null;
          }
        }
      } else {
        // Manual control
        this.planner.active = false;
        this.owner = "Manual";
        if (nowMs < this.manualInputExpireMs && this.simMode !== "auto") {
          this.fwdCmd = this.manualFwd;
          this.turnCmd = this.manualTurn;
        } else {
          this.fwdCmd = 0;
          this.turnCmd = 0;
        }
        if (nowMs < this.holdExpireMs && this.activeHold && this.simMode !== "auto") {
          if (this.activeHold === "intake") {
            this.intakePct = 0.85;
            this.feederPct = 0.5;
            this.task = "Manual Intake Active";
          } else if (this.activeHold === "eject") {
            this.intakePct = -0.8;
            this.feederPct = -0.8;
            this.task = "Manual Eject Active";
          } else if (this.activeHold === "climb_up") {
            this.climberTargetDeg = 170.0;
            this.task = "Manual Climber Raise";
          } else if (this.activeHold === "climb_down") {
            this.climberTargetDeg = 10.6;
            this.task = "Manual Climber Lower";
          }
        } else {
          this.intakePct = 0;
          this.feederPct = 0;
          this.climberTargetDeg = null;
          this.climberMotorPct = 0;
        }
      }

      // Update shooter flywheel RPM physics
      const rpmCap = this.faults.shooter_weak ? 2900 : 5200;
      const effTarget = Math.min(rpmCap, this.activeTargetRpm);
      const rpmRate = effTarget > this.leftRpm ? 4800 * dt : 3200 * dt;
      if (Math.abs(effTarget - this.leftRpm) <= rpmRate) {
        this.leftRpm = effTarget;
      } else {
        this.leftRpm += Math.sign(effTarget - this.leftRpm) * rpmRate;
      }
      this.rightRpm = this.leftRpm;
      if (
        this.activeTargetRpm > 0 &&
        Math.abs(this.leftRpm - this.activeTargetRpm) <= 100
      ) {
        this.dwellSec = Math.min(1.0, this.dwellSec + dt);
      } else {
        this.dwellSec = 0;
      }
      if (this.shotCooldownSec > 0) {
        this.shotCooldownSec = Math.max(0, this.shotCooldownSec - dt);
      }

      // Update climber arm physics
      if (this.climberTargetDeg !== null && !this.faults.climber_sensor) {
        const diff = this.climberTargetDeg - this.climberAngleDeg;
        if (Math.abs(diff) <= 1.2) {
          this.climberAngleDeg = this.climberTargetDeg;
          this.climberMotorPct = 0;
          this.armAtTarget = true;
        } else {
          const stepDeg = Math.sign(diff) * 45.0 * dt;
          this.climberAngleDeg = Math.max(
            10.6,
            Math.min(170.0, this.climberAngleDeg + stepDeg)
          );
          this.climberMotorPct = Math.sign(diff) * 0.8;
          this.armAtTarget = false;
        }
      }

      // Integrate chassis motion with obstacle collision protection
      const scale = this.maxSpeedPct / 100.0;
      const vCmd = this.fwdCmd * 4.2 * scale;
      const wCmd = this.turnCmd * 220.0 * scale;
      this.speedMps = vCmd;
      this.angularVelDps = wCmd;
      const nextHeading = wrapDeg(this.headingDeg + wCmd * dt);
      const rad = degToRad(nextHeading);
      const nx = this.x + vCmd * Math.cos(rad) * dt;
      const ny = this.y + vCmd * Math.sin(rad) * dt;

      if (isPointClear(nx, ny, HALF_BUMPER)) {
        this.x = nx;
        this.y = ny;
        this.headingDeg = nextHeading;
        this.isColliding = false;
      } else if (isPointClear(nx, this.y, HALF_BUMPER)) {
        this.x = nx;
        this.headingDeg = nextHeading;
        this.isColliding = false;
      } else if (isPointClear(this.x, ny, HALF_BUMPER)) {
        this.y = ny;
        this.headingDeg = nextHeading;
        this.isColliding = false;
      } else {
        this.headingDeg = nextHeading;
        this.speedMps = 0;
        if (Math.abs(vCmd) > 0.05 && !this.isColliding) {
          this.isColliding = true;
          this.collisionCount += 1;
        }
      }

      // Ball pickup when front intake reaches ball
      if (this.estimatedBalls < 3) {
        const intakeX = this.x + 0.42 * Math.cos(degToRad(this.headingDeg));
        const intakeY = this.y + 0.42 * Math.sin(degToRad(this.headingDeg));
        for (let i = this.balls.length - 1; i >= 0; i--) {
          const b = this.balls[i];
          if (
            Math.hypot(b.x - intakeX, b.y - intakeY) <= 0.52 ||
            Math.hypot(b.x - this.x, b.y - this.y) <= 0.56
          ) {
            this.balls.splice(i, 1);
            this.estimatedBalls += 1;
            this.ballsAcquired += 1;
            break;
          }
        }
      }
    }

    handleAction(payload) {
      const action = payload.action || "";
      if (action === "init_session") {
        this.activeSessionId = payload.session_id || "standalone_session";
        return { ok: true, active_session_id: this.activeSessionId };
      }
      if (!this.activeSessionId && payload.session_id) {
        this.activeSessionId = payload.session_id;
      }

      switch (action) {
        case "stop":
        case "stop_disable":
          this.motionInhibited = true;
          this.mission = null;
          this.planner.active = false;
          this.fullMatchAuto = false;
          this.autoContinuationAuthorized = false;
          this.owner = "Paused / Disabled";
          this.task = "Stopped (Software Hold Safe)";
          this.reason =
            "Software Stop pressed - click Resume manual control when ready";
          this.lastOutcome = "ABORTED_STOP";
          return { ok: true };

        case "cancel":
          this.mission = null;
          this.planner.active = false;
          this.fullMatchAuto = false;
          this.autoContinuationAuthorized = false;
          this.owner = "Manual";
          this.task = "Manual Drive";
          this.reason = "Assistance cancelled (Driver in control)";
          this.lastOutcome = "CANCELLED";
          return { ok: true };

        case "manual_drive":
          this.motionInhibited = false;
          this.mission = null;
          this.planner.active = false;
          this.fullMatchAuto = false;
          this.autoContinuationAuthorized = false;
          if (this.simMode === "disabled") {
            this.simMode = "teleop";
            this.periodStartSec = Date.now() / 1000;
            this.periodDurationSec = 140.0;
          }
          this.owner = "Manual";
          this.task = "Manual Drive";
          this.reason = "Manual control resumed by operator";
          return { ok: true };

        case "drive":
          if (this.simMode === "auto") {
            return { ok: false, error: "autonomous_mode_active" };
          }
          this.manualFwd = Number(payload.fwd || 0);
          this.manualTurn = Number(payload.turn || 0);
          this.manualInputExpireMs = Date.now() + 450;
          return { ok: true };

        case "hold_mechanism":
          if (this.simMode === "auto") {
            return { ok: false, error: "autonomous_mode_active" };
          }
          this.activeHold = payload.active ? payload.mechanism : null;
          this.holdExpireMs = payload.active ? Date.now() + 500 : 0;
          return { ok: true };

        case "release_all":
          this.manualFwd = 0;
          this.manualTurn = 0;
          this.manualInputExpireMs = 0;
          this.activeHold = null;
          this.holdExpireMs = 0;
          return { ok: true };

        case "collect":
          if (this.simMode === "auto") {
            return { ok: false, error: "autonomous_mode_active" };
          }
          this._startMission("collect", "COLLECT");
          return { ok: true };

        case "aim_shoot":
          if (this.simMode === "auto") {
            return { ok: false, error: "autonomous_mode_active" };
          }
          this._startMission("aim_shoot", "AIM_SHOOT");
          return { ok: true };

        case "start_cycle":
          if (this.simMode === "auto") {
            return { ok: false, error: "autonomous_mode_active" };
          }
          this.fullMatchAuto = false;
          this.interactiveAutoplay = false;
          this._startMission("cycle", "DECIDE");
          return { ok: true };

        case "start_full_match_auto":
          this.simMode = "auto";
          this.autoRoutine = "full_auto";
          this.interactiveAutoplay = true;
          this.fullMatchAuto = true;
          this.autoContinuationAuthorized = true;
          this.endgameArmed = true;
          this.periodStartSec = Date.now() / 1000;
          this.periodDurationSec = 20.0;
          if (this.estimatedBalls < 3) this.estimatedBalls = 3;
          this._startMission("cycle", "DECIDE");
          return { ok: true };

        case "set_auto_routine":
          this.autoRoutine =
            payload.routine === "full_auto" ? "full_auto" : "do_nothing";
          return { ok: true, auto_routine: this.autoRoutine };

        case "set_mode": {
          const m = payload.mode || "teleop";
          this.simMode = m;
          this.fullMatchAuto = false;
          this.autoContinuationAuthorized = false;
          this.periodStartSec = Date.now() / 1000;
          if (m === "auto") {
            this.periodDurationSec = 20.0;
            this.motionInhibited = false;
            if (this.autoRoutine === "full_auto") {
              if (this.estimatedBalls < 3) this.estimatedBalls = 3;
              this._startMission("full_auto", "NAV_TO_SHOOT");
            } else {
              this.mission = null;
              this.planner.active = false;
              this.owner = "Autonomous Cycle";
              this.task = "Auto - Do Nothing (Hold Safe)";
              this.reason =
                "Holding 0.0 outputs for 20s Autonomous period (Do Nothing default)";
            }
          } else if (m === "endgame") {
            this.periodDurationSec = 30.0;
            this.endgameArmed = true;
            this._startMission("cycle", "NAV_TO_TOWER");
          } else if (m === "disabled") {
            this.mission = null;
            this.planner.active = false;
            this.owner = "Paused / Disabled";
            this.task = "Robot Disabled";
            this.reason = "Robot is Disabled - all motor outputs zeroed";
          } else {
            this.periodDurationSec = 140.0;
            this.mission = null;
            this.planner.active = false;
            this.owner = "Manual";
            this.task = "Manual Drive";
            this.reason =
              "Nominal - Ready for Driver or Shared-Autonomy Commands";
          }
          return { ok: true, sim_mode: this.simMode };
        }

        case "toggle_endgame_arm":
          this.endgameArmed = !this.endgameArmed;
          if (this.endgameArmed && this._computeMatchSnapshot().is_endgame) {
            this._startMission("cycle", "NAV_TO_TOWER");
          }
          return { ok: true, endgame_armed: this.endgameArmed };

        case "set_alliance":
          this.resetScenario(payload.alliance === "red" ? "Red" : "Blue");
          return { ok: true, alliance: this.alliance };

        case "reset_scenario":
          this.resetScenario(this.alliance);
          return { ok: true };

        case "toggle_fault": {
          const f = payload.fault;
          if (f && f in this.faults) {
            this.faults[f] = !this.faults[f];
          }
          return { ok: true, faults: { ...this.faults } };
        }

        case "tune":
          if (payload.target_rpm !== undefined) {
            this.targetRpm = Math.max(
              2500,
              Math.min(5200, Number(payload.target_rpm))
            );
          }
          if (payload.max_speed_pct !== undefined) {
            this.maxSpeedPct = Math.max(
              25,
              Math.min(100, Number(payload.max_speed_pct))
            );
          }
          return { ok: true };

        default:
          return { ok: true };
      }
    }

    getState() {
      const obs = this._computeObservedBall();
      const matchSnap = this._computeMatchSnapshot();
      const hubX = this.alliance === "Red" ? 11.915 : 4.625;
      const hubY = 4.035;
      const desiredHubHeading = wrapDeg(
        radToDeg(Math.atan2(hubY - this.y, hubX - this.x)) + 180
      );
      const hubAlignErr = wrapDeg(desiredHubHeading - this.headingDeg);
      const loopHealthy = !this.faults.loop_stall;
      const loopAgeMs = loopHealthy ? 8.0 : 850.0;
      const nowSec = Number((Date.now() / 1000).toFixed(3));

      return {
        connected: true,
        http_server_time: nowSec,
        server_time: nowSec,
        last_control_tick_time: Number((this.lastTickWallMs / 1000).toFixed(3)),
        control_loop_age_ms: loopAgeMs,
        loop_healthy: loopHealthy,
        loop_error: loopHealthy ? "" : "Control Loop Stalled",
        step_count: this.stepCount,
        measured_loop_hz: loopHealthy ? 50.0 : 0.0,
        sim_mode: this.simMode,
        alliance: this.alliance,
        active_session_id: this.activeSessionId,
        auto_routine: this.autoRoutine,
        interactive_autoplay: this.fullMatchAuto,
        standalone_browser_engine: true,
        tuning: {
          target_rpm: this.targetRpm,
          max_speed_pct: this.maxSpeedPct,
        },
        planner: this.planner,
        four_questions: {
          who_is_driving: loopHealthy ? this.owner : "FAULT - Control Loop Frozen",
          what_is_it_doing: this.task,
          what_does_it_see: obs
            ? `Fuel Ball #${obs.id} at ${obs.distance_m.toFixed(2)}m (${obs.bearing_deg >= 0 ? "+" : ""}${obs.bearing_deg.toFixed(1)}°)`
            : "No Fuel ball in ±36° front camera view",
          why_stopped_or_waiting: loopHealthy
            ? this.reason
            : "Control loop stopped advancing; motion inhibited",
        },
        supervisor: {
          owner: this.owner,
          task: this.task,
          reason: this.reason,
          last_outcome: this.lastOutcome,
          endgame_armed: this.endgameArmed,
          motion_inhibited: this.motionInhibited,
          loop_fault_latched: !loopHealthy,
          override_count: this.overrideCount,
          takeover_latency_ms: 4.2,
          cancellation_latency_ms: 3.8,
          manual_output_latency_ms: 5.1,
          detection_to_output_latency_ms: 6.4,
          input_receipt_to_output_latency_ms: 4.9,
        },
        lifecycle: { ...this.lifecycle },
        pose: {
          est_x: Number(this.x.toFixed(4)),
          est_y: Number(this.y.toFixed(4)),
          est_heading_deg: Number(this.headingDeg.toFixed(3)),
          true_x: Number(this.x.toFixed(4)),
          true_y: Number(this.y.toFixed(4)),
          true_heading_deg: Number(this.headingDeg.toFixed(3)),
          speed_mps: Number(this.speedMps.toFixed(3)),
          angular_vel_dps: Number(this.angularVelDps.toFixed(2)),
          fwd_cmd: Number(this.fwdCmd.toFixed(3)),
          is_colliding: this.isColliding,
          collision_count: this.collisionCount,
          hub_align_err_deg: Number(hubAlignErr.toFixed(1)),
          speed_multiplier_pct: this.maxSpeedPct,
          watchdog_fed: loopHealthy,
          pose_healthy: true,
        },
        fuel: {
          left_rpm: Math.round(this.leftRpm),
          right_rpm: Math.round(this.rightRpm),
          target_rpm: this.targetRpm,
          at_speed:
            this.activeTargetRpm > 0 &&
            Math.abs(this.leftRpm - this.activeTargetRpm) <= 100,
          sustained_ready: this.dwellSec >= 0.15,
          intake_Roller_pct: Number(this.intakePct.toFixed(2)),
          feeder_pct: Number(this.feederPct.toFixed(2)),
          estimated_balls: this.estimatedBalls,
          inventory_known: true,
          inventory_confidence: "SIMULATED_ONLY (Not Hardware Verified)",
          shots_fired: this.shotsFired,
          balls_acquired: this.ballsAcquired,
          confirmed_pickup_count: this.ballsAcquired,
        },
        climber: {
          angle_deg: Number(this.climberAngleDeg.toFixed(1)),
          motor_pct: Number(this.climberMotorPct.toFixed(2)),
          sensor_healthy: !this.faults.climber_sensor,
          arm_at_target: this.armAtTarget,
          is_hanging: false,
          hang_latched: false,
          climb_verified: false,
          status_text: this.faults.climber_sensor
            ? "FAULT: Potentiometer Out of Range (0.00V)"
            : this.armAtTarget
            ? "Arm at Target (Unverified - No Load/Engagement Sensor)"
            : "In Transit / Idle",
        },
        vision: {
          camera_lost: this.faults.camera_lost,
          mode: "SIMULATED",
          observed_ball: obs,
        },
        match: matchSnap,
        faults: { ...this.faults },
        world: {
          balls: this.balls.map((b) => ({
            id: b.id,
            x: Number(b.x.toFixed(4)),
            y: Number(b.y.toFixed(4)),
          })),
          score_blue: this.scoreBlue,
          score_red: this.scoreRed,
          inactive_hub_shots: this.inactiveHubShots,
          recent_shots: this.recentShots,
        },
      };
    }
  }

  window.GhostBotsStandaloneEngine = new StandaloneSimEngine();
})();
