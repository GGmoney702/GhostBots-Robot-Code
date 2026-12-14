/* GhostBots 10070 Robot Simulator frontend & 3D field renderer */

(function () {
  "use strict";

  // Backend connection and session state
  const isStaticOrPortableHost =
    window.location.protocol === "file:" ||
    Boolean(window.__GHOSTBOTS_PORTABLE_BUILD) ||
    window.location.search.includes("standalone=1") ||
    /(\.github\.io|\.pages\.dev|\.vercel\.app|\.netlify\.app)$/i.test(
      window.location.hostname || ""
    );

  let useStandaloneEngine =
    isStaticOrPortableHost && Boolean(window.GhostBotsStandaloneEngine);

  let API_BASE = window.location.protocol.startsWith("http")
    ? window.location.origin
    : "http://127.0.0.1:8765";

  function enableStandaloneEngine() {
    if (window.GhostBotsStandaloneEngine) {
      useStandaloneEngine = true;
      sendAction({ action: "init_session" });
      pollPythonState();
    }
  }

  let clientSessionId =
    "sess_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);

  let latestState = null;
  let lastHttpPacketMs = 0;
  let lastSeenStepCount = -1;
  let lastStepAdvanceMs = 0;
  let isConnected = false;
  let wasConnected = false;
  let isLoopHealthy = false;
  let isSupersededByAnotherTab = false;
  let initSessionInFlight = false;
  let consecutivePollFailures = 0;
  let inputSeq = 0;
  let isPolling = false;

  // Transient user-facing rejection or info message
  let transientBannerMsg = "";
  let transientBannerLevel = "warn"; // "warn" | "err" | "info"
  let transientBannerUntilMs = 0;

  function showTransientNotice(msg, level = "warn", durationMs = 4500) {
    transientBannerMsg = msg;
    transientBannerLevel = level;
    transientBannerUntilMs = performance.now() + durationMs;
    renderAlertBanners();
  }

  function clearTransientNotice() {
    transientBannerMsg = "";
    transientBannerUntilMs = 0;
    renderAlertBanners();
  }

  function translateRejectionError(errorCode) {
    switch (errorCode) {
      case "superseded_session":
      case "retired_session":
        return "Another tab has control.";
      case "unregistered_session":
      case "uninitialized_session":
        return "Session is not registered yet. Click “Take Control in This Tab” to enable controls.";
      case "autonomous_mode_active":
        return "Manual controls are unavailable during Autonomous.";
      case "motion_inhibited":
        return "Simulation stopped. Resume manually when ready.";
      case "Control loop unhealthy; motion rejected":
        return "Control loop stalled.";
      case "stale_sequence":
        return "Out-of-order input packet ignored.";
      default:
        return errorCode
          ? `Action rejected by robot controller: ${errorCode}`
          : "Action rejected by robot controller.";
    }
  }

  async function sendAction(payload) {
    if (payload.action === "init_session") {
      initSessionInFlight = true;
    }
    try {
      const bodyObj = Object.assign({ session_id: clientSessionId }, payload);
      if (useStandaloneEngine && window.GhostBotsStandaloneEngine) {
        const data = window.GhostBotsStandaloneEngine.handleAction(bodyObj);
        if (data && data.ok === false) {
          const errCode = data.error || "rejected";
          const friendly = translateRejectionError(errCode);
          showTransientNotice(friendly, "warn", 4500);
          return { ok: false, error: errCode };
        }
        if (payload.action === "init_session" || payload.action === "manual_drive") {
          isSupersededByAnotherTab = false;
          clearTransientNotice();
        }
        return data || { ok: true };
      }
      const res = await fetch(API_BASE + "/action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(bodyObj),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok || (data && data.ok === false)) {
        const errCode = (data && data.error) || `HTTP ${res.status}`;
        if (errCode === "superseded_session" || errCode === "retired_session") {
          isSupersededByAnotherTab = true;
          clearLocalHeldInputsOnly();
        }
        const friendly = translateRejectionError(errCode);
        showTransientNotice(
          friendly,
          errCode === "superseded_session" ||
            errCode === "Control loop unhealthy; motion rejected"
            ? "err"
            : "warn",
          5000
        );
        return { ok: false, error: errCode };
      }
      if (payload.action === "init_session") {
        isSupersededByAnotherTab = false;
        clearTransientNotice();
      } else if (payload.action === "manual_drive") {
        clearTransientNotice();
      }
      return data || { ok: true };
    } catch (_err) {
      showTransientNotice("Connection lost.", "err", 4000);
      return { ok: false, error: "network_error" };
    } finally {
      if (payload.action === "init_session") {
        initSessionInFlight = false;
      }
    }
  }

  async function reclaimSessionOwnership() {
    clearLocalHeldInputsOnly();
    inputSeq = 0;
    clientSessionId =
      "sess_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
    const res = await sendAction({ action: "init_session" });
    if (res && res.ok) {
      isSupersededByAnotherTab = false;
      showTransientNotice(
        "This tab now has control. Robot state was not changed.",
        "info",
        3200
      );
    }
    return res;
  }

  // Acquire session once on initial page load without enabling or resuming motion
  sendAction({ action: "init_session" });

  // Manual Driving, Mechanism Holds & 50 ms Lease Renewal
  const keysDown = new Set();
  const padDirsDown = new Set();
  const activeHolds = new Set();

  function clearLocalHeldInputsOnly() {
    keysDown.clear();
    padDirsDown.clear();
    activeHolds.clear();
    updatePadVisuals();
    updateHoldButtonVisuals();
  }

  function computeCurrentDriveCommand() {
    let fwd = 0.0;
    let turn = 0.0;
    if (
      keysDown.has("w") ||
      keysDown.has("arrowup") ||
      padDirsDown.has("fwd")
    ) {
      fwd += 0.85;
    }
    if (
      keysDown.has("s") ||
      keysDown.has("arrowdown") ||
      padDirsDown.has("rev")
    ) {
      fwd -= 0.85;
    }
    if (
      keysDown.has("a") ||
      keysDown.has("arrowleft") ||
      padDirsDown.has("left")
    ) {
      turn += 0.75;
    }
    if (
      keysDown.has("d") ||
      keysDown.has("arrowright") ||
      padDirsDown.has("right")
    ) {
      turn -= 0.75;
    }
    return {
      fwd: Math.max(-1.0, Math.min(1.0, fwd)),
      turn: Math.max(-1.0, Math.min(1.0, turn)),
    };
  }

  function sendDrivePacket(fwd, turn) {
    inputSeq += 1;
    return sendAction({ action: "drive", fwd, turn, seq: inputSeq });
  }

  function startMechanismHold(mech) {
    if (latestState && latestState.sim_mode === "auto") {
      showTransientNotice("Manual controls are unavailable during Autonomous.", "warn");
      return;
    }
    if (latestState && latestState.supervisor && latestState.supervisor.motion_inhibited) {
      showTransientNotice("Simulation stopped. Resume manually when ready.", "warn");
      return;
    }
    activeHolds.add(mech);
    updateHoldButtonVisuals();
    inputSeq += 1;
    sendAction({
      action: "hold_mechanism",
      mechanism: mech,
      active: true,
      seq: inputSeq,
    });
  }

  function stopMechanismHold(mech) {
    const wasHeld = activeHolds.has(mech);
    activeHolds.delete(mech);
    updateHoldButtonVisuals();
    if (wasHeld) {
      inputSeq += 1;
      sendAction({
        action: "hold_mechanism",
        mechanism: mech,
        active: false,
        seq: inputSeq,
      });
    }
  }

  function startPadDrive(dir) {
    if (latestState && latestState.sim_mode === "auto") {
      showTransientNotice("Manual controls are unavailable during Autonomous.", "warn");
      return;
    }
    if (latestState && latestState.supervisor && latestState.supervisor.motion_inhibited) {
      showTransientNotice("Simulation stopped. Resume manually when ready.", "warn");
      return;
    }
    padDirsDown.add(dir);
    updatePadVisuals();
    const { fwd, turn } = computeCurrentDriveCommand();
    sendDrivePacket(fwd, turn);
  }

  function stopPadDrive(dir) {
    if (!padDirsDown.has(dir)) return;
    padDirsDown.delete(dir);
    updatePadVisuals();
    const { fwd, turn } = computeCurrentDriveCommand();
    sendDrivePacket(fwd, turn);
  }

  function releaseAllControls() {
    const hadAny =
      keysDown.size > 0 || padDirsDown.size > 0 || activeHolds.size > 0;
    keysDown.clear();
    padDirsDown.clear();
    for (const mech of Array.from(activeHolds)) {
      inputSeq += 1;
      sendAction({
        action: "hold_mechanism",
        mechanism: mech,
        active: false,
        seq: inputSeq,
      });
    }
    activeHolds.clear();
    updatePadVisuals();
    updateHoldButtonVisuals();
    if (hadAny && !isSupersededByAnotherTab) {
      sendDrivePacket(0.0, 0.0);
      inputSeq += 1;
      sendAction({ action: "release_all", seq: inputSeq });
    }
  }

  function releaseAllControlsIfActive() {
    if (keysDown.size > 0 || padDirsDown.size > 0 || activeHolds.size > 0) {
      releaseAllControls();
    }
  }

  function isEngineeringDrawerOpen() {
    const drawer = document.getElementById("engineeringDrawer");
    return Boolean(drawer && !drawer.classList.contains("hidden"));
  }

  function shouldIgnoreKeyboardDrive(e) {
    if (e.ctrlKey || e.altKey || e.metaKey) return true;
    // Suppress keyboard driving whenever the Engineering drawer is open, independent of focus
    if (isEngineeringDrawerOpen()) return true;
    const el = document.activeElement || e.target;
    if (!el) return false;
    const tag = (el.tagName || "").toUpperCase();
    if (
      tag === "INPUT" ||
      tag === "SELECT" ||
      tag === "TEXTAREA" ||
      el.isContentEditable
    ) {
      return true;
    }
    return false;
  }

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (isEngineeringDrawerOpen()) {
        e.preventDefault();
        setEngineeringDrawerOpen(false);
        return;
      }
      const btnCancel = document.getElementById("btnCancelAssist");
      if (btnCancel && !btnCancel.disabled) {
        e.preventDefault();
        sendAction({ action: "cancel" });
      }
      return;
    }
    if (shouldIgnoreKeyboardDrive(e)) return;
    const k = e.key.toLowerCase();
    if (
      [
        "w",
        "a",
        "s",
        "d",
        "arrowup",
        "arrowdown",
        "arrowleft",
        "arrowright",
      ].includes(k)
    ) {
      e.preventDefault();
      if (latestState && latestState.sim_mode === "auto") {
        showTransientNotice(
          "Manual controls are unavailable during Autonomous.",
          "warn"
        );
        return;
      }
      if (
        latestState &&
        latestState.supervisor &&
        latestState.supervisor.motion_inhibited
      ) {
        showTransientNotice(
          "Simulation stopped. Resume manually when ready.",
          "warn"
        );
        return;
      }
      keysDown.add(k);
      updatePadVisuals();
      const { fwd, turn } = computeCurrentDriveCommand();
      sendDrivePacket(fwd, turn);
    }
  });

  window.addEventListener("keyup", (e) => {
    const k = e.key.toLowerCase();
    if (keysDown.has(k)) {
      keysDown.delete(k);
      updatePadVisuals();
      const { fwd, turn } = computeCurrentDriveCommand();
      sendDrivePacket(fwd, turn);
    }
  });

  window.addEventListener("blur", releaseAllControlsIfActive);
  window.addEventListener("pointercancel", releaseAllControlsIfActive);
  window.addEventListener("pagehide", releaseAllControls);
  window.addEventListener("beforeunload", releaseAllControls);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) releaseAllControlsIfActive();
  });

  // 50 ms lease renewal heartbeat (server lease is 250 ms)
  setInterval(() => {
    if (isSupersededByAnotherTab || !isConnected) return;
    if (keysDown.size > 0 || padDirsDown.size > 0) {
      const { fwd, turn } = computeCurrentDriveCommand();
      sendDrivePacket(fwd, turn);
    }
    if (activeHolds.size > 0) {
      for (const mech of activeHolds) {
        inputSeq += 1;
        sendAction({
          action: "hold_mechanism",
          mechanism: mech,
          active: true,
          seq: inputSeq,
        });
      }
    }
  }, 50);

  function updatePadVisuals() {
    const fwdActive =
      keysDown.has("w") || keysDown.has("arrowup") || padDirsDown.has("fwd");
    const revActive =
      keysDown.has("s") || keysDown.has("arrowdown") || padDirsDown.has("rev");
    const leftActive =
      keysDown.has("a") || keysDown.has("arrowleft") || padDirsDown.has("left");
    const rightActive =
      keysDown.has("d") ||
      keysDown.has("arrowright") ||
      padDirsDown.has("right");

    const map = [
      ["padFwd", fwdActive],
      ["padRev", revActive],
      ["padLeft", leftActive],
      ["padRight", rightActive],
    ];
    for (const [id, active] of map) {
      const el = document.getElementById(id);
      if (el) el.classList.toggle("pressed", active);
    }
  }

  function updateHoldButtonVisuals() {
    const map = [
      ["holdIntakeBtn", "intake"],
      ["holdEjectBtn", "eject"],
      ["holdClimbUpBtn", "climb_up"],
      ["holdClimbDownBtn", "climb_down"],
    ];
    for (const [id, mech] of map) {
      const el = document.getElementById(id);
      if (el) el.classList.toggle("holding", activeHolds.has(mech));
    }
  }

  // Plain-Language Status Helpers & Alert Banner Logic
  function formatPlainTask(rawTask, simMode, motionInhibited, loopHealthy) {
    if (!loopHealthy) return "Control loop stalled (Motion inhibited)";
    if (simMode === "disabled") return "Robot Disabled";
    if (motionInhibited) return "Stopped (Software Hold Safe)";
    if (!rawTask) return "Ready for command";

    const map = {
      "Manual Teleop Ready": "Ready for manual driving",
      "Collect Fuel (Vision Assist)": "Collecting Fuel ball",
      "Collect Observed Fuel Ball": "Collecting Fuel ball",
      "Aim & Shoot at Hub": "Aiming & shooting at Hub",
      "Navigate to Shoot Spot": "Driving to shooting spot",
      "Auto Navigate to Shoot Spot": "Autonomous: Driving to shooting spot",
      "Auto Navigate to Shoot Spot Complete":
        "Autonomous: Arrived at shooting spot",
      "Auto Navigate to Tower": "Autonomous: Driving to climbing tower",
      "Auto Navigate to Tower Complete": "Autonomous: Arrived at climbing tower",
      "Auto - Do Nothing (Hold Safe)": "Autonomous: Do Nothing (Safe hold)",
      "Searching / Waiting for Fuel Target":
        "Searching for a Fuel ball in camera view",
      "Patrol to Midfield Vantage": "Patrolling midfield for Fuel balls",
      "Navigate to Tower": "Driving to climbing tower",
      "Climb L1": "Climbing to Level 1 rung",
    };
    return map[rawTask] || rawTask;
  }

  function formatPlainReason(rawReason, st, loopHealthy) {
    if (!loopHealthy) {
      return "The 50 Hz robot control loop stopped advancing. All motor outputs are held at zero until the loop recovers.";
    }
    if (!rawReason) return "Ready.";
    let r = String(rawReason);
    r = r.replace(
      /Shooter RPM (\d+)\/(\d+)/g,
      "Spinning up shooter ($1 / $2 RPM)"
    );
    r = r.replace(
      /Hub INACTIVE \(Shift Wait\)/g,
      "Alliance Hub inactive (Shift wait)"
    );
    r = r.replace(/Aim error ([+-]?\d+\.?\d*°)/g, "Aligning with Hub ($1 error)");
    r = r.replace(/Chassis settling/g, "Settling chassis motion");
    r = r.replace(/^Waiting:\s*Waiting\b/i, "Waiting");
    if (r === "None (Driver in control)") {
      return "Driver has manual control. Use W/A/S/D or choose an assisted action.";
    }
    return r;
  }

  function formatControlOwnerPlain(ownerVal, simMode, motionInhibited, loopHealthy) {
    if (!loopHealthy) return "Fault Lockout (Loop Stalled)";
    if (simMode === "disabled") return "Disabled (No Outputs)";
    if (motionInhibited) return "Stopped (Software Hold Safe)";
    switch (ownerVal) {
      case "Manual":
        return "Driver (Manual Control)";
      case "Assisted":
        return "Driver Assistance Routine";
      case "Autonomous Cycle":
        return simMode === "auto"
          ? "Autonomous Period Routine"
          : "Autonomous Cycle (Teleop)";
      case "Endgame Climb":
        return "Endgame Climb Routine";
      case "Paused / Disabled":
        return "Stopped (Software Hold Safe)";
      case "Fault":
        return "Safety Interlock / Fault";
      default:
        return ownerVal || "Driver (Manual Control)";
    }
  }

  function formatOperatingModePlain(simMode) {
    switch (simMode) {
      case "teleop":
        return "Teleop (Driver + Assist)";
      case "auto":
        return "Autonomous Period (20s)";
      case "endgame":
        return "Endgame Period (Last 30s)";
      case "disabled":
        return "Disabled";
      case "test":
        return "Test Mode";
      default:
        return simMode || "Teleop";
    }
  }

  function formatInventoryConfidenceBadge(confStr) {
    const s = String(confStr || "").toUpperCase();
    if (s.includes("MEASURED")) {
      return { label: "Measured Sensor", cls: "source-tag tag-measured" };
    }
    if (s.includes("SIMULATED")) {
      return { label: "Simulated", cls: "source-tag tag-sim" };
    }
    return { label: "Unavailable", cls: "source-tag tag-unavail" };
  }

  function renderAlertBanners() {
    const nowMs = performance.now();
    const primaryBanner = document.getElementById("primaryAlertBanner");
    const primaryText = document.getElementById("primaryAlertText");
    const btnReclaim = document.getElementById("btnBannerReclaim");
    const btnResume = document.getElementById("btnBannerResume");
    const btnUnstall = document.getElementById("btnBannerUnstall");

    if (!primaryBanner || !primaryText) return;

    btnReclaim.style.display = "none";
    btnResume.style.display = "none";
    btnUnstall.style.display = "none";

    // Priority 1: Connection lost
    if (!isConnected) {
      primaryBanner.className = "status-banner banner-err";
      primaryText.textContent =
        "Connection lost. Waiting for Python robot server (sim_server.py) on 127.0.0.1...";
      return;
    }

    // Priority 2: Control loop stalled
    if (!isLoopHealthy) {
      primaryBanner.className = "status-banner banner-err";
      const detail =
        latestState && latestState.loop_error
          ? ` (${latestState.loop_error})`
          : "";
      primaryText.textContent = `Control loop stalled${detail}. HTTP server is reachable, but the 50 Hz robot loop is not advancing; all outputs are zeroed.`;
      if (latestState && latestState.faults && latestState.faults.loop_stall) {
        btnUnstall.style.display = "inline-block";
      }
      return;
    }

    // Priority 3: Another tab has control
    if (isSupersededByAnotherTab) {
      primaryBanner.className = "status-banner banner-warn";
      primaryText.textContent =
        "Another tab has control. Controls in this window are read-only until you take control here.";
      btnReclaim.style.display = "inline-block";
      return;
    }

    // Priority 4: Transient rejection / notification
    if (transientBannerMsg && nowMs < transientBannerUntilMs) {
      const cls =
        transientBannerLevel === "err"
          ? "banner-err"
          : transientBannerLevel === "info"
          ? "banner-info"
          : "banner-warn";
      primaryBanner.className = `status-banner ${cls}`;
      primaryText.textContent = transientBannerMsg;
      if (
        latestState &&
        latestState.supervisor &&
        latestState.supervisor.motion_inhibited
      ) {
        btnResume.style.display = "inline-block";
      }
      return;
    }

    // Priority 5: Simulation stopped (motion_inhibited)
    if (
      latestState &&
      latestState.supervisor &&
      latestState.supervisor.motion_inhibited &&
      latestState.sim_mode !== "disabled"
    ) {
      primaryBanner.className = "status-banner banner-warn";
      primaryText.textContent =
        "Simulation stopped. Resume manually when ready.";
      btnResume.style.display = "inline-block";
      return;
    }

    // Priority 6: Autonomous mode note (only in standalone 20s Auto, not during Full Match Auto transitions)
    if (
      latestState &&
      latestState.sim_mode === "auto" &&
      !latestState.interactive_autoplay
    ) {
      primaryBanner.className = "status-banner banner-info";
      const routineLabel =
        latestState.auto_routine === "full_auto"
          ? "Full Auto (Navigate, Shoot & Climb)"
          : "Do Nothing (Default)";
      primaryText.textContent = `Autonomous mode active (${routineLabel}). Manual controls are unavailable during Autonomous.`;
      return;
    }

    primaryBanner.className = "status-banner hidden";
  }

  // Polling & Full UI Synchronization
  const renderState = {
    initialized: false,
    trueX: 2.55,
    trueY: 4.03,
    trueHeadingRad: 0.0,
    estX: 2.55,
    estY: 4.03,
    estHeadingRad: 0.0,
    climberRad: (99.0 * Math.PI) / 180.0,
    vx: 0.0,
    vy: 0.0,
    omegaRad: 0.0,
    prevServerX: 2.55,
    prevServerY: 4.03,
    prevServerMs: 0,
  };

  async function pollPythonState() {
    if (isPolling) return;
    isPolling = true;
    try {
      let st = null;
      let ok = false;
      if (useStandaloneEngine && window.GhostBotsStandaloneEngine) {
        st = window.GhostBotsStandaloneEngine.getState();
        ok = true;
      } else {
        let res = await fetch(API_BASE + "/state", { cache: "no-store" });
        if (res.ok) {
          st = await res.json();
          if (
            st &&
            st.pose &&
            st.pose.is_colliding === undefined &&
            API_BASE !== "http://127.0.0.1:8766"
          ) {
            API_BASE = "http://127.0.0.1:8766";
            sendAction({ action: "init_session" });
            res = await fetch(API_BASE + "/state", { cache: "no-store" });
            if (res.ok) {
              st = await res.json();
            }
          }
          ok = res.ok;
        }
      }
      if (ok && st) {
        const nowMs = performance.now();
        lastHttpPacketMs = nowMs;
        consecutivePollFailures = 0;
        if (st.step_count !== lastSeenStepCount) {
          const dtServer = Math.max(
            0.015,
            Math.min(0.2, (nowMs - renderState.prevServerMs) / 1000.0)
          );
          if (renderState.initialized && renderState.prevServerMs > 0) {
            const rawVx = (st.pose.true_x - renderState.prevServerX) / dtServer;
            const rawVy = (st.pose.true_y - renderState.prevServerY) / dtServer;
            renderState.vx = renderState.vx * 0.35 + rawVx * 0.65;
            renderState.vy = renderState.vy * 0.35 + rawVy * 0.65;
          }
          renderState.prevServerX = st.pose.true_x;
          renderState.prevServerY = st.pose.true_y;
          renderState.prevServerMs = nowMs;
          renderState.omegaRad =
            ((st.pose.angular_vel_dps || 0.0) * Math.PI) / 180.0;
          lastSeenStepCount = st.step_count;
          lastStepAdvanceMs = nowMs;
        }
        if (!initSessionInFlight) {
          if (
            st.active_session_id &&
            st.active_session_id !== clientSessionId
          ) {
            if (!isSupersededByAnotherTab) {
              isSupersededByAnotherTab = true;
              clearLocalHeldInputsOnly();
            }
          } else if (st.active_session_id === clientSessionId) {
            isSupersededByAnotherTab = false;
          }
        }
        latestState = st;
        updateConnectionAndLoopHealth();
        updateUiFromState(st);
      } else {
        consecutivePollFailures += 1;
      }
    } catch (_e) {
      consecutivePollFailures += 1;
    } finally {
      isPolling = false;
    }
  }

  setInterval(pollPythonState, 20);

  function updateConnectionAndLoopHealth() {
    const nowMs = performance.now();
    const httpAgeMs = nowMs - lastHttpPacketMs;
    const stepFreezeMs = nowMs - lastStepAdvanceMs;
    const httpReachable =
      latestState !== null &&
      consecutivePollFailures < 4 &&
      httpAgeMs < 1800;
    const loopAdvancing =
      httpReachable &&
      latestState.loop_healthy === true &&
      stepFreezeMs < 1600;

    if (
      httpReachable &&
      !wasConnected &&
      !document.hidden &&
      !initSessionInFlight &&
      latestState.active_session_id === null
    ) {
      inputSeq = 0;
      clientSessionId =
        "sess_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
      sendAction({ action: "init_session" });
    }
    wasConnected = httpReachable;
    isConnected = httpReachable;
    isLoopHealthy = loopAdvancing;

    const httpChip = document.getElementById("httpStatusChip");
    const httpText = document.getElementById("httpStatusText");
    const loopChip = document.getElementById("loopStatusChip");
    const loopText = document.getElementById("loopStatusText");
    const offlineCard = document.getElementById("viewportOfflineCard");

    if (!httpReachable) {
      if (httpChip) httpChip.className = "status-chip chip-err";
      if (httpText) httpText.textContent = "Server: Connection lost";
      if (loopChip) loopChip.className = "status-chip chip-err";
      if (loopText) loopText.textContent = "Control Loop: Offline";
      if (offlineCard) offlineCard.classList.remove("hidden");
    } else {
      if (httpChip) httpChip.className = "status-chip chip-ok";
      if (httpText) httpText.textContent = "Server: Connected";
      if (offlineCard) offlineCard.classList.add("hidden");

      if (!loopAdvancing) {
        if (loopChip) loopChip.className = "status-chip chip-err";
        if (loopText) loopText.textContent = "Control Loop: Stalled";
      } else {
        if (loopChip) loopChip.className = "status-chip chip-ok";
        if (loopText) loopText.textContent = "Loop healthy · target 50 Hz";
      }
    }

    renderAlertBanners();
  }

  setInterval(updateConnectionAndLoopHealth, 80);

  function setText(id, val) {
    const el = document.getElementById(id);
    if (el && el.textContent !== String(val)) {
      el.textContent = String(val);
    }
  }

  function updateUiFromState(st) {
    const sup = st.supervisor;
    const pose = st.pose;
    const fuel = st.fuel;
    const climber = st.climber;
    const match = st.match;

    // 1. Header Mode Buttons
    const isFullMatchAuto =
      Boolean(st.interactive_autoplay) && st.sim_mode !== "disabled";
    const modes = [
      ["modeTeleopBtn", "teleop"],
      ["modeAutoBtn", "auto"],
      ["modeEndgameBtn", "endgame"],
      ["modeDisabledBtn", "disabled"],
      ["modeTestBtn", "test"],
    ];
    for (const [id, m] of modes) {
      const btn = document.getElementById(id);
      if (btn) {
        btn.classList.toggle(
          "active",
          st.sim_mode === m && (!isFullMatchAuto || m === "disabled")
        );
      }
    }
    const modeFullMatchAutoBtn = document.getElementById("modeFullMatchAutoBtn");
    if (modeFullMatchAutoBtn) {
      modeFullMatchAutoBtn.classList.toggle("active", isFullMatchAuto);
    }

    // 2. Scoreboard & Match Clock
    setText("scoreBlueVal", st.world.score_blue);
    setText("scoreRedVal", st.world.score_red);
    setText("matchPeriodLabel", match.game_state);
    setText(
      "matchClockDigits",
      match.time_valid ? `${match.period_time.toFixed(1)}s` : "Time Unavailable"
    );

    const hubBadge = document.getElementById("hubShiftBadge");
    if (hubBadge) {
      hubBadge.textContent = `Hub: ${match.hub_status}`;
      hubBadge.className =
        "hub-shift-badge " +
        (match.is_hub_active ? "hub-active" : "hub-inactive");
    }

    // 3. Operating Mode vs Control Owner
    const modePlain = formatOperatingModePlain(st.sim_mode);
    const ownerPlain = formatControlOwnerPlain(
      sup.owner,
      st.sim_mode,
      sup.motion_inhibited,
      isLoopHealthy
    );
    setText("ctrlOperatingModeVal", modePlain);
    setText("ctrlOwnerVal", ownerPlain);
    setText("statusOwnerVal", ownerPlain);
    setText(
      "statusOwnerSub",
      `Operating Mode: ${modePlain} • Alliance: ${st.alliance || "Blue"}`
    );

    // 4. Control Availability & Descriptive Disabled States
    const isAuto = st.sim_mode === "auto";
    const isDisabled = st.sim_mode === "disabled";
    const isInhibited = Boolean(sup.motion_inhibited);
    const isHanging = Boolean(climber.is_hanging || climber.hang_latched);
    const canAct = isConnected && isLoopHealthy && !isSupersededByAnotherTab;
    const canManualDrive =
      canAct && !isAuto && !isDisabled && !isInhibited && !isHanging;
    const canAssist =
      canAct && !isAuto && !isDisabled && !isInhibited && !isHanging;

    let unavailReason = "";
    const availBox = document.getElementById("controlAvailabilityNote");
    if (!isConnected) {
      unavailReason = "Unavailable: Connection lost";
      if (availBox) {
        availBox.className = "control-availability-note note-err";
        availBox.textContent =
          "Controls unavailable: Connection lost to Python simulation server.";
      }
    } else if (!isLoopHealthy) {
      unavailReason = "Unavailable: Control loop stalled";
      if (availBox) {
        availBox.className = "control-availability-note note-err";
        availBox.textContent =
          "Controls unavailable: 50 Hz robot control loop is stalled.";
      }
    } else if (isSupersededByAnotherTab) {
      unavailReason = "Unavailable: Another tab has control";
      if (availBox) {
        availBox.className = "control-availability-note note-warn";
        availBox.textContent =
          "Read-only: Another browser tab currently owns session control.";
      }
    } else if (isAuto) {
      unavailReason = "Unavailable during Autonomous mode";
      if (availBox) {
        availBox.className = "control-availability-note note-warn";
        availBox.textContent =
          "Manual & driver-assist controls are locked out during the 20s Autonomous period.";
      }
    } else if (isDisabled) {
      unavailReason = "Unavailable while Robot is Disabled";
      if (availBox) {
        availBox.className = "control-availability-note note-warn";
        availBox.textContent =
          "Robot is in Disabled mode. Select Teleop above to enable controls.";
      }
    } else if (isHanging) {
      unavailReason = "Locked: Robot is hanging on Tower";
      if (availBox) {
        availBox.className = "control-availability-note note-warn";
        availBox.textContent =
          "Hanging safety interlock active: Drivetrain and shooter are locked while hanging. Use Reset Scenario to clear.";
      }
    } else if (isInhibited) {
      unavailReason = "Stopped - click “Resume manual control” first";
      if (availBox) {
        availBox.className = "control-availability-note note-warn";
        availBox.textContent =
          "Simulation stopped (Hold Safe). Click “Resume manual control” below to drive.";
      }
    } else {
      if (availBox) {
        availBox.className = "control-availability-note note-ok";
        availBox.textContent =
          "Manual driving (W/A/S/D) and shared-autonomy actions are ready.";
      }
    }

    // Update buttons & descriptive subtitles
    const btnResumeManual = document.getElementById("btnResumeManual");
    if (btnResumeManual) {
      btnResumeManual.disabled = !canAct || isAuto;
      btnResumeManual.classList.toggle(
        "primary",
        isInhibited && !isAuto && canAct
      );
      btnResumeManual.classList.toggle(
        "active-action",
        !isInhibited && sup.owner === "Manual" && !isAuto && !isDisabled
      );
      setText(
        "descResumeManual",
        isAuto
          ? "Unavailable during Autonomous mode (switch to Teleop first)"
          : isInhibited
          ? "Clears software stop and restores manual driver control"
          : "Return immediately to direct driver control"
      );
    }

    const btnCollect = document.getElementById("btnCollectFuel");
    if (btnCollect) {
      btnCollect.disabled = !canAssist || isInhibited;
      btnCollect.classList.toggle(
        "active-action",
        sup.owner === "Assisted" && sup.task.includes("Collect")
      );
      setText(
        "descCollectFuel",
        !canAssist || isInhibited
          ? unavailReason
          : "Drive toward the visible yellow Fuel ball and run the front intake"
      );
    }

    const btnAimShoot = document.getElementById("btnAimShoot");
    if (btnAimShoot) {
      btnAimShoot.disabled = !canAssist || isInhibited;
      btnAimShoot.classList.toggle(
        "active-action",
        sup.owner === "Assisted" && sup.task.includes("Shoot")
      );
      setText(
        "descAimShoot",
        !canAssist || isInhibited
          ? unavailReason
          : "Align rear shooter with alliance Hub, spin up to 4000 RPM, and fire"
      );
    }

    const btnStartCycle = document.getElementById("btnStartCycle");
    if (btnStartCycle) {
      btnStartCycle.disabled = !canAssist || isInhibited;
      btnStartCycle.classList.toggle(
        "active-action",
        sup.owner === "Autonomous Cycle" && !isAuto && !isFullMatchAuto
      );
      setText(
        "descStartCycle",
        !canAssist || isInhibited
          ? unavailReason
          : "Continuously collect Fuel, pick closest Hub angle, pre-spin, and score"
      );
    }

    const btnFullMatchAuto = document.getElementById("btnFullMatchAuto");
    if (btnFullMatchAuto) {
      btnFullMatchAuto.disabled = !canAct;
      btnFullMatchAuto.classList.toggle("active-action", isFullMatchAuto);
      setText(
        "descFullMatchAuto",
        !canAct
          ? unavailReason
          : isFullMatchAuto
          ? "Active: 20 seconds Auto + 140 seconds Teleop, with Endgame during the final 30 seconds of Teleop."
          : "20 seconds Auto + 140 seconds Teleop, with Endgame during the final 30 seconds of Teleop."
      );
    }

    const btnCancelAssist = document.getElementById("btnCancelAssist");
    if (btnCancelAssist) {
      const assistRunning =
        sup.owner === "Assisted" ||
        sup.owner === "Autonomous Cycle" ||
        sup.owner === "Endgame Climb";
      btnCancelAssist.disabled = !canAct || (isAuto && !isFullMatchAuto);
      setText(
        "descCancelAssist",
        isAuto && !isFullMatchAuto
          ? "Switch to Teleop or Disabled to exit the Autonomous period"
          : assistRunning
          ? "Stop current routine and return immediately to manual driver control"
          : "No assisted routine is currently running (returns to manual control)"
      );
    }

    // Drive pad & manual mechanism hold buttons
    for (const id of ["padFwd", "padRev", "padLeft", "padRight"]) {
      const el = document.getElementById(id);
      if (el) {
        el.disabled = !canManualDrive;
        el.title = canManualDrive ? "Hold to drive" : unavailReason;
      }
    }
    for (const id of [
      "holdIntakeBtn",
      "holdEjectBtn",
      "holdClimbUpBtn",
      "holdClimbDownBtn",
    ]) {
      const el = document.getElementById(id);
      if (el) {
        const climbLocked =
          (id === "holdClimbUpBtn" || id === "holdClimbDownBtn") &&
          (!climber.sensor_healthy || isHanging);
        el.disabled = !canManualDrive || climbLocked;
        el.title = el.disabled
          ? climbLocked
            ? "Climber locked (sensor fault or hanging interlock)"
            : unavailReason
          : "Press and hold (250 ms safety lease)";
      }
    }

    // Autonomous routine selector buttons
    const routine = st.auto_routine || "do_nothing";
    const btnRoutineNone = document.getElementById("btnRoutineDoNothing");
    const btnRoutineFull = document.getElementById("btnRoutineFullAuto");
    if (btnRoutineNone && btnRoutineFull) {
      btnRoutineNone.classList.toggle("active", routine !== "full_auto");
      btnRoutineFull.classList.toggle("active", routine === "full_auto");
      btnRoutineNone.disabled = !canAct;
      btnRoutineFull.disabled = !canAct;
    }

    // Endgame arm button
    const btnEndgameArm = document.getElementById("btnToggleEndgameArm");
    if (btnEndgameArm) {
      btnEndgameArm.disabled = !canAct;
      btnEndgameArm.classList.toggle("active-action", Boolean(sup.endgame_armed));
      setText(
        "badgeEndgameArm",
        sup.endgame_armed ? "ARMED" : "DISARMED"
      );
      setText(
        "descEndgameArm",
        sup.endgame_armed
          ? "Armed: Autonomous cycle will drive to the Tower and climb Level 1 during Endgame (<= 30s)"
          : "Disarmed: Click to arm Level 1 Tower climb for the Endgame period"
      );
    }

    // 5. Right Column: Hero Current Task & Full Waiting/Stopped Reason
    const plainTask = formatPlainTask(
      sup.task,
      st.sim_mode,
      sup.motion_inhibited,
      isLoopHealthy
    );
    const plainReason = formatPlainReason(sup.reason, st, isLoopHealthy);
    setText("heroCurrentTask", plainTask);
    setText("heroReasonText", plainReason);

    const reasonBox = document.getElementById("heroReasonBox");
    if (reasonBox) {
      if (!isLoopHealthy || sup.owner === "Fault" || sup.loop_fault_latched) {
        reasonBox.className = "hero-reason-box reason-err";
      } else if (
        sup.motion_inhibited ||
        String(sup.reason).startsWith("Waiting") ||
        String(sup.reason).startsWith("Stopped")
      ) {
        reasonBox.className = "hero-reason-box reason-warn";
      } else {
        reasonBox.className = "hero-reason-box";
      }
    }

    // 6. What the Robot Currently Sees (Vision)
    const obs = st.vision.observed_ball;
    const visionTag = document.getElementById("visionSourceTag");
    if (st.vision.camera_lost) {
      setText("statusVisionMain", "Camera fault - No detections available");
      setText(
        "statusVisionSub",
        "Simulated camera fault injected; AprilTag pose and Fuel detection offline"
      );
      if (visionTag) {
        visionTag.textContent = "Offline (Fault)";
        visionTag.className = "source-tag tag-unavail";
      }
    } else if (obs) {
      setText(
        "statusVisionMain",
        `Fuel Ball #${obs.id} at ${obs.distance_m.toFixed(2)} m (${obs.bearing_deg >= 0 ? "+" : ""}${obs.bearing_deg.toFixed(1)}°)`
      );
      setText(
        "statusVisionSub",
        `Field position (${obs.x.toFixed(2)} m, ${obs.y.toFixed(2)} m) • Confidence ${Math.round(obs.confidence * 100)}%`
      );
      if (visionTag) {
        visionTag.textContent = "Simulated Vision";
        visionTag.className = "source-tag tag-sim";
      }
    } else {
      setText("statusVisionMain", "No Fuel ball in ±36° front camera view");
      setText(
        "statusVisionSub",
        `Hub status: ${match.hub_status} • Field balls remaining: ${st.world.balls.length}`
      );
      if (visionTag) {
        visionTag.textContent = "Simulated Vision";
        visionTag.className = "source-tag tag-sim";
      }
    }

    // 7. Fuel Inventory & Confidence
    const invBadge = formatInventoryConfidenceBadge(fuel.inventory_confidence);
    const invTagEl = document.getElementById("fuelSourceTag");
    if (invTagEl) {
      invTagEl.textContent = invBadge.label;
      invTagEl.className = invBadge.cls;
    }
    if (!fuel.inventory_known) {
      setText("statusFuelMain", "Inventory unavailable (No hardware sensor)");
    } else {
      setText(
        "statusFuelMain",
        `${fuel.estimated_balls} ${fuel.estimated_balls === 1 ? "ball" : "balls"} in hopper`
      );
    }
    setText(
      "statusFuelSub",
      `Shots launched: ${fuel.shots_fired} • Pickups confirmed: ${fuel.confirmed_pickup_count} • Source: ${fuel.inventory_confidence}`
    );

    // 8. Shooter Speed & Readiness
    const avgRpm = Math.round(0.5 * (fuel.left_rpm + fuel.right_rpm));
    const targetRpm = Math.round(fuel.target_rpm || 4000);
    const rpmPct = Math.max(0, Math.min(100, Math.round((avgRpm / Math.max(1, targetRpm)) * 100)));
    const shooterTag = document.getElementById("shooterReadyTag");
    if (fuel.sustained_ready) {
      setText("statusShooterMain", `${avgRpm} RPM - Ready to fire (0.15 s dwell verified)`);
      if (shooterTag) {
        shooterTag.textContent = "Ready (Sustained)";
        shooterTag.className = "source-tag tag-measured";
      }
    } else if (fuel.at_speed) {
      setText(
        "statusShooterMain",
        `${avgRpm} / ${targetRpm} RPM - At speed (verifying 0.15 s stability dwell)`
      );
      if (shooterTag) {
        shooterTag.textContent = "0.15 s Dwell";
        shooterTag.className = "source-tag tag-sim";
      }
    } else if (avgRpm > 150) {
      setText(
        "statusShooterMain",
        `${avgRpm} / ${targetRpm} RPM - Spinning up to target speed`
      );
      if (shooterTag) {
        shooterTag.textContent = "Spinning Up";
        shooterTag.className = "source-tag tag-unavail";
      }
    } else {
      setText("statusShooterMain", `0 RPM - Shooter idle (Target ${targetRpm} RPM)`);
      if (shooterTag) {
        shooterTag.textContent = "Idle";
        shooterTag.className = "source-tag";
      }
    }
    setText(
      "statusShooterSub",
      `Left: ${fuel.left_rpm} RPM • Right: ${fuel.right_rpm} RPM • Hub alignment error: ${pose.hub_align_err_deg >= 0 ? "+" : ""}${pose.hub_align_err_deg.toFixed(1)}°`
    );
    const shooterBar = document.getElementById("shooterRpmMeter");
    if (shooterBar) {
      shooterBar.style.width = `${rpmPct}%`;
      shooterBar.classList.toggle("ready", Boolean(fuel.sustained_ready));
    }

    // 9. Climber Position & Verification Status
    const climbTag = document.getElementById("climberStatusTag");
    setText(
      "statusClimberMain",
      `${climber.angle_deg.toFixed(1)}° - ${climber.status_text}`
    );
    setText(
      "statusClimberSub",
      climber.hang_latched
        ? "Hanging interlock latched: Drivetrain and launcher inhibited for safety"
        : climber.sensor_healthy
        ? `Potentiometer healthy • Motor command: ${Math.round(climber.motor_pct * 100)}%`
        : "FAULT: Climber potentiometer out of valid range (0.05V-4.95V)"
    );
    if (climbTag) {
      const climbStatusStr = String(climber.status_text || "");
      if (!climber.sensor_healthy) {
        climbTag.textContent = "Sensor Fault";
        climbTag.className = "source-tag tag-unavail";
      } else if (climber.climb_verified) {
        climbTag.textContent = "Verified Hang";
        climbTag.className = "source-tag tag-measured";
      } else if (climber.hang_latched) {
        climbTag.textContent = "Hang Latched";
        climbTag.className = "source-tag tag-sim";
      } else if (Math.abs(climber.motor_pct || 0) > 0.02 || climbStatusStr.includes("Moving")) {
        climbTag.textContent = "Moving";
        climbTag.className = "source-tag tag-sim";
      } else if (climbStatusStr.includes("At Target")) {
        climbTag.textContent = "At Target (Unverified)";
        climbTag.className = "source-tag tag-unavail";
      } else if (climber.angle_deg < 85.0) {
        climbTag.textContent = "Prepared";
        climbTag.className = "source-tag tag-sim";
      } else {
        climbTag.textContent = "Stowed / Safe";
        climbTag.className = "source-tag";
      }
    }

    // 10. Bottom Field Legend Coordinates & Route Status
    setText(
      "legendPoseReadout",
      `Robot Pose: (${pose.true_x.toFixed(2)} m, ${pose.true_y.toFixed(2)} m, ${pose.true_heading_deg.toFixed(0)}°) • Speed: ${pose.speed_mps.toFixed(2)} m/s`
    );
    const routeLegendEl = document.getElementById("legendRouteItem");
    if (routeLegendEl) {
      routeLegendEl.style.display = "inline-flex";
      routeLegendEl.style.opacity =
        st.planner && st.planner.active ? "1.0" : "0.45";
    }

    // 11. Engineering Drawer Diagnostics & Fault Buttons
    setText(
      "diagTruePose",
      `(${pose.true_x.toFixed(3)} m, ${pose.true_y.toFixed(3)} m, ${pose.true_heading_deg.toFixed(1)}°)`
    );
    setText(
      "diagEstPose",
      `(${pose.est_x.toFixed(3)} m, ${pose.est_y.toFixed(3)} m, ${pose.est_heading_deg.toFixed(1)}°)`
    );
    setText("diagPoseHealthy", pose.pose_healthy ? "Healthy" : "FAULT (Invalid)");
    setText(
      "diagVelocity",
      `${pose.speed_mps.toFixed(2)} m/s | ${pose.angular_vel_dps.toFixed(1)} °/s`
    );
    setText(
      "diagCollision",
      pose.is_colliding
        ? `CONTACT (${pose.collision_count} hits)`
        : `Clear (${pose.collision_count} hits)`
    );
    setText(
      "diagWatchdog",
      pose.watchdog_fed ? "Fed (Healthy)" : "Unfed / Timed Out"
    );
    setText("diagLastOutcome", sup.last_outcome);
    setText(
      "diagLatencies",
      `Takeover: ${sup.takeover_latency_ms} ms | Cancel: ${sup.cancellation_latency_ms} ms | Input->Out: ${sup.input_receipt_to_output_latency_ms} ms`
    );
    const measuredHz =
      typeof st.measured_loop_hz === "number"
        ? st.measured_loop_hz.toFixed(1)
        : "50.0";
    setText(
      "diagLoopStats",
      `Step #${st.step_count} | ${measuredHz} Hz (target 50 Hz) | Age: ${st.control_loop_age_ms} ms`
    );
    setText(
      "diagLifecycleCounts",
      `Teleop: ${st.lifecycle.teleop_periodic_count} | Auto: ${st.lifecycle.auto_periodic_count} | Dis: ${st.lifecycle.disabled_periodic_count} | Test: ${st.lifecycle.test_periodic_count}`
    );

    // Sync tuning controls from server state
    const confirmedRpm = Math.round(
      (st.tuning && st.tuning.target_rpm) || fuel.target_rpm || 4000
    );
    const confirmedSpeedPct = Math.round(
      (st.tuning && st.tuning.max_speed_pct) ||
        Math.round((pose.speed_multiplier || 1.0) * 100)
    );
    const sliderRpm = document.getElementById("sliderTargetRpm");
    if (sliderRpm) {
      sliderRpm.disabled = !canAct;
      if (document.activeElement !== sliderRpm || !canAct) {
        sliderRpm.value = String(confirmedRpm);
        setText("lblTuneRpm", `${confirmedRpm} RPM`);
      }
    }
    const sliderSpeed = document.getElementById("sliderMaxSpeed");
    if (sliderSpeed) {
      sliderSpeed.disabled = !canAct;
      if (document.activeElement !== sliderSpeed || !canAct) {
        sliderSpeed.value = String(confirmedSpeedPct);
        setText("lblTuneSpeed", `${confirmedSpeedPct}%`);
      }
    }

    const faultMap = [
      ["faultBtnCamera", st.faults.camera_lost],
      ["faultBtnBlocked", st.faults.route_blocked],
      ["faultBtnShooter", st.faults.shooter_weak],
      ["faultBtnClimber", st.faults.climber_sensor],
      ["faultBtnClock", st.faults.unavailable_time],
      ["faultBtnLoop", st.faults.loop_stall],
    ];
    for (const [id, active] of faultMap) {
      const btn = document.getElementById(id);
      if (btn) {
        btn.classList.toggle("active", Boolean(active));
        const badge = btn.querySelector(".fault-state-lbl");
        if (badge) badge.textContent = active ? "ACTIVE" : "OFF";
      }
    }

    const allianceBlueBtn = document.getElementById("btnAllianceBlue");
    const allianceRedBtn = document.getElementById("btnAllianceRed");
    if (allianceBlueBtn && allianceRedBtn) {
      const isRed = st.alliance === "Red";
      allianceBlueBtn.classList.toggle("active", !isRed);
      allianceRedBtn.classList.toggle("active", isRed);
    }
  }

  // Three.js Field & Simplified Robot 10070 Renderer
  const FIELD_L = 16.54;
  const FIELD_W = 8.05;

  const canvas = document.getElementById("viewportCanvas");
  const viewportStage = document.getElementById("fieldViewportStage");
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x141b24);

  // Perspective camera (for Overview & Follow Robot) + Orthographic camera (for crisp 2D Top View)
  const perspCamera = new THREE.PerspectiveCamera(46, 16 / 9, 0.1, 120);
  const orthoCamera = new THREE.OrthographicCamera(-9, 9, 5, -5, 0.1, 100);
  let activeCamera = perspCamera;

  // Default camera view is a stable Overview (no automatic orbiting)
  let cameraMode = "overview"; // "overview" | "chase" | "top"

  const overviewRig = {
    azimuthRad: -Math.PI * 0.5, // Looking North from the South sideline
    elevationRad: 0.72,
    distance: 14.8,
    targetAzimuthRad: -Math.PI * 0.5,
    targetElevationRad: 0.72,
    targetDistance: 14.8,
    panX: FIELD_L * 0.5,
    panZ: -FIELD_W * 0.5,
  };

  const chaseRig = {
    initialized: false,
    yawRad: 0.0,
    camX: -1.1,
    camY: 2.55,
    camZ: -4.0,
    lookX: 2.55,
    lookY: 0.35,
    lookZ: -4.03,
    userYawOffset: 0.0,
    userPitchOffset: 0.0,
    zoomDist: 2.6,
  };

  const topRig = {
    zoom: 1.0,
    panX: FIELD_L * 0.5,
    panZ: -FIELD_W * 0.5,
  };

  function resetCameraView() {
    if (cameraMode === "overview") {
      overviewRig.azimuthRad = -Math.PI * 0.5;
      overviewRig.elevationRad = 0.72;
      overviewRig.distance = 14.8;
      overviewRig.targetAzimuthRad = -Math.PI * 0.5;
      overviewRig.targetElevationRad = 0.72;
      overviewRig.targetDistance = 14.8;
      overviewRig.panX = FIELD_L * 0.5;
      overviewRig.panZ = -FIELD_W * 0.5;
    } else if (cameraMode === "chase") {
      chaseRig.userYawOffset = 0.0;
      chaseRig.userPitchOffset = 0.0;
      chaseRig.zoomDist = 2.6;
    } else if (cameraMode === "top") {
      topRig.zoom = 1.0;
      topRig.panX = FIELD_L * 0.5;
      topRig.panZ = -FIELD_W * 0.5;
      updateCanvasSize(true);
    }
  }

  function setCameraMode(mode) {
    cameraMode = mode;
    activeCamera = mode === "top" ? orthoCamera : perspCamera;
    const ids = [
      ["camOverviewBtn", "overview"],
      ["camFollowBtn", "chase"],
      ["camTopBtn", "top"],
    ];
    for (const [id, m] of ids) {
      const btn = document.getElementById(id);
      if (btn) btn.classList.toggle("active", mode === m);
    }
    updateCanvasSize(true);
  }

  let viewportWidth = 0;
  let viewportHeight = 0;

  function updateCanvasSize(forceOrthoUpdate = false) {
    if (!viewportStage) return;
    const rect = viewportStage.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width));
    const h = Math.max(180, Math.floor(rect.height));
    const sizeChanged = w !== viewportWidth || h !== viewportHeight;
    if (!sizeChanged && !forceOrthoUpdate) {
      return;
    }
    viewportWidth = w;
    viewportHeight = h;
    if (sizeChanged) {
      renderer.setSize(w, h, false);
    }

    const aspect = w / h;
    perspCamera.aspect = aspect;
    perspCamera.updateProjectionMatrix();

    // Ensure the full 16.54m field width and all 4 landmark billboards stay visible on narrower aspect ratios
    const minOverviewDist = Math.max(14.8, 22.8 / Math.max(0.85, aspect));
    if (overviewRig.targetDistance < minOverviewDist) {
      overviewRig.targetDistance = minOverviewDist;
      overviewRig.distance = minOverviewDist;
    } else if (overviewRig.targetDistance > minOverviewDist && overviewRig.targetDistance <= 18.5) {
      overviewRig.targetDistance = minOverviewDist;
    }

    // Fit 17.6m x 9.0m field cleanly inside OrthographicCamera for Top View
    const fieldAspect = (FIELD_L + 1.4) / (FIELD_W + 1.4);
    let viewW, viewH;
    if (aspect >= fieldAspect) {
      viewH = (FIELD_W + 1.4) / topRig.zoom;
      viewW = viewH * aspect;
    } else {
      viewW = (FIELD_L + 1.4) / topRig.zoom;
      viewH = viewW / aspect;
    }
    orthoCamera.left = -viewW * 0.5;
    orthoCamera.right = viewW * 0.5;
    orthoCamera.top = viewH * 0.5;
    orthoCamera.bottom = -viewH * 0.5;
    orthoCamera.updateProjectionMatrix();

    if (sizeChanged && scene && activeCamera) {
      renderer.render(scene, activeCamera);
    }
  }

  if (typeof ResizeObserver !== "undefined" && viewportStage) {
    const ro = new ResizeObserver(() => updateCanvasSize(false));
    ro.observe(viewportStage);
  }
  window.addEventListener("resize", () => updateCanvasSize(false));

  // Interactive Pointer Drag & Wheel Zoom on Field Canvas
  let isDraggingCanvas = false;
  let prevMouseX = 0;
  let prevMouseY = 0;

  canvas.addEventListener("pointerdown", (e) => {
    isDraggingCanvas = true;
    prevMouseX = e.clientX;
    prevMouseY = e.clientY;
  });
  window.addEventListener("pointerup", () => {
    isDraggingCanvas = false;
  });
  window.addEventListener("pointermove", (e) => {
    if (!isDraggingCanvas) return;
    const dx = e.clientX - prevMouseX;
    const dy = e.clientY - prevMouseY;
    prevMouseX = e.clientX;
    prevMouseY = e.clientY;

    if (cameraMode === "chase") {
      chaseRig.userYawOffset = normalizeAngleRad(
        chaseRig.userYawOffset - dx * 0.006
      );
      chaseRig.userPitchOffset = Math.max(
        -1.2,
        Math.min(3.2, chaseRig.userPitchOffset + dy * 0.012)
      );
    } else if (cameraMode === "overview") {
      overviewRig.targetAzimuthRad -= dx * 0.0055;
      overviewRig.targetElevationRad = Math.max(
        0.28,
        Math.min(1.42, overviewRig.targetElevationRad + dy * 0.0055)
      );
    } else if (cameraMode === "top") {
      topRig.panX = Math.max(
        2.0,
        Math.min(FIELD_L - 2.0, topRig.panX - dx * 0.018)
      );
      topRig.panZ = Math.max(
        -FIELD_W + 1.5,
        Math.min(-1.5, topRig.panZ - dy * 0.018)
      );
    }
  });

  canvas.addEventListener("dblclick", resetCameraView);
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      if (cameraMode === "chase") {
        chaseRig.zoomDist = Math.max(
          1.8,
          Math.min(8.5, chaseRig.zoomDist + e.deltaY * 0.0025)
        );
      } else if (cameraMode === "overview") {
        overviewRig.targetDistance = Math.max(
          6.5,
          Math.min(22.0, overviewRig.targetDistance + e.deltaY * 0.006)
        );
      } else if (cameraMode === "top") {
        topRig.zoom = Math.max(
          0.7,
          Math.min(2.6, topRig.zoom - e.deltaY * 0.001)
        );
        updateCanvasSize(true);
      }
    },
    { passive: false }
  );

  // Studio Lighting Setup (Crisp depth, soft shadows, matte readability)
  const hemiLight = new THREE.HemisphereLight(0xf8fafc, 0x1e293b, 0.85);
  hemiLight.position.set(FIELD_L * 0.5, 18, -FIELD_W * 0.5);
  scene.add(hemiLight);

  const dirLight = new THREE.DirectionalLight(0xffffff, 0.95);
  dirLight.position.set(FIELD_L * 0.5 + 3.5, 16.0, 2.5);
  dirLight.castShadow = true;
  dirLight.shadow.mapSize.width = 2048;
  dirLight.shadow.mapSize.height = 2048;
  dirLight.shadow.camera.near = 2.0;
  dirLight.shadow.camera.far = 35.0;
  dirLight.shadow.camera.left = -11.0;
  dirLight.shadow.camera.right = 11.0;
  dirLight.shadow.camera.top = 11.0;
  dirLight.shadow.camera.bottom = -11.0;
  scene.add(dirLight);

  // Surrounding Floor & Matte Field Carpet
  const studioFloor = new THREE.Mesh(
    new THREE.PlaneGeometry(40, 28),
    new THREE.MeshStandardMaterial({ color: 0x111720, roughness: 0.95 })
  );
  studioFloor.rotation.x = -Math.PI / 2;
  studioFloor.position.set(FIELD_L * 0.5, -0.015, -FIELD_W * 0.5);
  scene.add(studioFloor);

  const carpetMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(FIELD_L, FIELD_W),
    new THREE.MeshStandardMaterial({
      color: 0x222e3c,
      roughness: 0.92,
      metalness: 0.05,
    })
  );
  carpetMesh.rotation.x = -Math.PI / 2;
  carpetMesh.position.set(FIELD_L * 0.5, 0, -FIELD_W * 0.5);
  carpetMesh.receiveShadow = true;
  scene.add(carpetMesh);

  // Subtle 1m engineering grid on carpet
  const gridHelper = new THREE.GridHelper(FIELD_L, 16, 0x3b4d63, 0x2b394a);
  gridHelper.position.set(FIELD_L * 0.5, 0.004, -FIELD_W * 0.5);
  gridHelper.scale.z = FIELD_W / FIELD_L;
  scene.add(gridHelper);

  // Field Markings (Centerline, Alliance Zone Lines, Shooting Spot Rings)
  function addCarpetLine(x1, y1, x2, y2, width, colorHex) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(len, width),
      new THREE.MeshBasicMaterial({ color: colorHex, side: THREE.DoubleSide })
    );
    mesh.rotation.x = -Math.PI / 2;
    mesh.rotation.z = Math.atan2(dy, dx);
    mesh.position.set(0.5 * (x1 + x2), 0.008, -0.5 * (y1 + y2));
    scene.add(mesh);
  }

  // Centerline & Alliance Starting Lines
  addCarpetLine(FIELD_L * 0.5, 0.0, FIELD_L * 0.5, FIELD_W, 0.06, 0x94a3b8);
  addCarpetLine(2.55, 0.0, 2.55, FIELD_W, 0.05, 0x60a5fa);
  addCarpetLine(14.1, 0.0, 14.1, FIELD_W, 0.05, 0xf87171);

  // Blue & Red Designated Shooting Spot Rings
  function addSpotRing(x, y, radius, colorHex) {
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(radius - 0.05, radius, 32),
      new THREE.MeshBasicMaterial({
        color: colorHex,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.7,
      })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(x, 0.009, -y);
    scene.add(ring);
  }
  addSpotRing(2.55, 4.03, 0.42, 0x60a5fa); // Blue Shoot Spot
  addSpotRing(14.1, 4.03, 0.42, 0xf87171); // Red Shoot Spot

  // Perimeter Walls
  const wallMat = new THREE.MeshStandardMaterial({
    color: 0x475569,
    metalness: 0.25,
    roughness: 0.65,
  });
  const longWallGeo = new THREE.BoxGeometry(FIELD_L + 0.24, 0.52, 0.12);
  const shortWallGeo = new THREE.BoxGeometry(0.12, 0.52, FIELD_W + 0.24);

  const wallN = new THREE.Mesh(longWallGeo, wallMat);
  wallN.position.set(FIELD_L * 0.5, 0.26, -FIELD_W);
  scene.add(wallN);

  const wallS = new THREE.Mesh(longWallGeo, wallMat);
  wallS.position.set(FIELD_L * 0.5, 0.26, 0);
  scene.add(wallS);

  const wallW = new THREE.Mesh(
    shortWallGeo,
    new THREE.MeshStandardMaterial({
      color: 0x1d4ed8,
      metalness: 0.2,
      roughness: 0.6,
    })
  );
  wallW.position.set(0, 0.26, -FIELD_W * 0.5);
  scene.add(wallW);

  const wallE = new THREE.Mesh(
    shortWallGeo,
    new THREE.MeshStandardMaterial({
      color: 0xb91c1c,
      metalness: 0.2,
      roughness: 0.6,
    })
  );
  wallE.position.set(FIELD_L, 0.26, -FIELD_W * 0.5);
  scene.add(wallE);

  function addBoxObstacleMesh(minX, minY, maxX, maxY, height, mat, yOffset = 0) {
    const sx = maxX - minX;
    const sy = maxY - minY;
    const cx = 0.5 * (minX + maxX);
    const cy = 0.5 * (minY + maxY);
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(sx, height, sy), mat);
    mesh.position.set(cx, yOffset + height * 0.5, -cy);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    scene.add(mesh);
    return mesh;
  }

  // 4 Field Guard Rails / Trench Dividers (matching FieldConstants.PHYSICAL_FIELD_OBSTACLES)
  const barrierMat = new THREE.MeshStandardMaterial({
    color: 0x94a3b8,
    metalness: 0.35,
    roughness: 0.55,
  });
  const barrierCapMat = new THREE.MeshStandardMaterial({
    color: 0xf59e0b,
    roughness: 0.45,
  });
  function createFieldBarrier(minX, minY, maxX, maxY) {
    addBoxObstacleMesh(minX, minY, maxX, maxY, 0.4, barrierMat);
    addBoxObstacleMesh(
      minX + 0.04,
      minY - 0.01,
      maxX - 0.04,
      maxY + 0.01,
      0.08,
      barrierCapMat,
      0.34
    );
  }
  createFieldBarrier(3.6, 0.9, 5.7, 1.2);
  createFieldBarrier(3.6, 6.9, 5.7, 7.2);
  createFieldBarrier(11.1, 0.9, 12.9, 1.2);
  createFieldBarrier(11.1, 6.9, 12.9, 7.2);

  // Blue & Red Alliance Hubs
  function createHub(minX, minY, maxX, maxY, funnelX, funnelY, colorHex) {
    const baseMat = new THREE.MeshStandardMaterial({
      color: colorHex,
      metalness: 0.2,
      roughness: 0.6,
    });
    addBoxObstacleMesh(minX, minY, maxX, maxY, 0.34, baseMat);

    const g = new THREE.Group();
    const body = new THREE.Mesh(
      new THREE.CylinderGeometry(0.74, 0.82, 1.32, 6),
      new THREE.MeshStandardMaterial({
        color: colorHex,
        metalness: 0.25,
        roughness: 0.5,
      })
    );
    body.position.y = 0.66;
    body.castShadow = true;
    g.add(body);

    const rim = new THREE.Mesh(
      new THREE.TorusGeometry(0.68, 0.06, 12, 24),
      new THREE.MeshStandardMaterial({
        color: 0xfacc15,
        roughness: 0.35,
      })
    );
    rim.rotation.x = Math.PI / 2;
    rim.position.y = 1.33;
    g.add(rim);

    g.position.set(funnelX, 0, -funnelY);
    scene.add(g);
  }
  createHub(3.8, 3.21, 5.45, 4.86, 4.625, 4.035, 0x1d4ed8);
  createHub(11.09, 3.21, 12.74, 4.86, 11.915, 4.035, 0xb91c1c);

  // Blue & Red Alliance Towers
  function createTower(minX, minY, maxX, maxY, colorHex) {
    const sx = maxX - minX;
    const sy = maxY - minY;
    const cx = 0.5 * (minX + maxX);
    const cy = 0.5 * (minY + maxY);
    const g = new THREE.Group();

    const base = new THREE.Mesh(
      new THREE.BoxGeometry(sx, 0.26, sy),
      new THREE.MeshStandardMaterial({
        color: colorHex,
        metalness: 0.3,
        roughness: 0.55,
      })
    );
    base.position.y = 0.13;
    base.castShadow = true;
    g.add(base);

    const frame = new THREE.Mesh(
      new THREE.BoxGeometry(sx * 0.82, 1.82, sy * 0.85),
      new THREE.MeshStandardMaterial({
        color: colorHex,
        transparent: true,
        opacity: 0.78,
        roughness: 0.5,
      })
    );
    frame.position.y = 0.91;
    g.add(frame);

    const rung = new THREE.Mesh(
      new THREE.CylinderGeometry(0.038, 0.038, sy * 0.96, 14),
      new THREE.MeshStandardMaterial({
        color: 0xfacc15,
        metalness: 0.4,
        roughness: 0.3,
      })
    );
    rung.rotation.x = Math.PI / 2;
    rung.position.set(sx * 0.48, 1.15, 0);
    g.add(rung);

    g.position.set(cx, 0, -cy);
    scene.add(g);
  }
  createTower(0.36, 3.3, 1.01, 4.2, 0x2563eb);
  createTower(15.82, 3.87, 16.47, 4.77, 0xdc2626);

  // Simplified Robot 10070 Model (Readable Team Number + Front Intake + Rear Shooter)
  function makeBumperNumberTexture(teamStr, bgHex) {
    const c = document.createElement("canvas");
    c.width = 512;
    c.height = 96;
    const ctx = c.getContext("2d");
    ctx.fillStyle = bgHex;
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = "rgba(255,255,255,0.28)";
    ctx.lineWidth = 6;
    ctx.strokeRect(3, 3, c.width - 6, c.height - 6);
    ctx.fillStyle = "#ffffff";
    ctx.font = "900 58px Inter, Segoe UI, Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(teamStr, c.width * 0.5, c.height * 0.52);
    const tex = new THREE.CanvasTexture(c);
    tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
    tex.needsUpdate = true;
    return tex;
  }

  function makeTopDeckDirectionTexture() {
    const c = document.createElement("canvas");
    c.width = 256;
    c.height = 256;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#334155";
    ctx.fillRect(0, 0, 256, 256);

    // Subtle border
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 8;
    ctx.strokeRect(8, 8, 240, 240);

    // Forward Arrow (+X is right in UV space when mapped to top)
    ctx.fillStyle = "#22c55e";
    ctx.beginPath();
    ctx.moveTo(220, 128);
    ctx.lineTo(155, 78);
    ctx.lineTo(155, 108);
    ctx.lineTo(105, 108);
    ctx.lineTo(105, 148);
    ctx.lineTo(155, 148);
    ctx.lineTo(155, 178);
    ctx.closePath();
    ctx.fill();

    // Labels
    ctx.fillStyle = "#f8fafc";
    ctx.font = "800 24px Inter, Segoe UI, Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("10070", 128, 42);
    ctx.fillStyle = "#86efac";
    ctx.font = "700 18px Inter, Segoe UI, Arial, sans-serif";
    ctx.fillText("FRONT INTAKE →", 136, 222);

    const tex = new THREE.CanvasTexture(c);
    tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
    tex.needsUpdate = true;
    return tex;
  }

  const bumperTexBlue = makeBumperNumberTexture("10070", "#1e3a8a");
  const bumperTexWarn = makeBumperNumberTexture("10070 • CONTACT", "#b45309");
  const topDeckTex = makeTopDeckDirectionTexture();

  const robotGroup = new THREE.Group();

  const bumperSideMat = new THREE.MeshStandardMaterial({
    map: bumperTexBlue,
    roughness: 0.55,
    metalness: 0.15,
  });
  const bumperTopMat = new THREE.MeshStandardMaterial({
    color: 0x1e3a8a,
    roughness: 0.6,
  });
  const bumperMaterials = [
    bumperSideMat,
    bumperSideMat,
    bumperTopMat,
    bumperTopMat,
    bumperSideMat,
    bumperSideMat,
  ];

  // Physical 34 in x 34 in (0.8636 m) bumper perimeter
  const bumperMesh = new THREE.Mesh(
    new THREE.BoxGeometry(0.8636, 0.16, 0.8636),
    bumperMaterials
  );
  bumperMesh.position.y = 0.09;
  bumperMesh.castShadow = true;
  robotGroup.add(bumperMesh);

  // Aluminum Chassis & Top Deck with Orientation Graphic
  const chassisSideMat = new THREE.MeshStandardMaterial({
    color: 0x475569,
    metalness: 0.45,
    roughness: 0.4,
  });
  const chassisTopMat = new THREE.MeshStandardMaterial({
    map: topDeckTex,
    roughness: 0.5,
  });
  const chassisMesh = new THREE.Mesh(
    new THREE.BoxGeometry(0.76, 0.24, 0.76),
    [
      chassisSideMat,
      chassisSideMat,
      chassisTopMat,
      chassisSideMat,
      chassisSideMat,
      chassisSideMat,
    ]
  );
  chassisMesh.position.y = 0.23;
  chassisMesh.castShadow = true;
  robotGroup.add(chassisMesh);

  // Front Intake Roller Assembly (+X front of robot)
  const intakeRollerMat = new THREE.MeshStandardMaterial({
    color: 0x16a34a,
    roughness: 0.35,
  });
  const intakeMesh = new THREE.Mesh(
    new THREE.CylinderGeometry(0.065, 0.065, 0.78, 18),
    intakeRollerMat
  );
  intakeMesh.rotation.x = Math.PI / 2;
  intakeMesh.position.set(0.46, 0.14, 0);
  robotGroup.add(intakeMesh);

  // Rear Shooter Hood & Dual Flywheel Housing (-X rear of robot)
  const shooterGroup = new THREE.Group();
  const shooterBase = new THREE.Mesh(
    new THREE.BoxGeometry(0.34, 0.38, 0.4),
    new THREE.MeshStandardMaterial({
      color: 0xd97706,
      roughness: 0.35,
      metalness: 0.2,
    })
  );
  shooterBase.position.set(-0.2, 0.44, 0);
  shooterBase.castShadow = true;
  shooterGroup.add(shooterBase);

  const shooterChute = new THREE.Mesh(
    new THREE.CylinderGeometry(0.11, 0.14, 0.22, 16),
    new THREE.MeshStandardMaterial({ color: 0xfbbf24, roughness: 0.3 })
  );
  shooterChute.rotation.z = 0.45; // Angled toward rear launch arc
  shooterChute.position.set(-0.28, 0.65, 0);
  shooterGroup.add(shooterChute);
  robotGroup.add(shooterGroup);

  // Articulated Climber Arm & Hook
  const climberPivot = new THREE.Group();
  climberPivot.position.set(0.0, 0.36, 0.0);
  const climberArm = new THREE.Mesh(
    new THREE.BoxGeometry(0.56, 0.075, 0.11),
    new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      metalness: 0.35,
      roughness: 0.35,
    })
  );
  climberArm.position.set(0.25, 0, 0);
  climberPivot.add(climberArm);
  robotGroup.add(climberPivot);

  // Front Camera ±36° Field-of-View Ground Sector
  const fovShape = new THREE.Shape();
  fovShape.moveTo(0, 0);
  const fovRange = 3.2;
  const fovRad = (36 * Math.PI) / 180;
  fovShape.lineTo(fovRange * Math.cos(-fovRad), fovRange * Math.sin(-fovRad));
  fovShape.absarc(0, 0, fovRange, -fovRad, fovRad, false);
  fovShape.lineTo(0, 0);
  const fovMat = new THREE.MeshBasicMaterial({
    color: 0x22c55e,
    transparent: true,
    opacity: 0.14,
    side: THREE.DoubleSide,
  });
  const fovMesh = new THREE.Mesh(new THREE.ShapeGeometry(fovShape), fovMat);
  fovMesh.rotation.x = -Math.PI / 2;
  fovMesh.position.y = 0.015;
  robotGroup.add(fovMesh);

  scene.add(robotGroup);

  // Odometry Pose Estimate Outline (Subtle wireframe box)
  const estGhost = new THREE.Mesh(
    new THREE.BoxGeometry(0.8736, 0.3, 0.8736),
    new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.42,
    })
  );
  estGhost.position.y = 0.18;
  scene.add(estGhost);

  // Read-Only Planned Route Overlay (Only visible when Python planner reports active waypoints)
  const routeGroup = new THREE.Group();
  scene.add(routeGroup);
  const routeLineMat = new THREE.LineBasicMaterial({
    color: 0x60a5fa,
    linewidth: 3,
  });
  let routeLineMesh = null;
  const routeTargetRing = new THREE.Mesh(
    new THREE.RingGeometry(0.24, 0.32, 28),
    new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      side: THREE.DoubleSide,
    })
  );
  routeTargetRing.rotation.x = -Math.PI / 2;
  routeTargetRing.position.y = 0.022;
  routeTargetRing.visible = false;
  scene.add(routeTargetRing);

  function syncPlannedRouteOverlay(planner, robotX, robotY) {
    if (routeLineMesh) {
      routeGroup.remove(routeLineMesh);
      routeLineMesh.geometry.dispose();
      routeLineMesh = null;
    }
    if (
      !planner ||
      !planner.active ||
      !Array.isArray(planner.waypoints) ||
      planner.waypoints.length === 0
    ) {
      routeTargetRing.visible = false;
      return;
    }
    const pts = [new THREE.Vector3(robotX, 0.03, -robotY)];
    for (const wp of planner.waypoints) {
      pts.push(new THREE.Vector3(wp.x, 0.03, -wp.y));
    }
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    routeLineMesh = new THREE.Line(geo, routeLineMat);
    routeGroup.add(routeLineMesh);

    if (planner.target_pose) {
      routeTargetRing.position.set(
        planner.target_pose.x,
        0.022,
        -planner.target_pose.y
      );
      routeTargetRing.visible = true;
    } else {
      routeTargetRing.visible = false;
    }
  }

  // High-Visibility Yellow Fuel Balls & Observed Target Highlight Ring
  const ballMeshes = new Map();
  const ballGeo = new THREE.SphereGeometry(0.135, 22, 22);
  const ballMatNormal = new THREE.MeshStandardMaterial({
    color: 0xfacc15,
    roughness: 0.35,
    metalness: 0.05,
  });
  const ballMatObserved = new THREE.MeshStandardMaterial({
    color: 0xfde047,
    emissive: 0xca8a04,
    emissiveIntensity: 0.35,
    roughness: 0.25,
  });
  const ballMatShot = new THREE.MeshStandardMaterial({
    color: 0xfef08a,
    emissive: 0xeab308,
    emissiveIntensity: 0.55,
    roughness: 0.2,
  });

  // Ground Target Ring under Observed Fuel Ball
  const observedTargetRing = new THREE.Mesh(
    new THREE.RingGeometry(0.2, 0.28, 28),
    new THREE.MeshBasicMaterial({
      color: 0x4ade80,
      side: THREE.DoubleSide,
    })
  );
  observedTargetRing.rotation.x = -Math.PI / 2;
  observedTargetRing.position.y = 0.02;
  observedTargetRing.visible = false;
  scene.add(observedTargetRing);

  function syncFieldBalls(balls, observedBall, dt) {
    const seenIds = new Set();
    const ballAlpha = 1.0 - Math.exp(-26.0 * dt);
    let targetRingPlaced = false;

    for (const b of balls) {
      seenIds.add(b.id);
      let mesh = ballMeshes.get(b.id);
      if (!mesh) {
        mesh = new THREE.Mesh(ballGeo, ballMatNormal);
        mesh.castShadow = true;
        mesh.position.set(b.x, 0.135, -b.y);
        scene.add(mesh);
        ballMeshes.set(b.id, mesh);
      } else {
        const dx = b.x - mesh.position.x;
        const dz = -b.y - mesh.position.z;
        if (dx * dx + dz * dz > 2.25) {
          mesh.position.set(b.x, 0.135, -b.y);
        } else {
          mesh.position.x += dx * ballAlpha;
          mesh.position.z += dz * ballAlpha;
          mesh.position.y = 0.135;
        }
      }
      const isTarget = observedBall && observedBall.id === b.id;
      mesh.material = isTarget ? ballMatObserved : ballMatNormal;
      mesh.scale.setScalar(isTarget ? 1.15 : 1.0);
      if (isTarget) {
        observedTargetRing.position.set(
          mesh.position.x,
          0.02,
          mesh.position.z
        );
        observedTargetRing.visible = true;
        targetRingPlaced = true;
      }
    }
    if (!targetRingPlaced) {
      observedTargetRing.visible = false;
    }
    for (const [id, mesh] of ballMeshes.entries()) {
      if (!seenIds.has(id)) {
        scene.remove(mesh);
        ballMeshes.delete(id);
      }
    }
  }

  // Parabolic 3D Flying Shot Arcs
  const shotMeshes = new Map();
  function syncFlyingShots(recentShots, serverNowSec) {
    const activeIds = new Set();
    if (Array.isArray(recentShots)) {
      for (const s of recentShots) {
        const age = Math.max(0.0, serverNowSec - s.timestamp);
        const flightDuration = 0.85;
        if (age <= flightDuration) {
          activeIds.add(s.id);
          let mesh = shotMeshes.get(s.id);
          if (!mesh) {
            mesh = new THREE.Mesh(ballGeo, ballMatShot);
            scene.add(mesh);
            shotMeshes.set(s.id, mesh);
          }
          const u = Math.min(1.0, age / flightDuration);
          const x = s.from_x + (s.to_x - s.from_x) * u;
          const y = s.from_y + (s.to_y - s.from_y) * u;
          const startH = 0.55;
          const endH = 1.42;
          const arcH = 4.0 * u * (1.0 - u) * 1.35;
          const zHeight = startH + (endH - startH) * u + arcH;
          mesh.position.set(x, zHeight, -y);
        }
      }
    }
    for (const [id, mesh] of shotMeshes.entries()) {
      if (!activeIds.has(id)) {
        scene.remove(mesh);
        shotMeshes.delete(id);
      }
    }
  }

  // 3D Landmark WebGL Sprite Billboards (Rendered natively inside Three.js for zero camera-motion flicker)
  const domLabelsLayer = document.querySelector(".field-labels-layer");
  if (domLabelsLayer) {
    domLabelsLayer.style.display = "none";
  }

  function createLandmarkBillboardSprite(text, borderHex, textHex, worldPos) {
    const padX = 28;
    const c = document.createElement("canvas");
    const tmpCtx = c.getContext("2d");
    const fontStr = "700 32px Inter, Segoe UI, Arial, sans-serif";
    tmpCtx.font = fontStr;
    const textW = Math.ceil(tmpCtx.measureText(text).width);
    c.width = textW + padX * 2;
    c.height = 68;

    const ctx = c.getContext("2d");
    const r = 12;
    const w = c.width;
    const h = c.height;

    ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
    ctx.strokeStyle = borderHex;
    ctx.lineWidth = 3.5;

    ctx.beginPath();
    ctx.moveTo(r, 3);
    ctx.lineTo(w - r, 3);
    ctx.quadraticCurveTo(w - 3, 3, w - 3, r);
    ctx.lineTo(w - 3, h - r);
    ctx.quadraticCurveTo(w - 3, h - 3, w - r, h - 3);
    ctx.lineTo(r, h - 3);
    ctx.quadraticCurveTo(3, h - 3, 3, h - r);
    ctx.lineTo(3, r);
    ctx.quadraticCurveTo(3, 3, r, 3);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.font = fontStr;
    ctx.fillStyle = textHex;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, w * 0.5, h * 0.52);

    const tex = new THREE.CanvasTexture(c);
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;

    const mat = new THREE.SpriteMaterial({
      map: tex,
      transparent: true,
      depthTest: false,
      depthWrite: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.position.copy(worldPos);
    sprite.renderOrder = 25;
    const baseHeightM = 0.42;
    const baseWidthM = baseHeightM * (w / h);
    sprite.userData = { baseWidthM, baseHeightM };
    sprite.scale.set(baseWidthM, baseHeightM, 1.0);
    scene.add(sprite);
    return sprite;
  }

  const landmarkSprites = [
    createLandmarkBillboardSprite(
      "Blue Hub",
      "#60a5fa",
      "#dbeafe",
      new THREE.Vector3(4.625, 1.85, -4.035)
    ),
    createLandmarkBillboardSprite(
      "Red Hub",
      "#f87171",
      "#fee2e2",
      new THREE.Vector3(11.915, 1.85, -4.035)
    ),
    createLandmarkBillboardSprite(
      "Blue Tower (L1 Climb)",
      "#60a5fa",
      "#dbeafe",
      new THREE.Vector3(1.55, 2.25, -3.75)
    ),
    createLandmarkBillboardSprite(
      "Red Tower (L1 Climb)",
      "#f87171",
      "#fee2e2",
      new THREE.Vector3(14.99, 2.25, -4.32)
    ),
  ];

  function updateProjectedLabels() {
    // Scale 3D billboard sprites mildly with camera distance / ortho zoom so they stay crisp & readable
    for (const sp of landmarkSprites) {
      const { baseWidthM, baseHeightM } = sp.userData;
      let scaleMult = 1.0;
      if (cameraMode === "top") {
        scaleMult = 1.15 / Math.max(0.7, topRig.zoom);
      } else {
        const dist = activeCamera.position.distanceTo(sp.position);
        scaleMult = Math.max(0.65, Math.min(1.45, dist / 13.5));
      }
      sp.scale.set(baseWidthM * scaleMult, baseHeightM * scaleMult, 1.0);
    }
  }

  function normalizeAngleRad(a) {
    return Math.atan2(Math.sin(a), Math.cos(a));
  }

  function lerpAngleRad(curr, target, alpha) {
    const diff = normalizeAngleRad(target - curr);
    return normalizeAngleRad(curr + diff * alpha);
  }

  // Main Render & Sub-Tick Interpolation Loop
  let lastAnimMs = performance.now();
  updateCanvasSize();

  function animate(nowMs = performance.now()) {
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, Math.max(0.001, (nowMs - lastAnimMs) / 1000.0));
    lastAnimMs = nowMs;

    if (latestState && isConnected) {
      const p = latestState.pose;
      const serverHeadingRad = (p.true_heading_deg * Math.PI) / 180.0;
      const serverEstHeadingRad = (p.est_heading_deg * Math.PI) / 180.0;
      const serverClimberRad = (latestState.climber.angle_deg * Math.PI) / 180.0;

      const leadSec = isLoopHealthy
        ? Math.min(0.022, Math.max(0.0, (nowMs - lastStepAdvanceMs) / 1000.0))
        : 0.0;
      const targetTrueX = p.true_x + renderState.vx * leadSec;
      const targetTrueY = p.true_y + renderState.vy * leadSec;
      const targetHeadingRad = normalizeAngleRad(
        serverHeadingRad + renderState.omegaRad * leadSec
      );

      if (!renderState.initialized) {
        renderState.trueX = p.true_x;
        renderState.trueY = p.true_y;
        renderState.trueHeadingRad = serverHeadingRad;
        renderState.estX = p.est_x;
        renderState.estY = p.est_y;
        renderState.estHeadingRad = serverEstHeadingRad;
        renderState.climberRad = serverClimberRad;
        renderState.initialized = true;
      } else {
        const jumpDistSq =
          (targetTrueX - renderState.trueX) ** 2 +
          (targetTrueY - renderState.trueY) ** 2;
        if (jumpDistSq > 2.25) {
          renderState.trueX = p.true_x;
          renderState.trueY = p.true_y;
          renderState.trueHeadingRad = serverHeadingRad;
          renderState.estX = p.est_x;
          renderState.estY = p.est_y;
          renderState.estHeadingRad = serverEstHeadingRad;
        } else {
          const posAlpha = 1.0 - Math.exp(-30.0 * dt);
          const rotAlpha = 1.0 - Math.exp(-28.0 * dt);
          renderState.trueX += (targetTrueX - renderState.trueX) * posAlpha;
          renderState.trueY += (targetTrueY - renderState.trueY) * posAlpha;
          renderState.trueHeadingRad = lerpAngleRad(
            renderState.trueHeadingRad,
            targetHeadingRad,
            rotAlpha
          );
          renderState.estX += (p.est_x - renderState.estX) * posAlpha;
          renderState.estY += (p.est_y - renderState.estY) * posAlpha;
          renderState.estHeadingRad = lerpAngleRad(
            renderState.estHeadingRad,
            serverEstHeadingRad,
            rotAlpha
          );
        }
        const climbAlpha = 1.0 - Math.exp(-20.0 * dt);
        renderState.climberRad +=
          (serverClimberRad - renderState.climberRad) * climbAlpha;
      }

      robotGroup.position.set(renderState.trueX, 0, -renderState.trueY);
      robotGroup.rotation.y = renderState.trueHeadingRad;

      estGhost.position.set(renderState.estX, 0.18, -renderState.estY);
      estGhost.rotation.y = renderState.estHeadingRad;

      climberPivot.rotation.z = renderState.climberRad;

      if (p.is_colliding) {
        bumperSideMat.map = bumperTexWarn;
        bumperTopMat.color.setHex(0xb45309);
      } else {
        bumperSideMat.map = bumperTexBlue;
        bumperTopMat.color.setHex(0x1e3a8a);
      }

      if (latestState.faults.camera_lost) {
        fovMat.color.setHex(0xef4444);
        fovMat.opacity = 0.08;
      } else if (latestState.vision.observed_ball) {
        fovMat.color.setHex(0x22c55e);
        fovMat.opacity = 0.22;
      } else {
        fovMat.color.setHex(0x38bdf8);
        fovMat.opacity = 0.11;
      }

      syncFieldBalls(
        latestState.world.balls,
        latestState.vision.observed_ball,
        dt
      );
      syncFlyingShots(
        latestState.world.recent_shots,
        latestState.http_server_time || 0
      );
      syncPlannedRouteOverlay(
        latestState.planner,
        renderState.trueX,
        renderState.trueY
      );
    }

    // Update Active Camera Pose
    if (cameraMode === "chase") {
      const targetYaw = normalizeAngleRad(
        renderState.trueHeadingRad + chaseRig.userYawOffset
      );
      if (!chaseRig.initialized) {
        chaseRig.yawRad = targetYaw;
        chaseRig.camX =
          renderState.trueX - Math.cos(targetYaw) * chaseRig.zoomDist;
        chaseRig.camY = 2.45 + chaseRig.userPitchOffset;
        chaseRig.camZ =
          -renderState.trueY + Math.sin(targetYaw) * chaseRig.zoomDist;
        chaseRig.lookX = renderState.trueX;
        chaseRig.lookY = 0.42;
        chaseRig.lookZ = -renderState.trueY;
        chaseRig.initialized = true;
      } else {
        const yawAlpha = 1.0 - Math.exp(-6.5 * dt);
        chaseRig.yawRad = lerpAngleRad(chaseRig.yawRad, targetYaw, yawAlpha);

        let desiredCamX =
          renderState.trueX - Math.cos(chaseRig.yawRad) * chaseRig.zoomDist;
        let desiredCamZ =
          -renderState.trueY + Math.sin(chaseRig.yawRad) * chaseRig.zoomDist;
        let desiredCamY = Math.max(0.85, 2.55 + chaseRig.userPitchOffset);

        // Prevent Blue/Red Hub cylinders from occluding the chase camera
        for (const [hx, hy] of [
          [4.625, 4.035],
          [11.915, 4.035],
        ]) {
          const distToHub = Math.hypot(desiredCamX - hx, -desiredCamZ - hy);
          if (distToHub < 1.35) {
            desiredCamY = Math.max(desiredCamY, 3.35);
          }
        }

        const camAlpha = 1.0 - Math.exp(-12.5 * dt);
        chaseRig.camX += (desiredCamX - chaseRig.camX) * camAlpha;
        chaseRig.camY += (desiredCamY - chaseRig.camY) * camAlpha;
        chaseRig.camZ += (desiredCamZ - chaseRig.camZ) * camAlpha;

        const desiredLookX =
          renderState.trueX + Math.cos(renderState.trueHeadingRad) * 0.55;
        const desiredLookZ =
          -renderState.trueY - Math.sin(renderState.trueHeadingRad) * 0.55;
        const desiredLookY = 0.42;

        const lookAlpha = 1.0 - Math.exp(-18.0 * dt);
        chaseRig.lookX += (desiredLookX - chaseRig.lookX) * lookAlpha;
        chaseRig.lookY += (desiredLookY - chaseRig.lookY) * lookAlpha;
        chaseRig.lookZ += (desiredLookZ - chaseRig.lookZ) * lookAlpha;
      }
      perspCamera.position.set(chaseRig.camX, chaseRig.camY, chaseRig.camZ);
      perspCamera.lookAt(chaseRig.lookX, chaseRig.lookY, chaseRig.lookZ);
    } else if (cameraMode === "overview") {
      const ovAlpha = 1.0 - Math.exp(-26.0 * dt);
      overviewRig.azimuthRad +=
        (overviewRig.targetAzimuthRad - overviewRig.azimuthRad) * ovAlpha;
      overviewRig.elevationRad +=
        (overviewRig.targetElevationRad - overviewRig.elevationRad) * ovAlpha;
      overviewRig.distance +=
        (overviewRig.targetDistance - overviewRig.distance) * ovAlpha;

      const horizDist =
        overviewRig.distance * Math.cos(overviewRig.elevationRad);
      const camX =
        overviewRig.panX + Math.cos(overviewRig.azimuthRad) * horizDist;
      const camZ =
        overviewRig.panZ - Math.sin(overviewRig.azimuthRad) * horizDist;
      const camY = overviewRig.distance * Math.sin(overviewRig.elevationRad);
      perspCamera.position.set(camX, camY, camZ);
      perspCamera.lookAt(overviewRig.panX, 0.25, overviewRig.panZ);
    } else if (cameraMode === "top") {
      orthoCamera.position.set(topRig.panX, 20.0, topRig.panZ);
      orthoCamera.up.set(0, 0, -1);
      orthoCamera.lookAt(topRig.panX, 0.0, topRig.panZ);
    }

    updateProjectedLabels();
    renderer.render(scene, activeCamera);
  }

  requestAnimationFrame(animate);

  // Presentation Mode, Engineering Drawer & Guided Demo Walkthrough
  let isPresentationMode = false;
  let isDemoStripOpen = false;
  let currentDemoStep = 1;

  function togglePresentationMode() {
    // Entering Presentation Mode ONLY changes layout; never enables or starts robot motion
    isPresentationMode = !isPresentationMode;
    document.body.classList.toggle("presentation-mode", isPresentationMode);

    const btn = document.getElementById("btnPresentationMode");
    if (btn) {
      btn.classList.toggle("active", isPresentationMode);
      btn.textContent = isPresentationMode
        ? "Exit Presentation Mode"
        : "Presentation Mode";
    }

    // Automatically close Engineering drawer when entering Presentation mode
    if (isPresentationMode) {
      setEngineeringDrawerOpen(false);
      setDemoStripVisible(true);
    }
    setTimeout(updateCanvasSize, 30);
  }

  function setDemoStripVisible(visible) {
    isDemoStripOpen = visible;
    const strip = document.getElementById("demoWalkthroughStrip");
    const btn = document.getElementById("btnToggleDemoStrip");
    if (strip) strip.classList.toggle("hidden", !visible);
    if (btn) btn.classList.toggle("active", visible);
    setTimeout(updateCanvasSize, 30);
  }

  function toggleDemoStrip() {
    setDemoStripVisible(!isDemoStripOpen);
  }

  function runDemoWalkthroughStep(stepNum) {
    currentDemoStep = stepNum;
    for (let i = 1; i <= 6; i++) {
      const b = document.getElementById(`demoStepBtn${i}`);
      if (b) b.classList.toggle("active", i === stepNum);
    }
    const descEl = document.getElementById("demoStepInstruction");
    switch (stepNum) {
      case 1:
        setCameraMode("overview");
        resetCameraView();
        if (descEl) {
          descEl.textContent =
            "Step 1 (Field & Robot): Point out Robot 10070 (green front intake, amber rear shooter), yellow Fuel balls, Blue/Red Hubs, and Towers.";
        }
        break;
      case 2:
        setCameraMode("chase");
        sendAction({ action: "manual_drive" });
        if (descEl) {
          descEl.textContent =
            "Step 2 (Manual Driving): Use W/A/S/D or the on-screen drive pad to drive and demonstrate solid bumper physics against hubs and walls.";
        }
        break;
      case 3:
        setCameraMode("chase");
        sendAction({ action: "collect" });
        if (descEl) {
          descEl.textContent =
            "Step 3 (Collect Fuel): Vision locks onto a yellow Fuel ball in the ±36° front camera cone, drives to it, and confirms hopper intake.";
        }
        break;
      case 4:
        setCameraMode("chase");
        sendAction({ action: "aim_shoot" });
        if (descEl) {
          descEl.textContent =
            "Step 4 (Aim & Shoot): Robot aligns its rear shooter with the active Hub, waits for 4000 RPM readiness dwell, and launches.";
        }
        break;
      case 5:
        setCameraMode("overview");
        sendAction({ action: "start_cycle" });
        if (descEl) {
          descEl.textContent =
            "Step 5 (Autonomous Cycle): Robot continuously collects Fuel, plans obstacle-safe paths to the shooting spot, and scores.";
        }
        break;
      case 6:
        sendAction({ action: "stop_disable" });
        if (descEl) {
          descEl.textContent =
            "Step 6 (Software Stop): Immediately zeroes all motor outputs and inhibits motion until “Resume manual control” is clicked.";
        }
        break;
    }
  }

  let lastDrawerTriggerEl = null;

  function setEngineeringDrawerOpen(open) {
    const drawer = document.getElementById("engineeringDrawer");
    const backdrop = document.getElementById("drawerBackdrop");
    const btn = document.getElementById("btnEngineeringDrawer");
    const wasOpen = Boolean(drawer && !drawer.classList.contains("hidden"));

    if (open) {
      // Release any active manual driving or mechanism hold inputs immediately on drawer open
      // (without starting, resuming, or cancelling any autonomous mission).
      releaseAllControls();
      if (!wasOpen) {
        lastDrawerTriggerEl = document.activeElement;
      }
      const headerEl = document.querySelector(".app-header");
      const headerBottom = headerEl
        ? Math.max(52, Math.round(headerEl.getBoundingClientRect().bottom))
        : 56;
      if (drawer) {
        drawer.style.top = `${headerBottom}px`;
        drawer.style.height = `calc(100vh - ${headerBottom}px)`;
      }
      if (backdrop) {
        backdrop.style.top = `${headerBottom}px`;
      }
    }

    if (drawer) drawer.classList.toggle("hidden", !open);
    if (backdrop) backdrop.classList.toggle("hidden", !open);
    if (btn) btn.classList.toggle("active", open);

    if (open) {
      const closeBtn = document.getElementById("btnCloseEngineeringDrawer");
      if (closeBtn) {
        closeBtn.focus();
      } else if (drawer) {
        drawer.focus();
      }
    } else if (wasOpen) {
      const restoreTarget =
        lastDrawerTriggerEl && document.body.contains(lastDrawerTriggerEl)
          ? lastDrawerTriggerEl
          : btn;
      if (restoreTarget && typeof restoreTarget.focus === "function") {
        restoreTarget.focus();
      }
      lastDrawerTriggerEl = null;
    }
  }

  async function onTuneRpmInput(rawVal) {
    const numVal = Number(rawVal);
    setText("lblTuneRpm", `${numVal} RPM`);
    const res = await sendAction({ action: "tune", target_rpm: numVal });
    if (!res || !res.ok) {
      if (latestState) updateUiFromState(latestState);
    }
  }

  async function onTuneSpeedInput(rawVal) {
    const numVal = Number(rawVal);
    setText("lblTuneSpeed", `${numVal}%`);
    const res = await sendAction({ action: "tune", max_speed_pct: numVal });
    if (!res || !res.ok) {
      if (latestState) updateUiFromState(latestState);
    }
  }

  function toggleEngineeringDrawer() {
    const drawer = document.getElementById("engineeringDrawer");
    const isOpen = drawer && !drawer.classList.contains("hidden");
    setEngineeringDrawerOpen(!isOpen);
  }

  function toggleFullscreen() {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen().catch(() => {});
    } else {
      document.exitFullscreen().catch(() => {});
    }
  }

  // Expose UI callbacks cleanly on window for HTML attributes
  window.simUI = {
    sendAction,
    reclaimSessionOwnership,
    enableStandaloneEngine,
    startMechanismHold,
    stopMechanismHold,
    startPadDrive,
    stopPadDrive,
    setCameraMode,
    resetCameraView,
    togglePresentationMode,
    toggleDemoStrip,
    runDemoWalkthroughStep,
    toggleEngineeringDrawer,
    setEngineeringDrawerOpen,
    onTuneRpmInput,
    onTuneSpeedInput,
    toggleFullscreen,
  };
})();
