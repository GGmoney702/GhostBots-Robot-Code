#!/usr/bin/env python3
"""
Separate-process cscore worker for the Logitech C270 USB camera diagnostic.
Captures frames, serves an MJPEG stream on port 1181, and exposes connection
and frame-freshness status on port 5805 and NetworkTables without touching
any motor controllers or robot subsystems.
"""

import argparse
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import cscore
from ntcore import NetworkTableInstance

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

logger = logging.getLogger("cscore_camera_worker")

# Logitech USB Vendor ID and C270 HD Webcam Product ID
LOGITECH_VENDOR_ID = 0x046D
LOGITECH_C270_PRODUCT_ID = 0x0825

# Explicit source tags keeping hardware diagnostic data distinct from simulation
HARDWARE_DIAGNOSTIC_SOURCE = "HARDWARE_C270_DIAGNOSTIC"
SIMULATED_VISION_SOURCE = "SIMULATED_ONLY"

# Default streaming and freshness parameters suitable for roboRIO 2.0 USB 2.0 bus
DEFAULT_CAMERA_NAME = "Logitech_C270_Diagnostic"
DEFAULT_STREAM_WIDTH = 320
DEFAULT_STREAM_HEIGHT = 240
DEFAULT_STREAM_FPS = 15
DEFAULT_MJPEG_PORT = 1181
DEFAULT_DIAGNOSTIC_HTTP_PORT = 5805
DEFAULT_STALE_TIMEOUT_S = 1.0
DEFAULT_STARTUP_GRACE_S = 2.0
DEFAULT_STATUS_FILE = Path(
    os.environ.get(
        "GHOSTBOTS_CAMERA_DIAG_STATUS_FILE",
        str(Path.home() / "camera_diagnostic_status.json"),
    )
)


@dataclass(frozen=True)
class UsbCameraCandidate:
    """Normalized metadata for a USB camera discovered via cscore.UsbCamera.enumerateUsbCameras()."""

    dev: int
    path: str
    name: str
    vendor_id: int
    product_id: int
    other_paths: List[str] = field(default_factory=list)
    is_logitech: bool = False
    is_logitech_c270: bool = False

    @property
    def vendor_product_hex(self) -> str:
        if self.vendor_id > 0 or self.product_id > 0:
            return f"{self.vendor_id:04x}:{self.product_id:04x}"
        return "unknown"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["vendor_product_hex"] = self.vendor_product_hex
        return data


@dataclass(frozen=True)
class CameraDiagnosticSnapshot:
    """
    Immutable status snapshot of the USB camera hardware diagnostic.
    Explicitly distinguishes hardware diagnostic status from simulated vision.
    """

    source: str
    status: str  # "CONNECTED_FRESH" | "STALE_VIDEO" | "WAITING_FIRST_FRAME" | "DISCONNECTED_MISSING"
    connected: bool
    receiving_fresh_frames: bool
    is_stale: bool
    is_missing: bool
    status_message: str
    timestamp_s: float
    camera_name: str
    device_index: int
    device_path: str
    vendor_product_hex: str
    is_logitech_c270: bool
    enumerated_camera_count: int
    enumerated_cameras: List[Dict[str, Any]]
    frame_count: int
    last_frame_time_us: int
    frame_age_ms: Optional[float]
    actual_fps: float
    actual_data_rate_kbps: float
    resolution: str
    target_fps: int
    mean_brightness: Optional[float]
    mjpeg_stream_port: int
    diagnostic_http_port: int
    stream_urls: List[str]
    dashboard_urls: List[str]
    mount_calibration_status: str = (
        "UNMEASURED (Mounted low behind front metal plate; exact height, pitch angle, "
        "and robot-relative offset not yet measured - distance estimation disabled)"
    )
    motor_controllers_constructed: bool = False
    actuators_commanded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_c270_camera_info(
    name: str,
    path: str,
    vendor_id: int,
    product_id: int,
    other_paths: Sequence[str] = (),
) -> bool:
    """Is c270 camera info."""
    if int(vendor_id) == LOGITECH_VENDOR_ID and int(product_id) == LOGITECH_C270_PRODUCT_ID:
        return True
    haystack = " ".join([name or "", path or "", *list(other_paths or ())]).lower()
    if "c270" in haystack or "046d:0825" in haystack or "046d_0825" in haystack:
        return True
    return False


def is_logitech_camera_info(
    name: str,
    path: str,
    vendor_id: int,
    product_id: int,
    other_paths: Sequence[str] = (),
) -> bool:
    """Return True if the USB camera metadata matches any Logitech webcam (VID 0x046d)."""
    if is_c270_camera_info(name, path, vendor_id, product_id, other_paths):
        return True
    if int(vendor_id) == LOGITECH_VENDOR_ID:
        return True
    haystack = " ".join([name or "", path or "", *list(other_paths or ())]).lower()
    return "logitech" in haystack or "046d" in haystack


def normalize_usb_camera_info(raw_info: Any) -> UsbCameraCandidate:
    """Convert a `cscore.UsbCameraInfo` (or duck-typed test double) into `UsbCameraCandidate`."""
    dev = int(getattr(raw_info, "dev", 0))
    path = str(getattr(raw_info, "path", f"/dev/video{dev}"))
    name = str(getattr(raw_info, "name", f"USB Camera {dev}"))
    vendor_id = int(getattr(raw_info, "vendorId", getattr(raw_info, "vendor_id", 0)))
    product_id = int(getattr(raw_info, "productId", getattr(raw_info, "product_id", 0)))
    other_paths = [
        str(p)
        for p in getattr(raw_info, "otherPaths", getattr(raw_info, "other_paths", ()))
    ]
    c270 = is_c270_camera_info(name, path, vendor_id, product_id, other_paths)
    logi = is_logitech_camera_info(name, path, vendor_id, product_id, other_paths)
    return UsbCameraCandidate(
        dev=dev,
        path=path,
        name=name,
        vendor_id=vendor_id,
        product_id=product_id,
        other_paths=other_paths,
        is_logitech=logi,
        is_logitech_c270=c270,
    )


def identify_usb_cameras(
    enumerator: Optional[Callable[[], Sequence[Any]]] = None,
) -> List[UsbCameraCandidate]:
    """
    Enumerate all USB cameras currently visible to `cscore` and return normalized
    `UsbCameraCandidate` entries.
    """
    enum_fn = enumerator or cscore.UsbCamera.enumerateUsbCameras
    try:
        raw_list = list(enum_fn())
    except Exception as exc:
        logger.warning("USB camera enumeration failed: %s", exc)
        return []
    return [normalize_usb_camera_info(item) for item in raw_list]


def select_target_usb_camera(
    candidates: Sequence[UsbCameraCandidate],
    preferred_dev: Optional[int] = None,
    preferred_path: Optional[str] = None,
) -> Optional[UsbCameraCandidate]:
    """Pick the best available USB camera, preferring a Logitech C270."""
    if not candidates:
        return None

    if preferred_path:
        norm_target = preferred_path.strip()
        for cand in candidates:
            if cand.path == norm_target or norm_target in cand.other_paths:
                return cand

    if preferred_dev is not None:
        for cand in candidates:
            if cand.dev == int(preferred_dev):
                return cand

    for cand in candidates:
        if cand.is_logitech_c270:
            return cand

    for cand in candidates:
        if cand.is_logitech:
            return cand

    return candidates[0]


class CameraDiagnosticMonitor:
    """Tracks USB camera connection state and whether frames are arriving on time."""

    STATUS_CONNECTED_FRESH = "CONNECTED_FRESH"
    STATUS_WAITING_FIRST_FRAME = "WAITING_FIRST_FRAME"
    STATUS_STALE_VIDEO = "STALE_VIDEO"
    STATUS_DISCONNECTED_MISSING = "DISCONNECTED_MISSING"

    def __init__(
        self,
        stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S,
        startup_grace_s: float = DEFAULT_STARTUP_GRACE_S,
        mjpeg_port: int = DEFAULT_MJPEG_PORT,
        diagnostic_http_port: int = DEFAULT_DIAGNOSTIC_HTTP_PORT,
        team_number: int = 10070,
    ) -> None:
        self.stale_timeout_s = max(0.1, float(stale_timeout_s))
        self.startup_grace_s = max(0.1, float(startup_grace_s))
        self.mjpeg_port = int(mjpeg_port)
        self.diagnostic_http_port = int(diagnostic_http_port)
        self.team_number = int(team_number)

        self.frame_count: int = 0
        self._last_seen_frame_time_us: int = 0
        self._last_frame_wall_time_s: Optional[float] = None
        self._connected_since_s: Optional[float] = None

    def _build_urls(self) -> tuple[List[str], List[str]]:
        hosts = [
            f"roborio-{self.team_number}-frc.local",
            "172.22.11.2",
            "10.100.70.2",
        ]
        stream_urls = [
            f"http://{h}:{self.mjpeg_port}/?action=stream" for h in hosts
        ]
        dashboard_urls = [
            f"http://{h}:{self.diagnostic_http_port}/" for h in hosts
        ]
        return stream_urls, dashboard_urls

    def update(
        self,
        *,
        now_s: float,
        enumerated_cameras: Sequence[UsbCameraCandidate],
        selected_camera: Optional[UsbCameraCandidate],
        is_connected: bool,
        last_frame_time_us: int,
        actual_fps: float = 0.0,
        actual_data_rate_bps: float = 0.0,
        frame_width: int = DEFAULT_STREAM_WIDTH,
        frame_height: int = DEFAULT_STREAM_HEIGHT,
        target_fps: int = DEFAULT_STREAM_FPS,
        mean_brightness: Optional[float] = None,
        fallback_dev: int = 0,
    ) -> CameraDiagnosticSnapshot:
        now_val = float(now_s)
        cam_name = (
            selected_camera.name
            if selected_camera is not None
            else f"USB Camera {fallback_dev} (Not Detected)"
        )
        cam_dev = selected_camera.dev if selected_camera is not None else int(fallback_dev)
        cam_path = (
            selected_camera.path
            if selected_camera is not None
            else f"/dev/video{cam_dev}"
        )
        vid_pid = (
            selected_camera.vendor_product_hex
            if selected_camera is not None
            else "none"
        )
        is_c270 = (
            selected_camera.is_logitech_c270
            if selected_camera is not None
            else False
        )

        raw_ft_us = max(0, int(last_frame_time_us))
        if is_connected and raw_ft_us > 0 and raw_ft_us != self._last_seen_frame_time_us:
            self._last_seen_frame_time_us = raw_ft_us
            self._last_frame_wall_time_s = now_val
            self.frame_count += 1

        if not is_connected:
            self._connected_since_s = None
            status = self.STATUS_DISCONNECTED_MISSING
            receiving_fresh = False
            is_stale = False
            is_missing = True
            frame_age_ms: Optional[float] = (
                round(max(0.0, now_val - self._last_frame_wall_time_s) * 1000.0, 1)
                if self._last_frame_wall_time_s is not None
                else None
            )
            if len(enumerated_cameras) == 0:
                msg = (
                    "MISSING VIDEO: No USB camera detected on roboRIO USB ports. "
                    "Verify Logitech C270 USB connector is seated firmly."
                )
            else:
                msg = (
                    f"MISSING VIDEO: Camera '{cam_name}' ({cam_path}) is not "
                    "connected or USB video device closed."
                )
        else:
            if self._connected_since_s is None:
                self._connected_since_s = now_val

            if self._last_frame_wall_time_s is None:
                frame_age_ms = None
                conn_age_s = max(0.0, now_val - self._connected_since_s)
                if conn_age_s <= self.startup_grace_s:
                    status = self.STATUS_WAITING_FIRST_FRAME
                    receiving_fresh = False
                    is_stale = False
                    is_missing = False
                    msg = (
                        f"WAITING FOR VIDEO: Camera '{cam_name}' connected at "
                        f"{cam_path} ({conn_age_s:.2f}s); waiting for first frame..."
                    )
                else:
                    status = self.STATUS_STALE_VIDEO
                    receiving_fresh = False
                    is_stale = True
                    is_missing = False
                    msg = (
                        f"STALE VIDEO: Camera '{cam_name}' is connected at {cam_path}, "
                        f"but 0 frames have been received after {conn_age_s:.2f}s."
                    )
            else:
                age_s = max(0.0, now_val - self._last_frame_wall_time_s)
                frame_age_ms = round(age_s * 1000.0, 1)
                if age_s <= self.stale_timeout_s:
                    status = self.STATUS_CONNECTED_FRESH
                    receiving_fresh = True
                    is_stale = False
                    is_missing = False
                    msg = (
                        f"LIVE VIDEO OK: Receiving fresh frames from '{cam_name}' "
                        f"at {cam_path} (frame #{self.frame_count}, age {frame_age_ms:.0f} ms, "
                        f"{actual_fps:.1f} FPS)."
                    )
                else:
                    status = self.STATUS_STALE_VIDEO
                    receiving_fresh = False
                    is_stale = True
                    is_missing = False
                    msg = (
                        f"STALE VIDEO: No new frame from '{cam_name}' for {age_s:.2f}s "
                        f"(stale threshold {self.stale_timeout_s:.2f}s; last frame #{self.frame_count})."
                    )

        stream_urls, dashboard_urls = self._build_urls()
        return CameraDiagnosticSnapshot(
            source=HARDWARE_DIAGNOSTIC_SOURCE,
            status=status,
            connected=bool(is_connected),
            receiving_fresh_frames=receiving_fresh,
            is_stale=is_stale,
            is_missing=is_missing,
            status_message=msg,
            timestamp_s=round(now_val, 3),
            camera_name=cam_name,
            device_index=cam_dev,
            device_path=cam_path,
            vendor_product_hex=vid_pid,
            is_logitech_c270=is_c270,
            enumerated_camera_count=len(enumerated_cameras),
            enumerated_cameras=[c.to_dict() for c in enumerated_cameras],
            frame_count=self.frame_count,
            last_frame_time_us=self._last_seen_frame_time_us,
            frame_age_ms=frame_age_ms,
            actual_fps=round(float(actual_fps), 1),
            actual_data_rate_kbps=round(float(actual_data_rate_bps) / 1000.0, 1),
            resolution=f"{int(frame_width)}x{int(frame_height)}",
            target_fps=int(target_fps),
            mean_brightness=(
                round(float(mean_brightness), 1)
                if mean_brightness is not None
                else None
            ),
            mjpeg_stream_port=self.mjpeg_port,
            diagnostic_http_port=self.diagnostic_http_port,
            stream_urls=stream_urls,
            dashboard_urls=dashboard_urls,
        )


def publish_snapshot_to_networktables(
    snapshot: CameraDiagnosticSnapshot,
    nt_inst: Optional[NetworkTableInstance] = None,
) -> None:
    """Publish snapshot to networktables."""
    inst = nt_inst or NetworkTableInstance.getDefault()
    for table_path in ("CameraDiagnostic", "SmartDashboard/CameraDiagnostic"):
        tbl = inst.getTable(table_path)
        tbl.putString("Source", snapshot.source)
        tbl.putString("Status", snapshot.status)
        tbl.putBoolean("Connected", snapshot.connected)
        tbl.putBoolean("ReceivingFreshFrames", snapshot.receiving_fresh_frames)
        tbl.putBoolean("IsStale", snapshot.is_stale)
        tbl.putBoolean("IsMissing", snapshot.is_missing)
        tbl.putString("StatusMessage", snapshot.status_message)
        tbl.putString("CameraName", snapshot.camera_name)
        tbl.putString("DevicePath", snapshot.device_path)
        tbl.putNumber("DeviceIndex", snapshot.device_index)
        tbl.putString("VendorProductHex", snapshot.vendor_product_hex)
        tbl.putBoolean("IsLogitechC270", snapshot.is_logitech_c270)
        tbl.putNumber("EnumeratedCameraCount", snapshot.enumerated_camera_count)
        tbl.putNumber("FrameCount", snapshot.frame_count)
        tbl.putNumber(
            "FrameAgeMs",
            -1.0 if snapshot.frame_age_ms is None else snapshot.frame_age_ms,
        )
        tbl.putNumber("ActualFPS", snapshot.actual_fps)
        tbl.putNumber("ActualDataRateKbps", snapshot.actual_data_rate_kbps)
        tbl.putString("Resolution", snapshot.resolution)
        tbl.putString("MountCalibrationStatus", snapshot.mount_calibration_status)
        tbl.putBoolean(
            "MotorControllersConstructed", snapshot.motor_controllers_constructed
        )
        tbl.putBoolean("ActuatorsCommanded", snapshot.actuators_commanded)
        if snapshot.stream_urls:
            tbl.putString("PrimaryStreamUrl", snapshot.stream_urls[0])
        if snapshot.dashboard_urls:
            tbl.putString("PrimaryDashboardUrl", snapshot.dashboard_urls[0])


def render_diagnostic_html(mjpeg_port: int = DEFAULT_MJPEG_PORT) -> str:
    """Render diagnostic html."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GhostBots 10070 - Hardware Camera Diagnostic (Logitech C270)</title>
  <style>
    :root {{
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --ok: #16a34a;
      --warn: #d97706;
      --err: #dc2626;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 16px;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    .header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 16px;
    }}
    .title {{ font-size: 20px; font-weight: 800; }}
    .sub {{ font-size: 13px; color: var(--muted); margin-top: 2px; }}
    .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .pill {{
      font-size: 12px;
      font-weight: 700;
      padding: 6px 10px;
      border-radius: 999px;
      background: #0284c7;
      color: #fff;
    }}
    .pill.safe {{ background: #0d9488; }}
    .banner {{
      padding: 14px 16px;
      border-radius: 10px;
      font-weight: 700;
      font-size: 16px;
      margin-bottom: 16px;
      border: 2px solid transparent;
    }}
    .banner.ok {{ background: rgba(22, 163, 74, 0.18); border-color: #22c55e; color: #bbf7d0; }}
    .banner.warn {{ background: rgba(217, 119, 6, 0.20); border-color: #f59e0b; color: #fde68a; }}
    .banner.err {{ background: rgba(220, 38, 38, 0.22); border-color: #ef4444; color: #fecaca; }}
    .grid {{
      display: grid;
      grid-template-columns: minmax(320px, 1.3fr) minmax(300px, 1fr);
      gap: 16px;
    }}
    @media (max-width: 820px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
    }}
    .card h2 {{
      margin: 0 0 10px 0;
      font-size: 15px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }}
    .video-box {{
      width: 100%;
      min-height: 260px;
      background: #020617;
      border: 1px solid var(--border);
      border-radius: 8px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      position: relative;
    }}
    .video-box img {{
      width: 100%;
      max-height: 480px;
      object-fit: contain;
      display: block;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    td {{ padding: 7px 4px; border-bottom: 1px solid rgba(148, 163, 184, 0.15); }}
    td:first-child {{ color: var(--muted); width: 44%; }}
    td:last-child {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-weight: 600; }}
    .note {{
      margin-top: 12px;
      font-size: 13px;
      color: var(--muted);
      line-height: 1.45;
    }}
    a {{ color: #38bdf8; }}
  </style>
</head>
<body>
  <div class="header">
    <div>
      <div class="title">GhostBots 10070 - Camera-Only Hardware Diagnostic</div>
      <div class="sub">Logitech C270 USB Webcam | Separate cscore Process | No Motor/Subsystem Startup</div>
    </div>
    <div class="pill-row">
      <span class="pill">SOURCE: HARDWARE_C270_DIAGNOSTIC (Not Simulated)</span>
      <span class="pill safe">MOTORS &amp; SUBSYSTEMS: UNCONSTRUCTED / SAFE</span>
    </div>
  </div>

  <div id="statusBanner" class="banner warn">
    Connecting to camera diagnostic worker…
  </div>

  <div class="grid">
    <div class="card">
      <h2>Live USB Camera Stream (Port {mjpeg_port})</h2>
      <div class="video-box">
        <img id="mjpegStream" alt="Live MJPEG Stream from Logitech C270" />
      </div>
      <div class="note">
        Direct MJPEG stream URL: <a id="rawStreamLink" href="#" target="_blank" rel="noopener">open raw stream</a>
        &bull; Acceptance test: move a yellow Fuel ball in front of the mounted C270 and verify smooth live video updates.
      </div>
    </div>

    <div class="card">
      <h2>Connection &amp; Frame Freshness Telemetry</h2>
      <table>
        <tbody>
          <tr><td>Diagnostic Status</td><td id="valStatus">-</td></tr>
          <tr><td>Camera Connected</td><td id="valConnected">-</td></tr>
          <tr><td>Receiving Fresh Frames</td><td id="valFresh">-</td></tr>
          <tr><td>Detected Camera Name</td><td id="valCamName">-</td></tr>
          <tr><td>USB Device Path</td><td id="valPath">-</td></tr>
          <tr><td>USB VID:PID / C270 Match</td><td id="valVidPid">-</td></tr>
          <tr><td>Resolution &amp; FPS</td><td id="valResFps">-</td></tr>
          <tr><td>Frames Received</td><td id="valFrames">-</td></tr>
          <tr><td>Last Frame Age</td><td id="valAge">-</td></tr>
          <tr><td>Mean Frame Brightness</td><td id="valBrightness">-</td></tr>
          <tr><td>Vision Data Source</td><td id="valSource">-</td></tr>
          <tr><td>Mount Calibration</td><td id="valMount">-</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <script>
    const mjpegPort = {mjpeg_port};
    const host = window.location.hostname || "172.22.11.2";
    const streamUrl = "http://" + host + ":" + mjpegPort + "/?action=stream";
    document.getElementById("mjpegStream").src = streamUrl;
    const rawLink = document.getElementById("rawStreamLink");
    rawLink.href = streamUrl;
    rawLink.textContent = streamUrl;

    async function pollStatus() {{
      try {{
        const res = await fetch("/status", {{ cache: "no-store" }});
        const s = await res.json();
        const banner = document.getElementById("statusBanner");
        banner.textContent = s.status + " - " + s.status_message;
        if (s.receiving_fresh_frames) {{
          banner.className = "banner ok";
        }} else if (s.status === "WAITING_FIRST_FRAME") {{
          banner.className = "banner warn";
        }} else {{
          banner.className = "banner err";
        }}
        document.getElementById("valStatus").textContent = s.status;
        document.getElementById("valConnected").textContent = s.connected ? "YES (Connected)" : "NO (Missing / Disconnected)";
        document.getElementById("valFresh").textContent = s.receiving_fresh_frames ? "YES (Fresh Video)" : (s.is_stale ? "NO (STALE VIDEO)" : "NO");
        document.getElementById("valCamName").textContent = s.camera_name + " (Enumerated: " + s.enumerated_camera_count + ")";
        document.getElementById("valPath").textContent = s.device_path + " (dev " + s.device_index + ")";
        document.getElementById("valVidPid").textContent = s.vendor_product_hex + (s.is_logitech_c270 ? " (Logitech C270 Confirmed)" : "");
        document.getElementById("valResFps").textContent = s.resolution + " @ " + s.actual_fps.toFixed(1) + " FPS (" + s.actual_data_rate_kbps.toFixed(1) + " kB/s)";
        document.getElementById("valFrames").textContent = String(s.frame_count);
        document.getElementById("valAge").textContent = s.frame_age_ms !== null ? (s.frame_age_ms.toFixed(0) + " ms") : "No frames yet";
        document.getElementById("valBrightness").textContent = s.mean_brightness !== null ? (s.mean_brightness.toFixed(1) + " / 255") : "N/A";
        document.getElementById("valSource").textContent = s.source;
        document.getElementById("valMount").textContent = s.mount_calibration_status;
      }} catch (err) {{
        const banner = document.getElementById("statusBanner");
        banner.className = "banner err";
        banner.textContent = "DIAGNOSTIC WORKER OFFLINE - Waiting for /status response...";
      }}
    }}
    setInterval(pollStatus, 250);
    pollStatus();
  </script>
</body>
</html>
"""


class _DiagnosticStatusHttpServer:
    """Lightweight HTTP server exposing `/` (HTML dashboard) and `/status` (JSON snapshot)."""

    def __init__(
        self,
        port: int,
        mjpeg_port: int,
        snapshot_supplier: Callable[[], CameraDiagnosticSnapshot],
    ) -> None:
        self.port = int(port)
        self.mjpeg_port = int(mjpeg_port)
        self._snapshot_supplier = snapshot_supplier
        self._html_bytes = render_diagnostic_html(self.mjpeg_port).encode("utf-8")
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path.startswith("/status"):
                    snap = outer._snapshot_supplier()
                    payload = json.dumps(snap.to_dict()).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(outer._html_bytes)))
                    self.end_headers()
                    self.wfile.write(outer._html_bytes)

            def log_message(self, format: str, *args: Any) -> None:
                return

        try:
            self._httpd = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        except OSError as exc:
            logger.warning(
                "Could not bind diagnostic HTTP status server on port %d: %s",
                self.port,
                exc,
            )
            return False

        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="camera_diag_http",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None


def run_worker_loop(
    *,
    preferred_dev: Optional[int] = None,
    preferred_path: Optional[str] = None,
    width: int = DEFAULT_STREAM_WIDTH,
    height: int = DEFAULT_STREAM_HEIGHT,
    fps: int = DEFAULT_STREAM_FPS,
    mjpeg_port: int = DEFAULT_MJPEG_PORT,
    diagnostic_http_port: int = DEFAULT_DIAGNOSTIC_HTTP_PORT,
    stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S,
    startup_grace_s: float = DEFAULT_STARTUP_GRACE_S,
    status_file: Optional[Path] = DEFAULT_STATUS_FILE,
    duration_s: Optional[float] = None,
    stop_event: Optional[threading.Event] = None,
) -> CameraDiagnosticSnapshot:
    """Run worker loop."""
    candidates = identify_usb_cameras()
    selected = select_target_usb_camera(
        candidates, preferred_dev=preferred_dev, preferred_path=preferred_path
    )
    target_dev = (
        selected.dev
        if selected is not None
        else (int(preferred_dev) if preferred_dev is not None else 0)
    )

    if selected is not None and preferred_path:
        camera = cscore.UsbCamera(DEFAULT_CAMERA_NAME, selected.path)
    else:
        camera = cscore.UsbCamera(DEFAULT_CAMERA_NAME, target_dev)

    camera.setConnectionStrategy(
        cscore.VideoSource.ConnectionStrategy.kConnectionKeepOpen
    )
    # Request MJPEG first for low roboRIO USB & CPU overhead, falling back to resolution/FPS
    if not camera.setVideoMode(
        cscore.VideoMode.PixelFormat.kMJPEG, int(width), int(height), int(fps)
    ):
        camera.setResolution(int(width), int(height))
        camera.setFPS(int(fps))

    # Start standard CameraServer MJPEG server (default port 1181) and also attach
    # an explicit MjpegServer if a custom port was requested.
    mjpeg_server = cscore.CameraServer.startAutomaticCapture(camera)
    actual_mjpeg_port = int(mjpeg_server.getPort())
    custom_mjpeg_server: Optional[cscore.MjpegServer] = None
    if int(mjpeg_port) != actual_mjpeg_port:
        try:
            custom_mjpeg_server = cscore.MjpegServer(
                f"serve_{DEFAULT_CAMERA_NAME}_{mjpeg_port}", int(mjpeg_port)
            )
            custom_mjpeg_server.setSource(camera)
            actual_mjpeg_port = int(custom_mjpeg_server.getPort())
        except Exception as exc:
            logger.warning("Could not bind custom MJPEG port %s: %s", mjpeg_port, exc)

    # Attach a CvSink so cscore actively pulls frames from the USB camera even
    # before a web browser connects to the MJPEG stream, letting us verify frame
    # freshness and image brightness in real time.
    cv_sink = cscore.CameraServer.getVideo(camera)
    cv_sink.setEnabled(True)
    frame_buf = (
        np.zeros((int(height), int(width), 3), dtype=np.uint8)
        if np is not None
        else None
    )

    monitor = CameraDiagnosticMonitor(
        stale_timeout_s=stale_timeout_s,
        startup_grace_s=startup_grace_s,
        mjpeg_port=actual_mjpeg_port,
        diagnostic_http_port=diagnostic_http_port,
    )

    latest_lock = threading.Lock()
    latest_snapshot = monitor.update(
        now_s=time.monotonic(),
        enumerated_cameras=candidates,
        selected_camera=selected,
        is_connected=camera.isConnected(),
        last_frame_time_us=camera.getLastFrameTime(),
        frame_width=width,
        frame_height=height,
        target_fps=fps,
        fallback_dev=target_dev,
    )

    def get_latest_snapshot() -> CameraDiagnosticSnapshot:
        with latest_lock:
            return latest_snapshot

    http_srv = _DiagnosticStatusHttpServer(
        port=diagnostic_http_port,
        mjpeg_port=actual_mjpeg_port,
        snapshot_supplier=get_latest_snapshot,
    )
    http_srv.start()

    start_mono = time.monotonic()
    last_enum_mono = start_mono
    mean_brightness: Optional[float] = None
    actual_w, actual_h = int(width), int(height)

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            now_mono = time.monotonic()
            if duration_s is not None and (now_mono - start_mono) >= float(duration_s):
                break

            # Re-enumerate USB cameras every 1.0s to catch hot-plug or unplug events
            if (now_mono - last_enum_mono) >= 1.0:
                candidates = identify_usb_cameras()
                selected = select_target_usb_camera(
                    candidates,
                    preferred_dev=preferred_dev,
                    preferred_path=preferred_path,
                )
                last_enum_mono = now_mono

            grab_ts_us = 0
            if frame_buf is not None:
                try:
                    grab_ts_us, frame_buf = cv_sink.grabFrame(frame_buf, timeout=0.15)
                    if grab_ts_us > 0 and frame_buf is not None and frame_buf.size > 0:
                        actual_h, actual_w = int(frame_buf.shape[0]), int(frame_buf.shape[1])
                        mean_brightness = float(frame_buf.mean())
                except Exception:
                    grab_ts_us = 0
            else:
                time.sleep(0.10)

            cam_ft_us = max(int(grab_ts_us), int(camera.getLastFrameTime()))
            snap = monitor.update(
                now_s=time.monotonic(),
                enumerated_cameras=candidates,
                selected_camera=selected,
                is_connected=camera.isConnected(),
                last_frame_time_us=cam_ft_us,
                actual_fps=camera.getActualFPS(),
                actual_data_rate_bps=camera.getActualDataRate(),
                frame_width=actual_w,
                frame_height=actual_h,
                target_fps=fps,
                mean_brightness=mean_brightness,
                fallback_dev=target_dev,
            )
            with latest_lock:
                latest_snapshot = snap

            publish_snapshot_to_networktables(snap)
            if status_file is not None:
                try:
                    status_file.parent.mkdir(parents=True, exist_ok=True)
                    tmp_path = status_file.with_suffix(".tmp")
                    tmp_path.write_text(
                        json.dumps(snap.to_dict(), indent=2), encoding="utf-8"
                    )
                    tmp_path.replace(status_file)
                except Exception:
                    pass
    finally:
        http_srv.stop()
        cv_sink.setEnabled(False)

    return latest_snapshot


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Main."""
    parser = argparse.ArgumentParser(
        description="Team 10070 Separate-Process USB Camera Diagnostic Worker (cscore)"
    )
    parser.add_argument("--device", type=int, default=None, help="Preferred USB camera index (e.g. 0)")
    parser.add_argument("--path", type=str, default=None, help="Preferred V4L2 device path (e.g. /dev/video0)")
    parser.add_argument("--width", type=int, default=DEFAULT_STREAM_WIDTH, help="Stream width in pixels")
    parser.add_argument("--height", type=int, default=DEFAULT_STREAM_HEIGHT, help="Stream height in pixels")
    parser.add_argument("--fps", type=int, default=DEFAULT_STREAM_FPS, help="Target stream FPS")
    parser.add_argument("--mjpeg-port", type=int, default=DEFAULT_MJPEG_PORT, help="MJPEG stream HTTP port")
    parser.add_argument(
        "--status-port",
        type=int,
        default=DEFAULT_DIAGNOSTIC_HTTP_PORT,
        help="Diagnostic status web dashboard HTTP port",
    )
    parser.add_argument(
        "--stale-timeout",
        type=float,
        default=DEFAULT_STALE_TIMEOUT_S,
        help="Seconds without a new frame before flagging STALE_VIDEO",
    )
    parser.add_argument(
        "--status-file",
        type=str,
        default=str(DEFAULT_STATUS_FILE),
        help="Path to write JSON status snapshot for parent diagnostic process",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional run duration in seconds (default: run until interrupted)",
    )

    # When launched via `python3 -m cscore cscore_camera_worker.py:main`, sys.argv
    # belongs to `cscore.__main__`, so only parse custom CLI flags when invoked directly.
    if argv is not None:
        args = parser.parse_args(list(argv))
    elif Path(sys.argv[0]).name == Path(__file__).name:
        args = parser.parse_args()
    else:
        args = parser.parse_args([])

    # Start NetworkTables client/server if not already started by `python -m cscore`
    nt_inst = NetworkTableInstance.getDefault()
    if not nt_inst.isConnected():
        nt_inst.startServer()

    run_worker_loop(
        preferred_dev=args.device,
        preferred_path=args.path,
        width=args.width,
        height=args.height,
        fps=args.fps,
        mjpeg_port=args.mjpeg_port,
        diagnostic_http_port=args.status_port,
        stale_timeout_s=args.stale_timeout,
        status_file=Path(args.status_file) if args.status_file else None,
        duration_s=args.duration,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
