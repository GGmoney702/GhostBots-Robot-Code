#!/usr/bin/env python3
"""
Separate-process cscore worker for the Logitech C270 USB camera diagnostic.
Captures frames, serves the raw MJPEG stream on port 1181 and a yellow Fuel
ball tracking overlay stream on port 1182, and exposes connection, freshness,
and ball bearing telemetry on port 5805 and NetworkTables without touching
any motor controllers or robot subsystems.
"""

import argparse
from collections import deque
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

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

# Source tags keeping hardware camera diagnostic data separate from simulation
HARDWARE_DIAGNOSTIC_SOURCE = "HARDWARE_C270_DIAGNOSTIC"
SIMULATED_VISION_SOURCE = "SIMULATED_ONLY"

# Default stream and freshness settings for roboRIO 2.0 USB 2.0
DEFAULT_CAMERA_NAME = "Logitech_C270_Diagnostic"
DEFAULT_STREAM_WIDTH = 320
DEFAULT_STREAM_HEIGHT = 240
DEFAULT_STREAM_FPS = 15
DEFAULT_MJPEG_PORT = 1181
DEFAULT_OVERLAY_PORT = 1182
DEFAULT_DIAGNOSTIC_HTTP_PORT = 5805
DEFAULT_STALE_TIMEOUT_S = 1.0
DEFAULT_STARTUP_GRACE_S = 2.0
DEFAULT_C270_HFOV_DEG = 55.0
DEFAULT_C270_VFOV_DEG = 42.0
DEFAULT_STATUS_FILE = Path(
    os.environ.get(
        "GHOSTBOTS_CAMERA_DIAG_STATUS_FILE",
        str(Path.home() / "camera_diagnostic_status.json"),
    )
)


@dataclass(frozen=True)
class UsbCameraCandidate:
    """Metadata for a USB camera returned by cscore.UsbCamera.enumerateUsbCameras()."""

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


@dataclass
class YellowThresholdConfig:
    """HSV thresholds (OpenCV scale: H 0..180, S 0..255, V 0..255) for yellow Fuel balls."""

    h_min: int = 16
    h_max: int = 38
    s_min: int = 95
    v_min: int = 85
    min_area_pct: float = 0.25
    max_aspect_ratio: float = 3.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class YellowBallDetection:
    """Single-frame yellow Fuel ball detection result (bearing only; distance disabled until calibrated)."""

    detected: bool = False
    center_x: Optional[int] = None
    center_y: Optional[int] = None
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2)
    area_px: int = 0
    area_pct: float = 0.0
    bearing_deg: Optional[float] = None  # +CCW (left of center), -CW (right of center)
    confidence: float = 0.0
    distance_m: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CameraDiagnosticSnapshot:
    """Snapshot of USB camera connection, frame freshness, and yellow ball tracking."""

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
    overlay_stream_port: int = DEFAULT_OVERLAY_PORT
    overlay_stream_urls: List[str] = field(default_factory=list)
    image_rotated_180: bool = False
    ball_detection: Dict[str, Any] = field(
        default_factory=lambda: YellowBallDetection().to_dict()
    )
    yellow_thresholds: Dict[str, Any] = field(
        default_factory=lambda: YellowThresholdConfig().to_dict()
    )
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
    """Return True if the USB camera info matches a Logitech C270."""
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
    """Return True if the USB camera info matches any Logitech webcam."""
    if is_c270_camera_info(name, path, vendor_id, product_id, other_paths):
        return True
    if int(vendor_id) == LOGITECH_VENDOR_ID:
        return True
    haystack = " ".join([name or "", path or "", *list(other_paths or ())]).lower()
    return "logitech" in haystack or "046d" in haystack


def normalize_usb_camera_info(raw_info: Any) -> UsbCameraCandidate:
    """Convert a cscore.UsbCameraInfo object into UsbCameraCandidate."""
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
    """Enumerate connected USB cameras via cscore."""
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


def detect_yellow_fuel_ball(
    frame_bgr: Any,
    config: Optional[YellowThresholdConfig] = None,
    hfov_deg: float = DEFAULT_C270_HFOV_DEG,
) -> YellowBallDetection:
    """
    Detect the strongest compact yellow Fuel ball blob in a BGR image using pure NumPy.
    Returns pixel bounding box and approximate horizontal bearing (+left / -right).
    """
    if np is None or frame_bgr is None:
        return YellowBallDetection()
    if not hasattr(frame_bgr, "ndim") or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        return YellowBallDetection()

    height, width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if height < 8 or width < 8:
        return YellowBallDetection()

    cfg = config or YellowThresholdConfig()

    # Downsample for fast connected-component search on roboRIO CPU
    step = 4 if (width >= 160 and height >= 120) else 2
    sub = frame_bgr[::step, ::step, :3].astype(np.float32)
    b = sub[:, :, 0]
    g = sub[:, :, 1]
    r = sub[:, :, 2]

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c

    # OpenCV-scale HSV: H in [0, 180], S in [0, 255], V in [0, 255]
    val = max_c
    sat = np.where(max_c > 1e-3, (delta / np.maximum(max_c, 1e-3)) * 255.0, 0.0)

    safe_delta = np.where(delta > 1e-3, delta, 1.0)
    hue_deg = np.zeros_like(max_c)
    r_dom = (delta > 1e-3) & (max_c == r)
    g_dom = (delta > 1e-3) & (max_c == g) & (~r_dom)
    b_dom = (delta > 1e-3) & (~r_dom) & (~g_dom)

    hue_deg[r_dom] = (60.0 * ((g[r_dom] - b[r_dom]) / safe_delta[r_dom])) % 360.0
    hue_deg[g_dom] = 60.0 * (((b[g_dom] - r[g_dom]) / safe_delta[g_dom]) + 2.0)
    hue_deg[b_dom] = 60.0 * (((r[b_dom] - g[b_dom]) / safe_delta[b_dom]) + 4.0)
    hue_cv = hue_deg * 0.5

    mask = (
        (hue_cv >= cfg.h_min)
        & (hue_cv <= cfg.h_max)
        & (sat >= cfg.s_min)
        & (val >= cfg.v_min)
    )

    sh, sw = mask.shape
    total_cells = sh * sw
    min_cells = max(3, int(math.ceil((cfg.min_area_pct / 100.0) * total_cells)))
    if int(mask.sum()) < min_cells:
        return YellowBallDetection()

    visited = np.zeros((sh, sw), dtype=bool)
    ys, xs = np.nonzero(mask)

    best_score = -1.0
    best_blob: Optional[Tuple[int, int, int, int, float, float, int, float]] = None

    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if visited[start_y, start_x]:
            continue
        q: deque[Tuple[int, int]] = deque([(start_y, start_x)])
        visited[start_y, start_x] = True

        count = 0
        sum_x = 0
        sum_y = 0
        min_x = max_x = start_x
        min_y = max_y = start_y

        while q:
            cy, cx = q.popleft()
            count += 1
            sum_x += cx
            sum_y += cy
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy

            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < sh and 0 <= nx < sw and not visited[ny, nx] and mask[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))

        if count < min_cells:
            continue

        bw = (max_x - min_x) + 1
        bh = (max_y - min_y) + 1
        aspect = max(bw / max(1, bh), bh / max(1, bw))
        if aspect > cfg.max_aspect_ratio:
            continue

        fill_ratio = count / float(bw * bh)
        # Prefer larger, rounder blobs (a circle fills ~pi/4 = 0.785 of its bounding box)
        shape_score = max(0.25, 1.0 - abs(fill_ratio - 0.785))
        score = count * shape_score
        if score > best_score:
            best_score = score
            best_blob = (
                min_x,
                min_y,
                max_x,
                max_y,
                sum_x / float(count),
                sum_y / float(count),
                count,
                fill_ratio,
            )

    if best_blob is None:
        return YellowBallDetection()

    min_x, min_y, max_x, max_y, avg_x, avg_y, cell_count, fill_ratio = best_blob
    x1 = max(0, min(width - 1, min_x * step))
    y1 = max(0, min(height - 1, min_y * step))
    x2 = max(0, min(width - 1, (max_x + 1) * step - 1))
    y2 = max(0, min(height - 1, (max_y + 1) * step - 1))
    center_x = max(0, min(width - 1, int(round((avg_x + 0.5) * step))))
    center_y = max(0, min(height - 1, int(round((avg_y + 0.5) * step))))

    area_px = cell_count * step * step
    area_pct = (cell_count / float(total_cells)) * 100.0

    half_w = width / 2.0
    norm_x = (center_x - half_w) / half_w
    bearing_deg = -math.degrees(
        math.atan(norm_x * math.tan(math.radians(hfov_deg / 2.0)))
    )
    confidence = min(0.99, max(0.35, fill_ratio * min(1.0, area_pct / 2.5 + 0.45)))

    return YellowBallDetection(
        detected=True,
        center_x=center_x,
        center_y=center_y,
        bbox=(x1, y1, x2, y2),
        area_px=area_px,
        area_pct=round(area_pct, 2),
        bearing_deg=round(bearing_deg, 1),
        confidence=round(confidence, 2),
        distance_m=None,
    )


def annotate_diagnostic_frame(
    frame_bgr: Any, detection: YellowBallDetection
) -> Any:
    """Draw center guide lines and the detected yellow ball bounding box using pure NumPy."""
    if np is None or frame_bgr is None:
        return frame_bgr
    out = frame_bgr.copy()
    h, w = out.shape[0], out.shape[1]
    mid_x = w // 2
    mid_y = h // 2

    # Cyan center crosshair (BGR: 240, 210, 40)
    out[:, max(0, mid_x - 1) : min(w, mid_x + 1)] = (240, 210, 40)
    out[max(0, mid_y - 1) : min(h, mid_y + 1), max(0, mid_x - 14) : min(w, mid_x + 15)] = (
        240,
        210,
        40,
    )

    if detection.detected and detection.bbox is not None:
        x1, y1, x2, y2 = detection.bbox
        thickness = 2
        green = (40, 235, 60)
        out[y1 : min(h, y1 + thickness), x1 : x2 + 1] = green
        out[max(0, y2 - thickness + 1) : y2 + 1, x1 : x2 + 1] = green
        out[y1 : y2 + 1, x1 : min(w, x1 + thickness)] = green
        out[y1 : y2 + 1, max(0, x2 - thickness + 1) : x2 + 1] = green

        if detection.center_x is not None and detection.center_y is not None:
            cx, cy = detection.center_x, detection.center_y
            out[max(0, cy - 1) : min(h, cy + 2), max(0, cx - 8) : min(w, cx + 9)] = green
            out[max(0, cy - 8) : min(h, cy + 9), max(0, cx - 1) : min(w, cx + 2)] = green

    return out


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
        overlay_port: int = DEFAULT_OVERLAY_PORT,
        diagnostic_http_port: int = DEFAULT_DIAGNOSTIC_HTTP_PORT,
        team_number: int = 10070,
    ) -> None:
        self.stale_timeout_s = max(0.1, float(stale_timeout_s))
        self.startup_grace_s = max(0.1, float(startup_grace_s))
        self.mjpeg_port = int(mjpeg_port)
        self.overlay_port = int(overlay_port)
        self.diagnostic_http_port = int(diagnostic_http_port)
        self.team_number = int(team_number)

        self.frame_count: int = 0
        self._last_seen_frame_time_us: int = 0
        self._last_frame_wall_time_s: Optional[float] = None
        self._connected_since_s: Optional[float] = None

    def _build_urls(self) -> tuple[List[str], List[str], List[str]]:
        hosts = [
            f"roborio-{self.team_number}-frc.local",
            "172.22.11.2",
            "10.100.70.2",
        ]
        stream_urls = [
            f"http://{h}:{self.mjpeg_port}/?action=stream" for h in hosts
        ]
        overlay_urls = [
            f"http://{h}:{self.overlay_port}/?action=stream" for h in hosts
        ]
        dashboard_urls = [
            f"http://{h}:{self.diagnostic_http_port}/" for h in hosts
        ]
        return stream_urls, overlay_urls, dashboard_urls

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
        image_rotated_180: bool = False,
        ball_detection: Optional[YellowBallDetection] = None,
        yellow_thresholds: Optional[YellowThresholdConfig] = None,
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

        stream_urls, overlay_urls, dashboard_urls = self._build_urls()
        det = ball_detection if (receiving_fresh and ball_detection is not None) else YellowBallDetection()
        thresh = yellow_thresholds or YellowThresholdConfig()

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
            overlay_stream_port=self.overlay_port,
            diagnostic_http_port=self.diagnostic_http_port,
            stream_urls=stream_urls,
            overlay_stream_urls=overlay_urls,
            dashboard_urls=dashboard_urls,
            image_rotated_180=bool(image_rotated_180),
            ball_detection=det.to_dict(),
            yellow_thresholds=thresh.to_dict(),
        )


def publish_snapshot_to_networktables(
    snapshot: CameraDiagnosticSnapshot,
    nt_inst: Optional[NetworkTableInstance] = None,
) -> None:
    """Publish camera diagnostic and ball tracking status to NetworkTables."""
    inst = nt_inst or NetworkTableInstance.getDefault()
    det = snapshot.ball_detection or {}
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
        tbl.putBoolean("ImageRotated180", snapshot.image_rotated_180)
        tbl.putBoolean("BallDetected", bool(det.get("detected", False)))
        tbl.putNumber(
            "BallBearingDeg",
            float(det["bearing_deg"]) if det.get("bearing_deg") is not None else 0.0,
        )
        tbl.putNumber("BallAreaPct", float(det.get("area_pct", 0.0)))
        tbl.putNumber(
            "BallCenterX",
            int(det["center_x"]) if det.get("center_x") is not None else -1,
        )
        tbl.putNumber(
            "BallCenterY",
            int(det["center_y"]) if det.get("center_y") is not None else -1,
        )
        tbl.putNumber("BallConfidence", float(det.get("confidence", 0.0)))
        tbl.putString("MountCalibrationStatus", snapshot.mount_calibration_status)
        tbl.putBoolean(
            "MotorControllersConstructed", snapshot.motor_controllers_constructed
        )
        tbl.putBoolean("ActuatorsCommanded", snapshot.actuators_commanded)
        if snapshot.stream_urls:
            tbl.putString("PrimaryStreamUrl", snapshot.stream_urls[0])
        if snapshot.overlay_stream_urls:
            tbl.putString("OverlayStreamUrl", snapshot.overlay_stream_urls[0])
        if snapshot.dashboard_urls:
            tbl.putString("PrimaryDashboardUrl", snapshot.dashboard_urls[0])


def render_diagnostic_html(
    mjpeg_port: int = DEFAULT_MJPEG_PORT,
    overlay_port: int = DEFAULT_OVERLAY_PORT,
) -> str:
    """Return the diagnostic HTML dashboard with raw/overlay toggle and live tuning."""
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
    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 10px;
    }}
    .btn {{
      border: 1px solid var(--border);
      background: #0f172a;
      color: var(--text);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }}
    .btn.active {{ background: #0284c7; border-color: #38bdf8; }}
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
    td {{ padding: 6px 4px; border-bottom: 1px solid rgba(148, 163, 184, 0.15); }}
    td:first-child {{ color: var(--muted); width: 44%; }}
    td:last-child {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-weight: 600; }}
    .sliders {{
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px 14px;
      font-size: 12px;
      color: var(--muted);
    }}
    .sliders input {{ width: 100%; }}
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
    Connecting to camera diagnostic worker...
  </div>

  <div class="grid">
    <div class="card">
      <h2>Live USB Camera Stream</h2>
      <div class="toolbar">
        <button id="btnOverlay" class="btn active" onclick="setStreamView('overlay')">Tracking Overlay (Port {overlay_port})</button>
        <button id="btnRaw" class="btn" onclick="setStreamView('raw')">Raw C270 Feed (Port {mjpeg_port})</button>
        <button id="btnFlip" class="btn" onclick="toggleFlip()">Flip Image 180&deg;</button>
      </div>
      <div class="video-box">
        <img id="mjpegStream" alt="Live MJPEG Stream from Logitech C270" />
      </div>
      <div class="note">
        Raw stream: <a id="rawStreamLink" href="#" target="_blank" rel="noopener">raw</a> |
        Overlay stream: <a id="overlayStreamLink" href="#" target="_blank" rel="noopener">overlay</a><br />
        Hold or roll a yellow Fuel ball in front of the C270 to verify live video and green bounding-box tracking.
      </div>
    </div>

    <div class="card">
      <h2>Connection, Freshness &amp; Ball Tracking</h2>
      <table>
        <tbody>
          <tr><td>Diagnostic Status</td><td id="valStatus">-</td></tr>
          <tr><td>Camera Connected</td><td id="valConnected">-</td></tr>
          <tr><td>Receiving Fresh Frames</td><td id="valFresh">-</td></tr>
          <tr><td>Yellow Fuel Ball</td><td id="valBall">-</td></tr>
          <tr><td>Ball Bearing (Approx)</td><td id="valBearing">-</td></tr>
          <tr><td>Ball Center / Area</td><td id="valBallPos">-</td></tr>
          <tr><td>Image Orientation</td><td id="valFlip">Normal (0 deg)</td></tr>
          <tr><td>Detected Camera Name</td><td id="valCamName">-</td></tr>
          <tr><td>USB Device Path</td><td id="valPath">-</td></tr>
          <tr><td>USB VID:PID / C270 Match</td><td id="valVidPid">-</td></tr>
          <tr><td>Resolution &amp; FPS</td><td id="valResFps">-</td></tr>
          <tr><td>Frames Received / Age</td><td id="valFrames">-</td></tr>
          <tr><td>Mean Frame Brightness</td><td id="valBrightness">-</td></tr>
          <tr><td>Vision Data Source</td><td id="valSource">-</td></tr>
          <tr><td>Mount Calibration</td><td id="valMount">-</td></tr>
        </tbody>
      </table>

      <div class="sliders">
        <label>Hue Min (<span id="lblHMin">16</span>)<input id="slHMin" type="range" min="0" max="60" value="16" onchange="sendConfig()" /></label>
        <label>Hue Max (<span id="lblHMax">38</span>)<input id="slHMax" type="range" min="15" max="90" value="38" onchange="sendConfig()" /></label>
        <label>Sat Min (<span id="lblSMin">95</span>)<input id="slSMin" type="range" min="20" max="240" value="95" onchange="sendConfig()" /></label>
        <label>Val Min (<span id="lblVMin">85</span>)<input id="slVMin" type="range" min="20" max="240" value="85" onchange="sendConfig()" /></label>
      </div>
    </div>
  </div>

  <script>
    const mjpegPort = {mjpeg_port};
    const overlayPort = {overlay_port};
    const host = window.location.hostname || "172.22.11.2";
    const rawUrl = "http://" + host + ":" + mjpegPort + "/?action=stream";
    const overlayUrl = "http://" + host + ":" + overlayPort + "/?action=stream";

    document.getElementById("rawStreamLink").href = rawUrl;
    document.getElementById("rawStreamLink").textContent = rawUrl;
    document.getElementById("overlayStreamLink").href = overlayUrl;
    document.getElementById("overlayStreamLink").textContent = overlayUrl;

    function setStreamView(mode) {{
      document.getElementById("btnOverlay").classList.toggle("active", mode === "overlay");
      document.getElementById("btnRaw").classList.toggle("active", mode === "raw");
      document.getElementById("mjpegStream").src = (mode === "overlay" ? overlayUrl : rawUrl);
    }}
    setStreamView("overlay");

    async function toggleFlip() {{
      await fetch("/toggle_rotate180", {{ cache: "no-store" }});
      pollStatus();
    }}

    async function sendConfig() {{
      const hMin = document.getElementById("slHMin").value;
      const hMax = document.getElementById("slHMax").value;
      const sMin = document.getElementById("slSMin").value;
      const vMin = document.getElementById("slVMin").value;
      document.getElementById("lblHMin").textContent = hMin;
      document.getElementById("lblHMax").textContent = hMax;
      document.getElementById("lblSMin").textContent = sMin;
      document.getElementById("lblVMin").textContent = vMin;
      await fetch(`/config?h_min=${{hMin}}&h_max=${{hMax}}&s_min=${{sMin}}&v_min=${{vMin}}`, {{ cache: "no-store" }});
    }}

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
        const det = s.ball_detection || {{}};
        document.getElementById("valStatus").textContent = s.status;
        document.getElementById("valConnected").textContent = s.connected ? "YES (Connected)" : "NO (Missing / Disconnected)";
        document.getElementById("valFresh").textContent = s.receiving_fresh_frames ? "YES (Fresh Video)" : (s.is_stale ? "NO (STALE VIDEO)" : "NO");
        document.getElementById("valBall").textContent = det.detected ? "DETECTED (conf " + Math.round((det.confidence || 0) * 100) + "%)" : "No yellow ball";
        document.getElementById("valBearing").textContent = det.detected && det.bearing_deg !== null ? ((det.bearing_deg >= 0 ? "+" : "") + det.bearing_deg.toFixed(1) + " deg (+left / -right)") : "-";
        document.getElementById("valBallPos").textContent = det.detected ? ("(" + det.center_x + ", " + det.center_y + ") px | " + (det.area_pct || 0).toFixed(2) + "% area") : "-";
        document.getElementById("valFlip").textContent = s.image_rotated_180 ? "Rotated 180 deg" : "Normal (0 deg)";
        document.getElementById("btnFlip").classList.toggle("active", Boolean(s.image_rotated_180));
        document.getElementById("valCamName").textContent = s.camera_name + " (Enumerated: " + s.enumerated_camera_count + ")";
        document.getElementById("valPath").textContent = s.device_path + " (dev " + s.device_index + ")";
        document.getElementById("valVidPid").textContent = s.vendor_product_hex + (s.is_logitech_c270 ? " (Logitech C270 Confirmed)" : "");
        document.getElementById("valResFps").textContent = s.resolution + " @ " + s.actual_fps.toFixed(1) + " FPS (" + s.actual_data_rate_kbps.toFixed(1) + " kB/s)";
        document.getElementById("valFrames").textContent = String(s.frame_count) + " (" + (s.frame_age_ms !== null ? (s.frame_age_ms.toFixed(0) + " ms age") : "no frames") + ")";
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
    """HTTP server exposing `/` (dashboard), `/status` (JSON), `/toggle_rotate180`, and `/config`."""

    def __init__(
        self,
        port: int,
        mjpeg_port: int,
        overlay_port: int,
        snapshot_supplier: Callable[[], CameraDiagnosticSnapshot],
        on_toggle_rotate: Optional[Callable[[], bool]] = None,
        on_update_thresholds: Optional[Callable[[Dict[str, str]], Dict[str, Any]]] = None,
    ) -> None:
        self.port = int(port)
        self.mjpeg_port = int(mjpeg_port)
        self.overlay_port = int(overlay_port)
        self._snapshot_supplier = snapshot_supplier
        self._on_toggle_rotate = on_toggle_rotate
        self._on_update_thresholds = on_update_thresholds
        self._html_bytes = render_diagnostic_html(
            self.mjpeg_port, self.overlay_port
        ).encode("utf-8")
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _write_json(self, obj: Dict[str, Any]) -> None:
                payload = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path == "/status":
                    snap = outer._snapshot_supplier()
                    self._write_json(snap.to_dict())
                elif parsed.path == "/toggle_rotate180":
                    val = (
                        outer._on_toggle_rotate()
                        if outer._on_toggle_rotate is not None
                        else False
                    )
                    self._write_json({"ok": True, "image_rotated_180": val})
                elif parsed.path == "/config":
                    params = {k: v[0] for k, v in parse_qs(parsed.query).items() if v}
                    updated = (
                        outer._on_update_thresholds(params)
                        if outer._on_update_thresholds is not None
                        else {}
                    )
                    self._write_json({"ok": True, "yellow_thresholds": updated})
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
    overlay_port: int = DEFAULT_OVERLAY_PORT,
    diagnostic_http_port: int = DEFAULT_DIAGNOSTIC_HTTP_PORT,
    stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S,
    startup_grace_s: float = DEFAULT_STARTUP_GRACE_S,
    rotate_180: bool = False,
    status_file: Optional[Path] = DEFAULT_STATUS_FILE,
    duration_s: Optional[float] = None,
    stop_event: Optional[threading.Event] = None,
) -> CameraDiagnosticSnapshot:
    """Capture frames from the USB camera, detect yellow balls, and serve raw + overlay streams."""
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
    if not camera.setVideoMode(
        cscore.VideoMode.PixelFormat.kMJPEG, int(width), int(height), int(fps)
    ):
        camera.setResolution(int(width), int(height))
        camera.setFPS(int(fps))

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

    # Secondary annotated MJPEG stream showing the yellow Fuel ball bounding box
    overlay_source = cscore.CvSource(
        f"{DEFAULT_CAMERA_NAME}_Overlay",
        cscore.VideoMode.PixelFormat.kBGR,
        int(width),
        int(height),
        int(fps),
    )
    overlay_source.setConnected(True)
    actual_overlay_port = int(overlay_port)
    overlay_server: Optional[cscore.MjpegServer] = None
    try:
        overlay_server = cscore.MjpegServer(
            f"serve_{DEFAULT_CAMERA_NAME}_overlay_{overlay_port}", int(overlay_port)
        )
        overlay_server.setSource(overlay_source)
        actual_overlay_port = int(overlay_server.getPort())
    except Exception as exc:
        logger.warning("Could not bind overlay MJPEG port %s: %s", overlay_port, exc)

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
        overlay_port=actual_overlay_port,
        diagnostic_http_port=diagnostic_http_port,
    )

    state_lock = threading.Lock()
    runtime_rotate = bool(rotate_180)
    thresholds = YellowThresholdConfig()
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
        image_rotated_180=runtime_rotate,
        yellow_thresholds=thresholds,
    )

    def get_latest_snapshot() -> CameraDiagnosticSnapshot:
        with state_lock:
            return latest_snapshot

    def toggle_rotate() -> bool:
        nonlocal runtime_rotate
        with state_lock:
            runtime_rotate = not runtime_rotate
            return runtime_rotate

    def update_thresholds(params: Dict[str, str]) -> Dict[str, Any]:
        with state_lock:
            if "h_min" in params:
                thresholds.h_min = max(0, min(180, int(params["h_min"])))
            if "h_max" in params:
                thresholds.h_max = max(thresholds.h_min, min(180, int(params["h_max"])))
            if "s_min" in params:
                thresholds.s_min = max(0, min(255, int(params["s_min"])))
            if "v_min" in params:
                thresholds.v_min = max(0, min(255, int(params["v_min"])))
            return thresholds.to_dict()

    http_srv = _DiagnosticStatusHttpServer(
        port=diagnostic_http_port,
        mjpeg_port=actual_mjpeg_port,
        overlay_port=actual_overlay_port,
        snapshot_supplier=get_latest_snapshot,
        on_toggle_rotate=toggle_rotate,
        on_update_thresholds=update_thresholds,
    )
    http_srv.start()

    start_mono = time.monotonic()
    last_enum_mono = start_mono
    mean_brightness: Optional[float] = None
    actual_w, actual_h = int(width), int(height)
    latest_detection = YellowBallDetection()

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            now_mono = time.monotonic()
            if duration_s is not None and (now_mono - start_mono) >= float(duration_s):
                break

            if (now_mono - last_enum_mono) >= 1.0:
                candidates = identify_usb_cameras()
                selected = select_target_usb_camera(
                    candidates,
                    preferred_dev=preferred_dev,
                    preferred_path=preferred_path,
                )
                last_enum_mono = now_mono

            with state_lock:
                cur_rotate = runtime_rotate
                cur_thresh = YellowThresholdConfig(
                    h_min=thresholds.h_min,
                    h_max=thresholds.h_max,
                    s_min=thresholds.s_min,
                    v_min=thresholds.v_min,
                    min_area_pct=thresholds.min_area_pct,
                    max_aspect_ratio=thresholds.max_aspect_ratio,
                )

            grab_ts_us = 0
            if frame_buf is not None:
                try:
                    grab_ts_us, frame_buf = cv_sink.grabFrame(frame_buf, timeout=0.15)
                    if grab_ts_us > 0 and frame_buf is not None and frame_buf.size > 0:
                        work_frame = (
                            np.ascontiguousarray(frame_buf[::-1, ::-1])
                            if cur_rotate
                            else frame_buf
                        )
                        actual_h, actual_w = int(work_frame.shape[0]), int(work_frame.shape[1])
                        mean_brightness = float(work_frame.mean())
                        latest_detection = detect_yellow_fuel_ball(
                            work_frame, config=cur_thresh
                        )
                        annotated = annotate_diagnostic_frame(work_frame, latest_detection)
                        overlay_source.putFrame(annotated)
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
                image_rotated_180=cur_rotate,
                ball_detection=latest_detection,
                yellow_thresholds=cur_thresh,
            )
            with state_lock:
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
    """Run the camera diagnostic worker process."""
    parser = argparse.ArgumentParser(
        description="Team 10070 Separate-Process USB Camera Diagnostic Worker (cscore)"
    )
    parser.add_argument("--device", type=int, default=None, help="Preferred USB camera index (e.g. 0)")
    parser.add_argument("--path", type=str, default=None, help="Preferred V4L2 device path (e.g. /dev/video0)")
    parser.add_argument("--width", type=int, default=DEFAULT_STREAM_WIDTH, help="Stream width in pixels")
    parser.add_argument("--height", type=int, default=DEFAULT_STREAM_HEIGHT, help="Stream height in pixels")
    parser.add_argument("--fps", type=int, default=DEFAULT_STREAM_FPS, help="Target stream FPS")
    parser.add_argument("--mjpeg-port", type=int, default=DEFAULT_MJPEG_PORT, help="Raw MJPEG stream HTTP port")
    parser.add_argument("--overlay-port", type=int, default=DEFAULT_OVERLAY_PORT, help="Overlay MJPEG stream HTTP port")
    parser.add_argument(
        "--status-port",
        type=int,
        default=DEFAULT_DIAGNOSTIC_HTTP_PORT,
        help="Diagnostic web dashboard HTTP port",
    )
    parser.add_argument(
        "--stale-timeout",
        type=float,
        default=DEFAULT_STALE_TIMEOUT_S,
        help="Seconds without a new frame before flagging STALE_VIDEO",
    )
    parser.add_argument(
        "--rotate180",
        action="store_true",
        help="Rotate captured image 180 degrees if the C270 is mounted upside down",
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

    if argv is not None:
        args = parser.parse_args(list(argv))
    elif Path(sys.argv[0]).name == Path(__file__).name:
        args = parser.parse_args()
    else:
        args = parser.parse_args([])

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
        overlay_port=args.overlay_port,
        diagnostic_http_port=args.status_port,
        stale_timeout_s=args.stale_timeout,
        rotate_180=args.rotate180,
        status_file=Path(args.status_file) if args.status_file else None,
        duration_s=args.duration,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
