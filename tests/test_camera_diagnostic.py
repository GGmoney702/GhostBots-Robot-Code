"""Tests for camera_diagnostic.py and cscore_camera_worker.py."""

import ast
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import List

from ntcore import NetworkTableInstance
import numpy as np

import camera_diagnostic
import cscore_camera_worker
from cscore_camera_worker import (
    CameraDiagnosticMonitor,
    HARDWARE_DIAGNOSTIC_SOURCE,
    LOGITECH_C270_PRODUCT_ID,
    LOGITECH_VENDOR_ID,
    SIMULATED_VISION_SOURCE,
    YellowBallDetection,
    annotate_diagnostic_frame,
    detect_yellow_fuel_ball,
    identify_usb_cameras,
    publish_snapshot_to_networktables,
    render_diagnostic_html,
    select_target_usb_camera,
)
from subsystems.camera_subsystem import CameraSubsystem


@dataclass
class _FakeUsbCameraInfo:
    dev: int
    path: str
    name: str
    vendorId: int = 0
    productId: int = 0
    otherPaths: List[str] = field(default_factory=list)


def test_identify_and_select_logitech_c270_camera() -> None:
    """Verify Logitech C270 identification by VID:PID, V4L2 name, and by-id symlink."""
    fake_devices = [
        _FakeUsbCameraInfo(
            dev=0,
            path="/dev/video0",
            name="Generic USB Capture",
            vendorId=0x1234,
            productId=0x5678,
        ),
        _FakeUsbCameraInfo(
            dev=1,
            path="/dev/video1",
            name="UVC Camera (046d:0825)",
            vendorId=LOGITECH_VENDOR_ID,
            productId=LOGITECH_C270_PRODUCT_ID,
            otherPaths=[
                "/dev/v4l/by-id/usb-046d_0825_C270-video-index0",
                "/dev/v4l/by-path/platform-ci_hdrc.0-usb-0:1.2:1.0-video-index0",
            ],
        ),
    ]
    candidates = identify_usb_cameras(enumerator=lambda: fake_devices)
    assert len(candidates) == 2
    assert not candidates[0].is_logitech_c270
    assert candidates[1].is_logitech_c270
    assert candidates[1].is_logitech
    assert candidates[1].vendor_product_hex == "046d:0825"

    # Automatic selection prefers the Logitech C270 even when it is on /dev/video1
    selected = select_target_usb_camera(candidates)
    assert selected is not None
    assert selected.dev == 1
    assert selected.path == "/dev/video1"
    assert selected.is_logitech_c270

    # Explicit device or path overrides are respected
    override_dev = select_target_usb_camera(candidates, preferred_dev=0)
    assert override_dev is not None and override_dev.dev == 0

    override_path = select_target_usb_camera(
        candidates,
        preferred_path="/dev/v4l/by-id/usb-046d_0825_C270-video-index0",
    )
    assert override_path is not None and override_path.dev == 1

    report = camera_diagnostic.format_camera_identification_report(candidates, selected)
    assert "[LOGITECH C270 MATCH]" in report
    assert "<-- SELECTED" in report
    assert HARDWARE_DIAGNOSTIC_SOURCE in report


def test_frame_freshness_missing_and_stale_detection() -> None:
    """Frame freshness missing and stale detection."""
    c270 = identify_usb_cameras(
        enumerator=lambda: [
            _FakeUsbCameraInfo(
                dev=0,
                path="/dev/video0",
                name="Logitech Webcam C270",
                vendorId=LOGITECH_VENDOR_ID,
                productId=LOGITECH_C270_PRODUCT_ID,
            )
        ]
    )[0]

    monitor = CameraDiagnosticMonitor(stale_timeout_s=1.0, startup_grace_s=2.0)

    # 1. Missing camera (unplugged / 0 enumerated)
    snap_missing = monitor.update(
        now_s=10.0,
        enumerated_cameras=[],
        selected_camera=None,
        is_connected=False,
        last_frame_time_us=0,
    )
    assert snap_missing.status == CameraDiagnosticMonitor.STATUS_DISCONNECTED_MISSING
    assert not snap_missing.connected
    assert not snap_missing.receiving_fresh_frames
    assert snap_missing.is_missing
    assert not snap_missing.is_stale
    assert "MISSING VIDEO" in snap_missing.status_message

    # 2. Connected, waiting for first frame (within 2.0s grace period)
    snap_waiting = monitor.update(
        now_s=11.0,
        enumerated_cameras=[c270],
        selected_camera=c270,
        is_connected=True,
        last_frame_time_us=0,
    )
    assert snap_waiting.status == CameraDiagnosticMonitor.STATUS_WAITING_FIRST_FRAME
    assert snap_waiting.connected
    assert not snap_waiting.receiving_fresh_frames
    assert not snap_waiting.is_stale
    assert not snap_waiting.is_missing

    # 3. Connected, still zero frames after startup grace period (> 2.0s) -> STALE_VIDEO
    snap_no_first_frame = monitor.update(
        now_s=13.5,
        enumerated_cameras=[c270],
        selected_camera=c270,
        is_connected=True,
        last_frame_time_us=0,
    )
    assert snap_no_first_frame.status == CameraDiagnosticMonitor.STATUS_STALE_VIDEO
    assert snap_no_first_frame.connected
    assert not snap_no_first_frame.receiving_fresh_frames
    assert snap_no_first_frame.is_stale
    assert "STALE VIDEO" in snap_no_first_frame.status_message

    # 4. First fresh frame arrives at t=14.0s -> CONNECTED_FRESH
    snap_fresh_1 = monitor.update(
        now_s=14.0,
        enumerated_cameras=[c270],
        selected_camera=c270,
        is_connected=True,
        last_frame_time_us=1_000_000,
        actual_fps=15.0,
    )
    assert snap_fresh_1.status == CameraDiagnosticMonitor.STATUS_CONNECTED_FRESH
    assert snap_fresh_1.connected
    assert snap_fresh_1.receiving_fresh_frames
    assert not snap_fresh_1.is_stale
    assert not snap_fresh_1.is_missing
    assert snap_fresh_1.frame_count == 1
    assert snap_fresh_1.frame_age_ms == 0.0
    assert "LIVE VIDEO OK" in snap_fresh_1.status_message

    # 5. Frame timestamp does not change for 0.4s (still <= 1.0s threshold) -> still fresh
    snap_fresh_still = monitor.update(
        now_s=14.4,
        enumerated_cameras=[c270],
        selected_camera=c270,
        is_connected=True,
        last_frame_time_us=1_000_000,
        actual_fps=15.0,
    )
    assert snap_fresh_still.status == CameraDiagnosticMonitor.STATUS_CONNECTED_FRESH
    assert snap_fresh_still.receiving_fresh_frames
    assert snap_fresh_still.frame_age_ms == 400.0

    # 6. Frame timestamp frozen for 1.5s (> 1.0s threshold) -> STALE_VIDEO
    snap_stale = monitor.update(
        now_s=15.5,
        enumerated_cameras=[c270],
        selected_camera=c270,
        is_connected=True,
        last_frame_time_us=1_000_000,
        actual_fps=0.0,
    )
    assert snap_stale.status == CameraDiagnosticMonitor.STATUS_STALE_VIDEO
    assert snap_stale.connected
    assert not snap_stale.receiving_fresh_frames
    assert snap_stale.is_stale
    assert not snap_stale.is_missing
    assert snap_stale.frame_age_ms == 1500.0
    assert "STALE VIDEO" in snap_stale.status_message

    # 7. New frame arrives at t=15.6s -> immediately recovers to CONNECTED_FRESH
    snap_recovered = monitor.update(
        now_s=15.6,
        enumerated_cameras=[c270],
        selected_camera=c270,
        is_connected=True,
        last_frame_time_us=2_600_000,
        actual_fps=15.0,
    )
    assert snap_recovered.status == CameraDiagnosticMonitor.STATUS_CONNECTED_FRESH
    assert snap_recovered.receiving_fresh_frames
    assert not snap_recovered.is_stale
    assert snap_recovered.frame_count == 2


def test_diagnostic_is_independent_of_robot_subsystems_and_motors() -> None:
    """Diagnostic is independent of robot subsystems and motors."""
    forbidden_modules = {
        "rev",
        "phoenix6",
        "robot",
        "robotcontainer",
        "drive_subsystem",
        "fuel_subsystem",
        "climber_subsystem",
        "subsystems.drive_subsystem",
        "subsystems.fuel_subsystem",
        "subsystems.climber_subsystem",
    }
    root = Path(camera_diagnostic.__file__).resolve().parent
    for filename in ("camera_diagnostic.py", "cscore_camera_worker.py"):
        source = (root / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        imported_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_names.add(alias.name)
                    imported_names.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_names.add(node.module)
                imported_names.add(node.module.split(".")[0])

        overlap = forbidden_modules.intersection(imported_names)
        assert not overlap, f"{filename} must not import motor/subsystem modules: {overlap}"


def test_separate_process_command_and_worker_execution(tmp_path: Path) -> None:
    """Separate process command and worker execution."""
    worker_script = Path(cscore_camera_worker.__file__).resolve()
    default_cmd = camera_diagnostic.build_worker_command(worker_script=worker_script)
    assert default_cmd == [
        sys.executable,
        "-m",
        "cscore",
        f"{worker_script}:main",
    ]

    status_file = tmp_path / "diag_status.json"
    proc = camera_diagnostic.launch_camera_worker_process(
        worker_script=worker_script,
        mjpeg_port=1191,
        status_port=5815,
        status_file=status_file,
        duration=0.45,
        use_cscore_module_runner=False,
    )
    try:
        exit_code = proc.wait(timeout=8.0)
    finally:
        if proc.poll() is None:
            proc.kill()

    assert exit_code == 0
    assert status_file.exists()
    data = json.loads(status_file.read_text(encoding="utf-8"))
    assert data["source"] == HARDWARE_DIAGNOSTIC_SOURCE
    assert data["source"] != SIMULATED_VISION_SOURCE
    assert data["motor_controllers_constructed"] is False
    assert data["actuators_commanded"] is False
    assert "UNMEASURED" in data["mount_calibration_status"]


def test_real_vs_simulated_vision_explicitly_distinguished() -> None:
    """Real vs simulated vision explicitly distinguished."""
    monitor = CameraDiagnosticMonitor()
    snap = monitor.update(
        now_s=1.0,
        enumerated_cameras=[],
        selected_camera=None,
        is_connected=False,
        last_frame_time_us=0,
    )
    nt_inst = NetworkTableInstance.getDefault()
    publish_snapshot_to_networktables(snap, nt_inst=nt_inst)
    tbl = nt_inst.getTable("CameraDiagnostic")
    assert tbl.getString("Source", "") == HARDWARE_DIAGNOSTIC_SOURCE
    assert tbl.getString("Source", "") != SIMULATED_VISION_SOURCE
    assert tbl.getBoolean("MotorControllersConstructed", True) is False
    assert tbl.getBoolean("ActuatorsCommanded", True) is False

    html = render_diagnostic_html(mjpeg_port=1181)
    assert "HARDWARE_C270_DIAGNOSTIC (Not Simulated)" in html
    assert "MOTORS &amp; SUBSYSTEMS: UNCONSTRUCTED / SAFE" in html

    cam_sub = CameraSubsystem()
    meta = cam_sub.get_hardware_camera_metadata()
    assert meta["camera_model"] == "Logitech C270 HD Webcam"
    assert meta["expected_usb_vid_pid"] == "046d:0825"
    assert meta["mount_geometry_measured"] is False
    assert meta["distance_estimation_calibrated"] is False
    assert meta["active_vision_mode"] == SIMULATED_VISION_SOURCE


def _make_frame_with_yellow_circle(
    cx: int, cy: int, radius: int, width: int = 320, height: int = 240
) -> np.ndarray:
    frame = np.full((height, width, 3), 35, dtype=np.uint8)
    yy, xx = np.ogrid[:height, :width]
    circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    # Bright yellow in BGR: (B=20, G=220, R=245)
    frame[circle] = (20, 220, 245)
    return frame


def test_yellow_fuel_ball_detector_and_overlay() -> None:
    """Verify pure-NumPy yellow ball tracking, bearing sign, noise rejection, and overlay."""
    # Empty dark frame -> not detected
    blank = np.full((240, 320, 3), 30, dtype=np.uint8)
    det_blank = detect_yellow_fuel_ball(blank)
    assert det_blank.detected is False
    assert det_blank.bearing_deg is None

    # Ball on the left side -> positive bearing (+CCW)
    left_frame = _make_frame_with_yellow_circle(cx=80, cy=140, radius=24)
    det_left = detect_yellow_fuel_ball(left_frame)
    assert det_left.detected is True
    assert det_left.center_x is not None and abs(det_left.center_x - 80) <= 6
    assert det_left.center_y is not None and abs(det_left.center_y - 140) <= 6
    assert det_left.bearing_deg is not None and det_left.bearing_deg > 10.0
    assert det_left.distance_m is None

    # Ball on the right side -> negative bearing (-CW)
    right_frame = _make_frame_with_yellow_circle(cx=240, cy=140, radius=24)
    det_right = detect_yellow_fuel_ball(right_frame)
    assert det_right.detected is True
    assert det_right.bearing_deg is not None and det_right.bearing_deg < -10.0

    # Ball centered -> bearing near 0 deg
    center_frame = _make_frame_with_yellow_circle(cx=160, cy=120, radius=24)
    det_center = detect_yellow_fuel_ball(center_frame)
    assert det_center.detected is True
    assert det_center.bearing_deg is not None and abs(det_center.bearing_deg) <= 2.0

    # Thin yellow horizontal tape strip should be rejected by aspect ratio check
    tape_frame = np.full((240, 320, 3), 30, dtype=np.uint8)
    tape_frame[100:108, 20:300] = (20, 220, 245)
    assert detect_yellow_fuel_ball(tape_frame).detected is False

    # Overlay drawing should modify bounding-box border pixels to bright green
    annotated = annotate_diagnostic_frame(center_frame, det_center)
    assert annotated.shape == center_frame.shape
    assert det_center.bbox is not None
    x1, y1, _, _ = det_center.bbox
    assert tuple(annotated[y1, x1].tolist()) == (40, 235, 60)

    # NetworkTables publishes ball detection fields when fresh
    monitor = CameraDiagnosticMonitor()
    c270 = identify_usb_cameras(
        enumerator=lambda: [
            _FakeUsbCameraInfo(
                dev=0,
                path="/dev/video0",
                name="Logitech C270",
                vendorId=LOGITECH_VENDOR_ID,
                productId=LOGITECH_C270_PRODUCT_ID,
            )
        ]
    )[0]
    snap = monitor.update(
        now_s=5.0,
        enumerated_cameras=[c270],
        selected_camera=c270,
        is_connected=True,
        last_frame_time_us=500_000,
        ball_detection=det_left,
        image_rotated_180=True,
    )
    nt_inst = NetworkTableInstance.getDefault()
    publish_snapshot_to_networktables(snap, nt_inst=nt_inst)
    tbl = nt_inst.getTable("CameraDiagnostic")
    assert tbl.getBoolean("BallDetected", False) is True
    assert tbl.getNumber("BallBearingDeg", 0.0) > 10.0
    assert tbl.getBoolean("ImageRotated180", False) is True


def test_ground_ball_distance_geometry_helper() -> None:
    """Verify pinhole ground-distance math once physical mount height and pitch are supplied."""
    # Camera 0.435 m high (0.30 m above ball center at 0.135 m), pitched -15 deg downward,
    # ball at vertical image center -> distance = 0.30 / tan(15 deg) = ~1.120 m
    dist = CameraSubsystem.estimate_ground_ball_distance_m(
        pixel_y=120.0,
        frame_height=240,
        camera_height_m=0.435,
        camera_pitch_deg=-15.0,
        vfov_deg=42.0,
        ball_radius_m=0.135,
    )
    assert dist is not None
    assert math.isclose(dist, 0.30 / math.tan(math.radians(15.0)), rel_tol=1e-2)

    # Ball above the horizon (camera tilted up 20 deg, ball at top of frame) -> None
    above = CameraSubsystem.estimate_ground_ball_distance_m(
        pixel_y=10.0,
        frame_height=240,
        camera_height_m=0.435,
        camera_pitch_deg=20.0,
    )
    assert above is None
