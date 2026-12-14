#!/usr/bin/env python3
"""
Standalone USB camera diagnostic for the Logitech C270 on the roboRIO 2.0.
Launches cscore_camera_worker.py in a separate child process without importing
or initializing any motor controllers or robot subsystems.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

from cscore_camera_worker import (
    DEFAULT_DIAGNOSTIC_HTTP_PORT,
    DEFAULT_MJPEG_PORT,
    DEFAULT_OVERLAY_PORT,
    DEFAULT_STALE_TIMEOUT_S,
    DEFAULT_STREAM_FPS,
    DEFAULT_STREAM_HEIGHT,
    DEFAULT_STREAM_WIDTH,
    HARDWARE_DIAGNOSTIC_SOURCE,
    SIMULATED_VISION_SOURCE,
    UsbCameraCandidate,
    identify_usb_cameras,
    select_target_usb_camera,
)


def format_camera_identification_report(
    candidates: Sequence[UsbCameraCandidate],
    selected: Optional[UsbCameraCandidate],
) -> str:
    """Format a human-readable USB camera identification report for terminal output."""
    lines: List[str] = [
        "--- GhostBots 10070 Hardware Camera Diagnostic (Logitech C270) ---",
        f" Source Mode      : {HARDWARE_DIAGNOSTIC_SOURCE} (not {SIMULATED_VISION_SOURCE})",
        " Robot Subsystems : not started (no motor controllers or CAN writes)",
        " Mount Calibration: unmeasured (low behind front plate; distance est. off)",
    ]
    if not candidates:
        lines.append(
            " USB Cameras Found: 0 (MISSING - No USB camera detected on USB bus)"
        )
        lines.append(
            " Check that the Logitech C270 USB plug is seated in a roboRIO USB port."
        )
    else:
        lines.append(f" USB Cameras Found: {len(candidates)}")
        for cand in candidates:
            c270_tag = (
                " [LOGITECH C270 MATCH]"
                if cand.is_logitech_c270
                else (" [LOGITECH USB]" if cand.is_logitech else "")
            )
            sel_tag = (
                " <-- SELECTED"
                if (selected is not None and cand.dev == selected.dev and cand.path == selected.path)
                else ""
            )
            lines.append(
                f"   * dev={cand.dev} | path={cand.path} | name='{cand.name}' "
                f"| VID:PID={cand.vendor_product_hex}{c270_tag}{sel_tag}"
            )
            if cand.other_paths:
                lines.append(f"     aliases: {', '.join(cand.other_paths)}")
    lines.append("------------------------------------------------------------------")
    return "\n".join(lines)


def format_live_status_line(snap: Dict[str, Any]) -> str:
    """Format a concise one-line status update from a worker snapshot dictionary."""
    status = snap.get("status", "UNKNOWN")
    cam_name = snap.get("camera_name", "Unknown")
    dev_path = snap.get("device_path", "/dev/video0")
    frames = snap.get("frame_count", 0)
    age_ms = snap.get("frame_age_ms")
    fps = snap.get("actual_fps", 0.0)
    msg = snap.get("status_message", "")
    age_str = f"{age_ms:.0f}ms" if isinstance(age_ms, (int, float)) else "N/A"
    det = snap.get("ball_detection") or {}
    if det.get("detected") and det.get("bearing_deg") is not None:
        ball_str = f" | ball={det['bearing_deg']:+.1f}deg ({det.get('area_pct', 0.0):.1f}%)"
    else:
        ball_str = ""
    return (
        f"[{status}] cam='{cam_name}' ({dev_path}) | frames={frames} "
        f"| age={age_str} | fps={fps:.1f}{ball_str} | {msg}"
    )


def build_worker_command(
    *,
    worker_script: Path,
    use_cscore_module_runner: bool = True,
    device: Optional[int] = None,
    path: Optional[str] = None,
    width: int = DEFAULT_STREAM_WIDTH,
    height: int = DEFAULT_STREAM_HEIGHT,
    fps: int = DEFAULT_STREAM_FPS,
    mjpeg_port: int = DEFAULT_MJPEG_PORT,
    overlay_port: int = DEFAULT_OVERLAY_PORT,
    status_port: int = DEFAULT_DIAGNOSTIC_HTTP_PORT,
    stale_timeout: float = DEFAULT_STALE_TIMEOUT_S,
    rotate_180: bool = False,
    status_file: Optional[Path] = None,
    duration: Optional[float] = None,
) -> List[str]:
    """Build the command line used to spawn the camera worker child process."""
    has_custom_flags = any(
        [
            device is not None,
            path is not None,
            width != DEFAULT_STREAM_WIDTH,
            height != DEFAULT_STREAM_HEIGHT,
            fps != DEFAULT_STREAM_FPS,
            mjpeg_port != DEFAULT_MJPEG_PORT,
            overlay_port != DEFAULT_OVERLAY_PORT,
            status_port != DEFAULT_DIAGNOSTIC_HTTP_PORT,
            abs(stale_timeout - DEFAULT_STALE_TIMEOUT_S) > 1e-6,
            rotate_180,
            duration is not None,
        ]
    )
    if use_cscore_module_runner and not has_custom_flags:
        return [sys.executable, "-m", "cscore", f"{worker_script.resolve()}:main"]

    cmd = [
        sys.executable,
        str(worker_script.resolve()),
        "--width",
        str(int(width)),
        "--height",
        str(int(height)),
        "--fps",
        str(int(fps)),
        "--mjpeg-port",
        str(int(mjpeg_port)),
        "--overlay-port",
        str(int(overlay_port)),
        "--status-port",
        str(int(status_port)),
        "--stale-timeout",
        str(float(stale_timeout)),
    ]
    if rotate_180:
        cmd.append("--rotate180")
    if device is not None:
        cmd.extend(["--device", str(int(device))])
    if path is not None:
        cmd.extend(["--path", str(path)])
    if status_file is not None:
        cmd.extend(["--status-file", str(status_file)])
    if duration is not None:
        cmd.extend(["--duration", str(float(duration))])
    return cmd


def launch_camera_worker_process(
    *,
    worker_script: Optional[Path] = None,
    device: Optional[int] = None,
    path: Optional[str] = None,
    width: int = DEFAULT_STREAM_WIDTH,
    height: int = DEFAULT_STREAM_HEIGHT,
    fps: int = DEFAULT_STREAM_FPS,
    mjpeg_port: int = DEFAULT_MJPEG_PORT,
    overlay_port: int = DEFAULT_OVERLAY_PORT,
    status_port: int = DEFAULT_DIAGNOSTIC_HTTP_PORT,
    stale_timeout: float = DEFAULT_STALE_TIMEOUT_S,
    rotate_180: bool = False,
    status_file: Optional[Path] = None,
    duration: Optional[float] = None,
    use_cscore_module_runner: bool = True,
) -> subprocess.Popen:
    """Spawn cscore_camera_worker.py in a separate child process with a stdin pipe."""
    script_path = worker_script or (
        Path(__file__).resolve().parent / "cscore_camera_worker.py"
    )
    cmd = build_worker_command(
        worker_script=script_path,
        use_cscore_module_runner=use_cscore_module_runner,
        device=device,
        path=path,
        width=width,
        height=height,
        fps=fps,
        mjpeg_port=mjpeg_port,
        overlay_port=overlay_port,
        status_port=status_port,
        stale_timeout=stale_timeout,
        rotate_180=rotate_180,
        status_file=status_file,
        duration=duration,
    )
    env = dict(os.environ)
    if status_file is not None:
        env["GHOSTBOTS_CAMERA_DIAG_STATUS_FILE"] = str(status_file)

    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        cwd=str(script_path.parent),
        env=env,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Team 10070 Camera-Only Hardware Diagnostic (Logitech C270 on roboRIO 2.0). "
            "Runs camera capture in a separate process without touching any motors or subsystems."
        )
    )
    parser.add_argument(
        "--identify-only",
        action="store_true",
        help="Enumerate connected USB cameras, print identification report, and exit",
    )
    parser.add_argument("--device", type=int, default=None, help="Preferred USB camera index (e.g. 0)")
    parser.add_argument("--path", type=str, default=None, help="Preferred V4L2 device path (e.g. /dev/video0)")
    parser.add_argument("--width", type=int, default=DEFAULT_STREAM_WIDTH, help="Video stream width (default: 320)")
    parser.add_argument("--height", type=int, default=DEFAULT_STREAM_HEIGHT, help="Video stream height (default: 240)")
    parser.add_argument("--fps", type=int, default=DEFAULT_STREAM_FPS, help="Target stream FPS (default: 15)")
    parser.add_argument(
        "--mjpeg-port",
        type=int,
        default=DEFAULT_MJPEG_PORT,
        help="Raw MJPEG video server port (default: 1181)",
    )
    parser.add_argument(
        "--overlay-port",
        type=int,
        default=DEFAULT_OVERLAY_PORT,
        help="Ball tracking overlay MJPEG port (default: 1182)",
    )
    parser.add_argument(
        "--status-port",
        type=int,
        default=DEFAULT_DIAGNOSTIC_HTTP_PORT,
        help="Diagnostic web dashboard port (default: 5805)",
    )
    parser.add_argument(
        "--rotate180",
        action="store_true",
        help="Flip camera image 180 degrees if mounted upside down",
    )
    parser.add_argument(
        "--stale-timeout",
        type=float,
        default=DEFAULT_STALE_TIMEOUT_S,
        help="Seconds without a new frame before reporting STALE_VIDEO (default: 1.0)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration in seconds before stopping automatically",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    candidates = identify_usb_cameras()
    selected = select_target_usb_camera(
        candidates, preferred_dev=args.device, preferred_path=args.path
    )
    print(format_camera_identification_report(candidates, selected), flush=True)

    if args.identify_only:
        return 0 if candidates else 1

    status_file = Path(tempfile.gettempdir()) / f"ghostbots_cam_diag_{os.getpid()}.json"
    print(
        "\nStarting separate cscore camera worker process...\n"
        f"  * Diagnostic Web Page (Video + Tracking) : http://roborio-10070-frc.local:{args.status_port}/\n"
        f"                                             http://172.22.11.2:{args.status_port}/ (USB)\n"
        f"                                             http://10.100.70.2:{args.status_port}/ (Radio)\n"
        f"  * Tracking Overlay MJPEG Stream          : http://roborio-10070-frc.local:{args.overlay_port}/?action=stream\n"
        f"  * Raw C270 MJPEG Stream (Shuffleboard)   : http://roborio-10070-frc.local:{args.mjpeg_port}/?action=stream\n"
        "Press Ctrl+C to stop the camera diagnostic.\n",
        flush=True,
    )

    proc = launch_camera_worker_process(
        device=args.device,
        path=args.path,
        width=args.width,
        height=args.height,
        fps=args.fps,
        mjpeg_port=args.mjpeg_port,
        overlay_port=args.overlay_port,
        status_port=args.status_port,
        stale_timeout=args.stale_timeout,
        rotate_180=args.rotate180,
        status_file=status_file,
        duration=args.duration,
    )

    start_mono = time.monotonic()
    last_printed_ts = -1.0
    try:
        while proc.poll() is None:
            if args.duration is not None and (time.monotonic() - start_mono) >= (
                float(args.duration) + 1.5
            ):
                break
            if status_file.exists():
                try:
                    snap = json.loads(status_file.read_text(encoding="utf-8"))
                    snap_ts = float(snap.get("timestamp_s", 0.0))
                    if snap_ts != last_printed_ts:
                        print(format_live_status_line(snap), flush=True)
                        last_printed_ts = snap_ts
                except Exception:
                    pass
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping camera diagnostic worker process...", flush=True)
    finally:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        try:
            status_file.unlink(missing_ok=True)
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
