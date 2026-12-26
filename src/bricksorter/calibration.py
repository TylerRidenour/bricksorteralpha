"""Interactive calibration utilities for chute bin angles, Lab colors, and camera ROIs."""

from __future__ import annotations

from pathlib import Path

import cv2

from bricksorter.classifiers.local_color import extract_brick_lab
from bricksorter.config import (
    AppConfig,
    BinConfig,
    ColorSwatch,
    save_chute_bins,
    save_color_swatches,
)
from bricksorter.hardware import create_controller
from bricksorter.vision.camera import build_dashboard_frame, create_camera_rig


def run_chute_calibration(config: AppConfig, config_dir: Path, force_mock: bool = False) -> None:
    """Interactively home and jog the chute motor to record exact angles for each bin."""
    bins = dict(config.hardware.chute.bins)
    print("\n=== Chute Bin Angle Calibration ===")
    print("Commands:")
    print("  h          -> Home chute to 0 deg")
    print("  +N / -N    -> Jog chute by N degrees (e.g. +10, -5, +45)")
    print("  save <id>  -> Save current angle as bin (e.g. save bin_0, save bin_2)")
    print("  goto <id>  -> Test moving to a saved bin")
    print("  list       -> Show saved bins")
    print("  write      -> Write bins to config/hardware.yaml and exit")
    print("  q          -> Quit without saving\n")

    controller = create_controller(config.hardware, force_mock=force_mock)
    with controller:
        while True:
            angle = controller.get_chute_angle()
            raw = input(f"[chute={angle:.1f} deg] > ").strip()
            if not raw:
                continue
            parts = raw.split()
            cmd = parts[0].lower()

            if cmd == "q":
                print("Exited without saving.")
                return
            if cmd == "h":
                controller.home_chute()
                print("Chute homed to 0.0 deg.")
            elif cmd == "list":
                for b in bins.values():
                    print(f"  {b.bin_id}: {b.angle_deg:.1f} deg ({b.label})")
            elif cmd == "write":
                save_chute_bins(config_dir / "hardware.yaml", bins)
                print(f"Saved {len(bins)} bins to {config_dir / 'hardware.yaml'}.")
                return
            elif cmd == "save" and len(parts) >= 2:
                bin_id = parts[1]
                label = " ".join(parts[2:]) if len(parts) > 2 else bins.get(
                    bin_id, BinConfig(bin_id, angle, bin_id)
                ).label
                bins[bin_id] = BinConfig(bin_id=bin_id, angle_deg=angle, label=label)
                config.hardware.chute.bins[bin_id] = bins[bin_id]
                print(f"Recorded {bin_id} at {angle:.1f} deg ({label}).")
            elif cmd == "goto" and len(parts) == 2:
                target_id = parts[1]
                if target_id not in bins:
                    print(f"Unknown bin '{target_id}'.")
                    continue
                actual = controller.move_chute_to_angle(bins[target_id].angle_deg)
                print(f"Moved to {target_id}: target={bins[target_id].angle_deg:.1f}, actual={actual:.1f} deg.")
            elif cmd.startswith(("+", "-")):
                try:
                    delta = float(cmd)
                except ValueError:
                    print("Invalid jog value. Example: +15 or -10")
                    continue
                actual = controller.jog_chute(delta)
                print(f"Chute now at {actual:.1f} deg.")
            else:
                print("Unrecognized command.")


def run_color_calibration(config: AppConfig, config_dir: Path, force_mock: bool = False) -> None:
    """Capture reference LEGO bricks under your scanner lighting to calibrate config/colors.yaml."""
    swatches = dict(config.colors.swatches)
    rig = create_camera_rig(config.hardware.cameras, force_mock=force_mock)

    print("\n=== CIELAB Color Calibration ===")
    print("1) Clear the scan platform and press Enter to capture the empty background.")
    with rig:
        input("Press Enter when the scan platform is empty...")
        rig.capture_backgrounds()
        print("Background captured!\n")
        print("Now place one sample brick at a time on the platform.")
        print("Type `<color_name> [family]` (e.g. `red red` or `light_bluish_gray gray`), `write`, or `q`.\n")

        while True:
            entry = input("[color] > ").strip()
            if not entry:
                continue
            if entry.lower() == "q":
                print("Exited without saving.")
                return
            if entry.lower() == "write":
                save_color_swatches(config_dir / "colors.yaml", swatches)
                print(f"Saved {len(swatches)} color swatches to {config_dir / 'colors.yaml'}.")
                return

            tokens = entry.split()
            name = tokens[0].lower()
            existing = swatches.get(name)
            family = tokens[1].lower() if len(tokens) > 1 else (existing.family if existing else name)

            capture = None
            for _ in range(config.hardware.camera.stable_frames + 3):
                capture, _, _ = rig.poll_brick_capture()
                if capture is not None:
                    break

            if capture is None:
                print("No brick detected in ROI. Reposition the brick and try again.")
                continue

            lab = extract_brick_lab(
                capture.crop_bgr,
                capture.mask,
                glare_v_threshold=config.colors.glare_v_threshold,
                glare_s_threshold=config.colors.glare_s_threshold,
            )
            # Compute approximate RGB preview from median Lab
            lab_px = cv2.cvtColor(
                cv2.UMat(
                    __import__("numpy").array([[[int(lab[0]), int(lab[1]), int(lab[2])]]], dtype="uint8")
                ),
                cv2.COLOR_LAB2RGB,
            ).get()[0, 0]
            rgb = (int(lab_px[0]), int(lab_px[1]), int(lab_px[2]))
            swatches[name] = ColorSwatch(name=name, family=family, lab=lab, rgb=rgb)
            print(f"Calibrated '{name}' (family={family}) -> Lab={tuple(round(v, 1) for v in lab)}, RGB={rgb}")


def run_camera_preview(config: AppConfig, force_mock: bool = False) -> None:
    """Open live multi-camera preview drawing scan ROIs, mirror ROIs, and chute view."""
    rig = create_camera_rig(config.hardware.cameras, force_mock=force_mock)
    print("Opening camera preview. Press 'q' to quit, 'b' to capture background.")
    with rig:
        rig.capture_backgrounds()
        try:
            while True:
                _, frames, brick_present = rig.poll_brick_capture()
                annotated = {}
                for name, frame in frames.items():
                    vis = frame.copy()
                    seg = rig.segmenters.get(name)
                    if seg is not None:
                        if seg.config.roi is not None:
                            x, y, w, h = seg.config.roi
                            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
                            cv2.putText(vis, "SCAN ROI", (x + 6, y + 22),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        for m in seg.config.mirror_views:
                            mx, my, mw, mh = m.roi
                            color = (255, 180, 0) if m.enabled else (120, 120, 120)
                            cv2.rectangle(vis, (mx, my), (mx + mw, my + mh), color, 2)
                            tag = f"MIRROR:{m.name} ({'ON' if m.enabled else 'OFF'})"
                            cv2.putText(vis, tag, (mx + 4, my + 20),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    annotated[name] = vis

                grid = build_dashboard_frame(
                    annotated,
                    status_lines=[
                        (
                            f"Brick detected: {brick_present} | Active scan cams: {list(rig.segmenters)} | "
                            f"Chute cam: {'ON' if rig.chute_monitor else 'OFF'} | [q=quit b=bg]"
                        )
                    ],
                )
                cv2.imshow("bricksorteralpha - Camera & Mirror ROI Preview", grid)
                key = cv2.waitKey(30) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("b"):
                    rig.capture_backgrounds()
        finally:
            cv2.destroyAllWindows()
