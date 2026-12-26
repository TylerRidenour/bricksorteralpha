"""Multi-angle USB webcam capture, background-subtraction segmentation, and chute monitoring."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Protocol

import cv2
import numpy as np

from bricksorter.config import CameraConfig, CamerasConfig, ChuteCameraConfig, MirrorViewConfig
from bricksorter.models import BrickCapture, CameraView, ChuteObservation, SizeMetrics

logger = logging.getLogger(__name__)


class FrameSource(Protocol):
    """Minimal frame source protocol implemented by live webcams and mock streams."""

    def open(self) -> None: ...
    def close(self) -> None: ...
    def read_frame(self) -> np.ndarray: ...


class OpenCVCameraStream:
    """Wrapper around cv2.VideoCapture with Windows DirectShow fallback and resolution setup."""

    def __init__(self, device_index: int, width: int, height: int, fps: int, name: str = "cam") -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self.fps = fps
        self.name = name
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        # CAP_DSHOW avoids long startup delays on Windows USB webcams; fall back to default backend.
        cap = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.device_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam '{self.name}' at device_index={self.device_index}.")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        # Warm up auto-exposure briefly
        for _ in range(5):
            cap.read()
        self._cap = cap
        logger.info("Opened camera '%s' (index=%d, %dx%d)",
                    self.name, self.device_index, self.width, self.height)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def read_frame(self) -> np.ndarray:
        if self._cap is None:
            raise RuntimeError(f"Camera '{self.name}' is not open.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame from camera '{self.name}'.")
        return frame


def crop_roi(frame: np.ndarray, roi: tuple[int, int, int, int] | None) -> np.ndarray:
    """Slice [x, y, w, h] region of interest safely within image bounds."""
    if roi is None:
        return frame
    x, y, w, h = roi
    fh, fw = frame.shape[:2]
    x0 = max(0, min(x, fw - 1))
    y0 = max(0, min(y, fh - 1))
    x1 = max(x0 + 1, min(x + w, fw))
    y1 = max(y0 + 1, min(y + h, fh))
    return frame[y0:y1, x0:x1]


def segment_brick(
    frame_bgr: np.ndarray,
    background_bgr: np.ndarray,
    config: CameraConfig,
) -> CameraView | None:
    """Detect and crop the largest foreground LEGO brick against a captured conveyor background."""
    roi_frame = crop_roi(frame_bgr, config.roi)
    roi_bg = crop_roi(background_bgr, config.roi)
    if roi_frame.shape != roi_bg.shape:
        roi_bg = cv2.resize(roi_bg, (roi_frame.shape[1], roi_frame.shape[0]))

    blur_f = cv2.GaussianBlur(roi_frame, (5, 5), 0)
    blur_bg = cv2.GaussianBlur(roi_bg, (5, 5), 0)

    # Max per-channel absolute difference preserves colored bricks with similar luminance to belt
    diff = cv2.absdiff(blur_f, blur_bg)
    diff_max = np.max(diff, axis=2)

    _, binary = cv2.threshold(diff_max, config.diff_threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(largest))
    if area_px < config.min_brick_area_px or area_px > config.max_brick_area_px:
        return None

    x, y, w, h = cv2.boundingRect(largest)
    rh, rw = roi_frame.shape[:2]
    pad = config.crop_padding_px
    cx0 = max(0, x - pad)
    cy0 = max(0, y - pad)
    cx1 = min(rw, x + w + pad)
    cy1 = min(rh, y + h + pad)

    crop_bgr = roi_frame[cy0:cy1, cx0:cx1].copy()

    # Build clean filled contour mask aligned to the padded crop
    full_mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.drawContours(full_mask, [largest], -1, 255, thickness=cv2.FILLED)
    crop_mask = full_mask[cy0:cy1, cx0:cx1].copy()

    # Oriented bounding box for rotation-invariant physical dimensions
    (_, _), (rw_rot, rh_rot), _ = cv2.minAreaRect(largest)
    px_w = max(float(rw_rot), 1.0)
    px_h = max(float(rh_rot), 1.0)
    long_px = max(px_w, px_h)
    short_px = min(px_w, px_h)

    px_per_mm = max(config.px_per_mm, 0.1)
    width_mm = short_px / px_per_mm
    height_mm = long_px / px_per_mm
    area_mm2 = area_px / (px_per_mm * px_per_mm)

    hull = cv2.convexHull(largest)
    hull_area = max(float(cv2.contourArea(hull)), 1.0)
    solidity = min(1.0, area_px / hull_area)

    metrics = SizeMetrics(
        area_px=area_px,
        width_px=short_px,
        height_px=long_px,
        width_mm=width_mm,
        height_mm=height_mm,
        area_mm2=area_mm2,
        longest_mm=height_mm,
        aspect_ratio=long_px / short_px,
        solidity=solidity,
    )

    return CameraView(
        camera_name=config.name,
        role=config.role,
        crop_bgr=crop_bgr,
        mask=crop_mask,
        bbox_xywh=(int(x), int(y), int(w), int(h)),
        size_metrics=metrics,
        full_frame_bgr=roi_frame.copy(),
    )


def unmirror_image(image: np.ndarray, flip: str = "horizontal", rotate_deg: int = 0) -> np.ndarray:
    """Correct a mirror reflection so asymmetric bricks and printed text are properly oriented."""
    out = image
    flip_mode = flip.lower()
    if flip_mode == "horizontal":
        out = cv2.flip(out, 1)
    elif flip_mode == "vertical":
        out = cv2.flip(out, 0)
    elif flip_mode == "both":
        out = cv2.flip(out, -1)

    if rotate_deg == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rotate_deg == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rotate_deg == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return out


def extract_mirror_view(
    frame_bgr: np.ndarray,
    background_bgr: np.ndarray,
    mirror_cfg: MirrorViewConfig,
) -> CameraView | None:
    """Segment a mirror reflection ROI from the same full frame and un-mirror it."""
    temp_cam_cfg = CameraConfig(
        name=mirror_cfg.name,
        role="mirror",
        enabled=True,
        roi=mirror_cfg.roi,
        diff_threshold=mirror_cfg.diff_threshold,
        min_brick_area_px=mirror_cfg.min_brick_area_px,
        max_brick_area_px=mirror_cfg.max_brick_area_px,
        crop_padding_px=mirror_cfg.crop_padding_px,
        px_per_mm=mirror_cfg.px_per_mm,
    )
    view = segment_brick(frame_bgr, background_bgr, temp_cam_cfg)
    if view is None:
        return None

    view.crop_bgr = unmirror_image(view.crop_bgr, flip=mirror_cfg.flip, rotate_deg=mirror_cfg.rotate_deg)
    view.mask = unmirror_image(view.mask, flip=mirror_cfg.flip, rotate_deg=mirror_cfg.rotate_deg)
    if view.full_frame_bgr is not None:
        view.full_frame_bgr = unmirror_image(
            view.full_frame_bgr, flip=mirror_cfg.flip, rotate_deg=mirror_cfg.rotate_deg
        )
    return view


class BrickSegmenter:
    """Stateful background + stability tracker for a single scan camera."""

    def __init__(self, config: CameraConfig, stream: FrameSource) -> None:
        self.config = config
        self.stream = stream
        self.background_bgr: np.ndarray | None = None
        self._prev_roi_gray: np.ndarray | None = None
        self._stable_count: int = 0

    def capture_background(self, num_frames: int = 12) -> np.ndarray:
        """Average several empty-conveyor frames to build a noise-free reference background."""
        frames = [self.stream.read_frame().astype(np.float32) for _ in range(max(1, num_frames))]
        self.background_bgr = np.mean(frames, axis=0).astype(np.uint8)
        self._prev_roi_gray = None
        self._stable_count = 0
        logger.info("Captured background reference for camera '%s' (%d frames)",
                    self.config.name, len(frames))
        return self.background_bgr

    def reset_stability(self) -> None:
        self._prev_roi_gray = None
        self._stable_count = 0

    def check_stable_view(self) -> tuple[CameraView | None, np.ndarray, bool]:
        """Read one frame and return (view_if_stable, raw_frame, brick_present)."""
        frame = self.stream.read_frame()
        if self.background_bgr is None:
            self.background_bgr = frame.copy()
            return None, frame, False

        view = segment_brick(frame, self.background_bgr, self.config)
        if view is None:
            self._prev_roi_gray = None
            self._stable_count = 0
            return None, frame, False

        roi_gray = cv2.cvtColor(crop_roi(frame, self.config.roi), cv2.COLOR_BGR2GRAY)
        if self._prev_roi_gray is not None and self._prev_roi_gray.shape == roi_gray.shape:
            motion = float(np.mean(cv2.absdiff(roi_gray, self._prev_roi_gray)))
            if motion <= self.config.motion_epsilon:
                self._stable_count += 1
            else:
                self._stable_count = 0
        else:
            self._stable_count = 1
        self._prev_roi_gray = roi_gray

        if self._stable_count >= self.config.stable_frames:
            return view, frame, True
        return None, frame, True

    def capture_instant_view(self) -> tuple[CameraView | None, np.ndarray]:
        """Grab one immediate segmented view (used for secondary angle cameras)."""
        frame = self.stream.read_frame()
        if self.background_bgr is None:
            return None, frame
        return segment_brick(frame, self.background_bgr, self.config), frame


class ChuteMonitorCamera:
    """Optional live camera watching the rotating chute and verifying brick drops."""

    def __init__(self, config: ChuteCameraConfig, stream: FrameSource) -> None:
        self.config = config
        self.stream = stream
        self._pre_drop_frame: np.ndarray | None = None

    def open(self) -> None:
        self.stream.open()

    def close(self) -> None:
        self.stream.close()

    def read_frame(self) -> np.ndarray:
        return self.stream.read_frame()

    def mark_pre_drop(self) -> np.ndarray:
        """Record reference frame right before dispensing a brick into the chute."""
        frame = self.read_frame()
        self._pre_drop_frame = frame.copy()
        return frame

    def observe_post_drop(self, samples: int = 4, delay_s: float = 0.05) -> ChuteObservation:
        """Sample frames after dispense and compute chute motion to verify drop occurred."""
        pre = self._pre_drop_frame
        peak_motion = 0.0
        best_post: np.ndarray | None = None

        for idx in range(max(1, samples)):
            frame = self.read_frame()
            if pre is not None:
                pre_roi = crop_roi(pre, self.config.roi)
                cur_roi = crop_roi(frame, self.config.roi)
                if pre_roi.shape == cur_roi.shape:
                    delta = float(np.mean(cv2.absdiff(pre_roi, cur_roi)))
                    if delta >= peak_motion:
                        peak_motion = delta
                        best_post = frame.copy()
            else:
                best_post = frame.copy()
            if idx + 1 < samples and delay_s > 0:
                time.sleep(delay_s)

        confirmed: bool | None = None
        if self.config.verify_drop_motion and pre is not None:
            confirmed = peak_motion >= self.config.drop_motion_threshold

        return ChuteObservation(
            camera_name=self.config.name,
            timestamp=datetime.now(timezone.utc),
            pre_drop_bgr=pre,
            post_drop_bgr=best_post,
            motion_score=peak_motion,
            drop_confirmed=confirmed,
        )


class MultiCameraRig:
    """Manages 1+ brick scan cameras (primary + extra angles) and optional chute monitor."""

    def __init__(
        self,
        config: CamerasConfig,
        scan_streams: dict[str, FrameSource] | None = None,
        chute_stream: FrameSource | None = None,
    ) -> None:
        self.config = config
        self.segmenters: dict[str, BrickSegmenter] = {}
        self.primary_name = config.primary_scan_camera.name

        for cam_cfg in config.enabled_scan_cameras:
            stream = (
                scan_streams[cam_cfg.name]
                if scan_streams and cam_cfg.name in scan_streams
                else OpenCVCameraStream(
                    device_index=cam_cfg.device_index,
                    width=cam_cfg.width,
                    height=cam_cfg.height,
                    fps=cam_cfg.fps,
                    name=cam_cfg.name,
                )
            )
            self.segmenters[cam_cfg.name] = BrickSegmenter(cam_cfg, stream)

        self.chute_monitor: ChuteMonitorCamera | None = None
        if config.chute_camera.enabled:
            c_cfg = config.chute_camera
            c_stream = (
                chute_stream
                if chute_stream is not None
                else OpenCVCameraStream(
                    device_index=c_cfg.device_index,
                    width=c_cfg.width,
                    height=c_cfg.height,
                    fps=c_cfg.fps,
                    name=c_cfg.name,
                )
            )
            self.chute_monitor = ChuteMonitorCamera(c_cfg, c_stream)

        self._latest_frames: dict[str, np.ndarray] = {}

    def open(self) -> None:
        for seg in self.segmenters.values():
            seg.stream.open()
        if self.chute_monitor is not None:
            self.chute_monitor.open()

    def close(self) -> None:
        for seg in self.segmenters.values():
            seg.stream.close()
        if self.chute_monitor is not None:
            self.chute_monitor.close()

    def capture_backgrounds(self, num_frames: int = 12) -> None:
        for seg in self.segmenters.values():
            seg.capture_background(num_frames=num_frames)

    def reset_stability(self) -> None:
        for seg in self.segmenters.values():
            seg.reset_stability()

    def poll_brick_capture(self) -> tuple[BrickCapture | None, dict[str, np.ndarray], bool]:
        """Poll primary scan camera; when stable, synchronously grab all secondary angles."""
        primary_seg = self.segmenters[self.primary_name]
        primary_view, primary_frame, brick_present = primary_seg.check_stable_view()
        self._latest_frames[self.primary_name] = primary_frame

        # Refresh live frames from chute monitor and secondary cameras for dashboard display
        if self.chute_monitor is not None:
            self._latest_frames[self.chute_monitor.config.name] = self.chute_monitor.read_frame()

        if primary_view is None:
            return None, dict(self._latest_frames), brick_present

        extra_views: dict[str, CameraView] = {}
        side_thickness_mm: float | None = None

        # 1) Extract any enabled mirror reflections from the primary camera's own frame
        if primary_seg.background_bgr is not None:
            for m_cfg in primary_seg.config.enabled_mirror_views:
                m_view = extract_mirror_view(primary_frame, primary_seg.background_bgr, m_cfg)
                if m_view is not None:
                    extra_views[m_cfg.name] = m_view
                    self._latest_frames[m_cfg.name] = m_view.crop_bgr
                    if m_cfg.is_side_profile and side_thickness_mm is None:
                        _, _, _, bh = m_view.bbox_xywh
                        side_thickness_mm = bh / max(m_cfg.px_per_mm, 0.1)

        # 2) Grab views (and any mirror reflections) from additional physical scan cameras
        for name, seg in self.segmenters.items():
            if name == self.primary_name:
                continue
            view, frame = seg.capture_instant_view()
            self._latest_frames[name] = frame
            if view is not None:
                extra_views[name] = view
                if "side" in name.lower() and side_thickness_mm is None:
                    _, _, _, bh = view.bbox_xywh
                    side_thickness_mm = bh / max(seg.config.px_per_mm, 0.1)
            if seg.background_bgr is not None:
                for m_cfg in seg.config.enabled_mirror_views:
                    m_view = extract_mirror_view(frame, seg.background_bgr, m_cfg)
                    if m_view is not None:
                        extra_views[m_cfg.name] = m_view
                        self._latest_frames[m_cfg.name] = m_view.crop_bgr
                        if m_cfg.is_side_profile and side_thickness_mm is None:
                            _, _, _, bh = m_view.bbox_xywh
                            side_thickness_mm = bh / max(m_cfg.px_per_mm, 0.1)

        if side_thickness_mm is not None:
            primary_view.size_metrics.thickness_mm = side_thickness_mm

        capture_id, ts = BrickCapture.now_id()
        capture = BrickCapture(
            capture_id=capture_id,
            timestamp=ts,
            crop_bgr=primary_view.crop_bgr,
            mask=primary_view.mask,
            bbox_xywh=primary_view.bbox_xywh,
            size_metrics=primary_view.size_metrics,
            full_frame_bgr=primary_view.full_frame_bgr,
            camera_name=self.primary_name,
            extra_views=extra_views,
        )
        return capture, dict(self._latest_frames), True

    def mark_chute_pre_drop(self) -> None:
        if self.chute_monitor is not None:
            frame = self.chute_monitor.mark_pre_drop()
            self._latest_frames[self.chute_monitor.config.name] = frame

    def observe_chute_post_drop(self) -> ChuteObservation | None:
        if self.chute_monitor is None:
            return None
        obs = self.chute_monitor.observe_post_drop()
        if obs.post_drop_bgr is not None:
            self._latest_frames[self.chute_monitor.config.name] = obs.post_drop_bgr
        return obs

    def __enter__(self) -> MultiCameraRig:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class _SyntheticBrickStream:
    """Generates clean synthetic conveyor + LEGO brick frames for offline dry-runs."""

    def __init__(self, width: int = 640, height: int = 480, angle: str = "top") -> None:
        self.width = width
        self.height = height
        self.angle = angle
        self._bg_mode = True
        self._brick_index = 0
        # Cycle through diverse synthetic bricks: (BGR color, w, h, label)
        self._bricks = [
            ((28, 40, 196), 140, 70, "red_2x4_brick"),
            ((191, 85, 0), 75, 75, "blue_2x2_brick"),
            ((55, 205, 242), 210, 40, "yellow_technic_beam"),
            ((65, 120, 35), 95, 55, "green_plate"),
            ((169, 165, 160), 120, 120, "gray_large_plate"),
        ]

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def set_background_mode(self, empty: bool) -> None:
        self._bg_mode = empty

    def next_brick(self) -> None:
        self._brick_index = (self._brick_index + 1) % len(self._bricks)

    def read_frame(self) -> np.ndarray:
        # Uniform dark matte belt background
        frame = np.full((self.height, self.width, 3), (45, 45, 48), dtype=np.uint8)
        if self._bg_mode:
            return frame

        bgr, bw, bh, _ = self._bricks[self._brick_index]
        if self.angle == "side":
            bh = max(24, bh // 2)
        cx, cy = self.width // 2, self.height // 2
        x0, y0 = cx - bw // 2, cy - bh // 2
        x1, y1 = cx + bw // 2, cy + bh // 2
        cv2.rectangle(frame, (x0, y0), (x1, y1), bgr, thickness=-1)
        # Add subtle specular stud highlight to exercise glare masking
        cv2.circle(frame, (cx - bw // 4, cy), 8, (250, 250, 250), thickness=-1)
        return frame


class MockCameraRig(MultiCameraRig):
    """MultiCameraRig wired to synthetic brick streams so the entire app runs without webcams."""

    def __init__(self, config: CamerasConfig) -> None:
        self._synthetic_streams: dict[str, _SyntheticBrickStream] = {}
        for cam_cfg in config.enabled_scan_cameras:
            # Override ROI to full synthetic frame
            cam_cfg.roi = None
            cam_cfg.stable_frames = 2
            self._synthetic_streams[cam_cfg.name] = _SyntheticBrickStream(
                width=640, height=480, angle="side" if "side" in cam_cfg.name.lower() else "top"
            )

        chute_stream = (
            _SyntheticBrickStream(width=640, height=480, angle="chute")
            if config.chute_camera.enabled
            else None
        )
        super().__init__(config, scan_streams=self._synthetic_streams, chute_stream=chute_stream)

    def capture_backgrounds(self, num_frames: int = 3) -> None:
        for s in self._synthetic_streams.values():
            s.set_background_mode(True)
        super().capture_backgrounds(num_frames=num_frames)
        for s in self._synthetic_streams.values():
            s.set_background_mode(False)

    def advance_synthetic_brick(self) -> None:
        for s in self._synthetic_streams.values():
            s.next_brick()


def create_camera_rig(config: CamerasConfig, force_mock: bool = False) -> MultiCameraRig:
    """Create either a live USB webcam MultiCameraRig or an offline MockCameraRig."""
    if force_mock:
        return MockCameraRig(config)
    return MultiCameraRig(config)


def build_dashboard_frame(
    frames: dict[str, np.ndarray],
    status_lines: list[str] | None = None,
    tile_size: tuple[int, int] = (480, 320),
) -> np.ndarray:
    """Compose all active scan cameras + chute monitor camera into one live preview grid."""
    tw, th = tile_size
    if not frames:
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        cv2.putText(canvas, "No camera frames", (20, th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        return canvas

    tiles: list[np.ndarray] = []
    for name, frame in frames.items():
        tile = cv2.resize(frame, (tw, th))
        cv2.rectangle(tile, (0, 0), (tw, 28), (20, 20, 20), thickness=-1)
        cv2.putText(tile, f"CAM: {name}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 160), 2)
        tiles.append(tile)

    cols = 1 if len(tiles) == 1 else 2
    rows = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))

    row_imgs = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
    grid = np.vstack(row_imgs)

    if status_lines:
        bar_h = 26 * len(status_lines) + 12
        bar = np.full((bar_h, grid.shape[1], 3), (25, 25, 30), dtype=np.uint8)
        for i, text in enumerate(status_lines):
            cv2.putText(bar, text, (12, 22 + i * 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
        grid = np.vstack([grid, bar])

    return grid
