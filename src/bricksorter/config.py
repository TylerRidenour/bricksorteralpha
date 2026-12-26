"""YAML configuration dataclasses and loaders for bricksorteralpha."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class BinConfig:
    bin_id: str
    angle_deg: float
    label: str


@dataclass
class ConnectionConfig:
    nxt_host: str | None = None
    ev3_protocol: str = "USB"
    ev3_host: str | None = None


@dataclass
class ConveyorConfig:
    port: str = "A"
    power: int = 45
    feed_degrees: int = 160
    drop_degrees: int = 220
    settle_seconds: float = 0.35
    invert: bool = False


@dataclass
class ChuteConfig:
    port: str = "B"
    power: int = 40
    invert: bool = False
    home_sensor_port: int | None = 1
    home_power: int = -25
    home_timeout_s: float = 6.0
    home_backoff_deg: int = 15
    home_on_startup: bool = True
    rehome_every_n_bricks: int = 25
    settle_seconds: float = 0.25
    bins: dict[str, BinConfig] = field(default_factory=dict)


@dataclass
class SensorConfig:
    brick_trigger_port: int | None = None
    brick_trigger_type: str = "light"
    brick_trigger_threshold: float = 35.0


@dataclass
class MirrorViewConfig:
    """Configuration for a mirror reflection ROI captured inside a single webcam frame."""

    name: str = "mirror_side_left"
    enabled: bool = False
    roi: tuple[int, int, int, int] = (40, 120, 190, 480)
    flip: str = "horizontal"  # "horizontal" | "vertical" | "both" | "none"
    rotate_deg: int = 0       # 0 | 90 | 180 | 270
    is_side_profile: bool = True
    diff_threshold: int = 28
    min_brick_area_px: int = 500
    max_brick_area_px: int = 150000
    crop_padding_px: int = 16
    px_per_mm: float = 10.0


@dataclass
class CameraConfig:
    """Configuration for one brick-scanning camera angle (with optional mirror sub-views)."""

    name: str = "top"
    role: str = "primary"  # "primary" | "angle"
    enabled: bool = True
    device_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    roi: tuple[int, int, int, int] | None = (240, 120, 800, 480)
    diff_threshold: int = 28
    min_brick_area_px: int = 1200
    max_brick_area_px: int = 220000
    crop_padding_px: int = 24
    stable_frames: int = 3
    motion_epsilon: float = 4.0
    px_per_mm: float = 10.0
    mirror_views: list[MirrorViewConfig] = field(default_factory=list)

    @property
    def enabled_mirror_views(self) -> list[MirrorViewConfig]:
        return [m for m in self.mirror_views if m.enabled]


@dataclass
class ChuteCameraConfig:
    """Configuration for the optional live chute-monitoring / drop-verification camera."""

    name: str = "chute_monitor"
    enabled: bool = False
    device_index: int = 2
    width: int = 1280
    height: int = 720
    fps: int = 30
    roi: tuple[int, int, int, int] | None = None
    save_drop_snapshots: bool = True
    verify_drop_motion: bool = True
    drop_motion_threshold: float = 12.0


@dataclass
class CamerasConfig:
    """Multi-camera rig configuration: 1+ scan cameras plus optional chute monitor."""

    scan_cameras: list[CameraConfig] = field(default_factory=lambda: [CameraConfig()])
    chute_camera: ChuteCameraConfig = field(default_factory=ChuteCameraConfig)

    @property
    def enabled_scan_cameras(self) -> list[CameraConfig]:
        return [c for c in self.scan_cameras if c.enabled]

    @property
    def primary_scan_camera(self) -> CameraConfig:
        enabled = self.enabled_scan_cameras
        for cam in enabled:
            if cam.role == "primary":
                return cam
        if enabled:
            return enabled[0]
        return self.scan_cameras[0]


@dataclass
class HardwareConfig:
    backend: str = "ev3"
    connection: ConnectionConfig = field(default_factory=ConnectionConfig)
    conveyor: ConveyorConfig = field(default_factory=ConveyorConfig)
    chute: ChuteConfig = field(default_factory=ChuteConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    cameras: CamerasConfig = field(default_factory=CamerasConfig)

    @property
    def camera(self) -> CameraConfig:
        """Convenience alias returning the primary scan camera configuration."""
        return self.cameras.primary_scan_camera


@dataclass
class ColorSwatch:
    name: str
    family: str
    lab: tuple[float, float, float]
    rgb: tuple[int, int, int]


@dataclass
class ColorConfig:
    max_delta_e: float = 48.0
    glare_v_threshold: int = 242
    glare_s_threshold: int = 35
    swatches: dict[str, ColorSwatch] = field(default_factory=dict)


@dataclass
class CombinedRule:
    name: str
    bin_id: str
    colors: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)
    sizes: list[str] = field(default_factory=list)


@dataclass
class CategoryRule:
    match: str
    bin_id: str


@dataclass
class TypeModeConfig:
    backend: str = "open_clip"
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    onnx_model_path: str = "models/lego_type_classifier.onnx"
    onnx_labels_path: str = "models/lego_type_labels.json"
    min_confidence: float = 0.30
    bin_map: dict[str, str] = field(default_factory=dict)


@dataclass
class ColorModeConfig:
    use_family: bool = True
    bin_map: dict[str, str] = field(default_factory=dict)


@dataclass
class SizeModeConfig:
    small_max_mm: float = 20.0
    medium_max_mm: float = 40.0
    bin_map: dict[str, str] = field(default_factory=dict)


@dataclass
class BrickognizeModeConfig:
    endpoint: str = "https://api.brickognize.com/predict/parts/"
    timeout_seconds: float = 10.0
    min_request_interval_s: float = 0.5
    max_retries: int = 3
    min_confidence: float = 0.65
    retry_secondary_angle_on_low_confidence: bool = False
    part_id_map: dict[str, str] = field(default_factory=dict)
    category_rules: list[CategoryRule] = field(default_factory=list)


@dataclass
class HybridModeConfig:
    escalate_types: list[str] = field(default_factory=lambda: ["technic", "minifig", "other"])
    escalate_below_confidence: float = 0.45
    local_fallback_mode: str = "type"


@dataclass
class DatasetConfig:
    enabled: bool = True
    root_dir: str = "data"
    save_images: bool = True
    jpeg_quality: int = 92


@dataclass
class SortRulesConfig:
    default_bin: str = "bin_1"
    unknown_bin: str = "bin_1"
    color_mode: ColorModeConfig = field(default_factory=ColorModeConfig)
    type_mode: TypeModeConfig = field(default_factory=TypeModeConfig)
    size_mode: SizeModeConfig = field(default_factory=SizeModeConfig)
    local_combined_rules: list[CombinedRule] = field(default_factory=list)
    brickognize_mode: BrickognizeModeConfig = field(default_factory=BrickognizeModeConfig)
    hybrid_mode: HybridModeConfig = field(default_factory=HybridModeConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)


@dataclass
class AppConfig:
    hardware: HardwareConfig
    colors: ColorConfig
    sort_rules: SortRulesConfig


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def _parse_roi(roi_raw: Any, label: str) -> tuple[int, int, int, int] | None:
    if roi_raw is None:
        return None
    roi = tuple(int(v) for v in roi_raw)
    if len(roi) != 4:
        raise ValueError(f"{label} must have 4 ints [x, y, w, h], got {roi_raw}")
    return roi


def _parse_mirror_view(m_raw: dict[str, Any], default_name: str) -> MirrorViewConfig:
    roi = _parse_roi(m_raw.get("roi"), f"mirror_view({default_name}).roi")
    if roi is None:
        raise ValueError(f"mirror_view '{default_name}' must specify roi [x, y, w, h].")
    rotate_deg = int(m_raw.get("rotate_deg", 0))
    if rotate_deg not in (0, 90, 180, 270):
        raise ValueError(f"mirror_view '{default_name}' rotate_deg must be 0, 90, 180, or 270.")
    flip = str(m_raw.get("flip", "horizontal")).lower()
    if flip not in ("horizontal", "vertical", "both", "none"):
        raise ValueError(f"mirror_view '{default_name}' flip must be horizontal, vertical, both, or none.")
    return MirrorViewConfig(
        name=str(m_raw.get("name", default_name)),
        enabled=bool(m_raw.get("enabled", False)),
        roi=roi,
        flip=flip,
        rotate_deg=rotate_deg,
        is_side_profile=bool(m_raw.get("is_side_profile", True)),
        diff_threshold=int(m_raw.get("diff_threshold", 28)),
        min_brick_area_px=int(m_raw.get("min_brick_area_px", 500)),
        max_brick_area_px=int(m_raw.get("max_brick_area_px", 150000)),
        crop_padding_px=int(m_raw.get("crop_padding_px", 16)),
        px_per_mm=float(m_raw.get("px_per_mm", 10.0)),
    )


def _parse_scan_camera(cam_raw: dict[str, Any], default_name: str = "top") -> CameraConfig:
    mirrors = [
        _parse_mirror_view(m_entry, default_name=f"{default_name}_mirror_{idx}")
        for idx, m_entry in enumerate(cam_raw.get("mirror_views", []) or [])
    ]
    return CameraConfig(
        name=str(cam_raw.get("name", default_name)),
        role=str(cam_raw.get("role", "primary")).lower(),
        enabled=bool(cam_raw.get("enabled", True)),
        device_index=int(cam_raw.get("device_index", 0)),
        width=int(cam_raw.get("width", 1280)),
        height=int(cam_raw.get("height", 720)),
        fps=int(cam_raw.get("fps", 30)),
        roi=_parse_roi(cam_raw.get("roi"), f"camera({default_name}).roi"),
        diff_threshold=int(cam_raw.get("diff_threshold", 28)),
        min_brick_area_px=int(cam_raw.get("min_brick_area_px", 1200)),
        max_brick_area_px=int(cam_raw.get("max_brick_area_px", 220000)),
        crop_padding_px=int(cam_raw.get("crop_padding_px", 24)),
        stable_frames=int(cam_raw.get("stable_frames", 3)),
        motion_epsilon=float(cam_raw.get("motion_epsilon", 4.0)),
        px_per_mm=float(cam_raw.get("px_per_mm", 10.0)),
        mirror_views=mirrors,
    )


def load_hardware_config(path: Path) -> HardwareConfig:
    raw = _load_yaml(path)
    conn_raw = raw.get("connection", {}) or {}
    conv_raw = raw.get("conveyor", {}) or {}
    chute_raw = raw.get("chute", {}) or {}
    sens_raw = raw.get("sensors", {}) or {}

    bins: dict[str, BinConfig] = {}
    for bin_id, bdata in (chute_raw.get("bins", {}) or {}).items():
        bins[str(bin_id)] = BinConfig(
            bin_id=str(bin_id),
            angle_deg=float(bdata["angle_deg"]),
            label=str(bdata.get("label", bin_id)),
        )

    # Support both new `cameras:` block and legacy single `camera:` block
    cams_raw = raw.get("cameras")
    if isinstance(cams_raw, dict):
        scan_list_raw = cams_raw.get("scan_cameras") or []
        scan_cameras = [
            _parse_scan_camera(entry, default_name=f"cam_{idx}")
            for idx, entry in enumerate(scan_list_raw)
        ] or [CameraConfig()]

        chute_cam_raw = cams_raw.get("chute_camera") or {}
        chute_camera = ChuteCameraConfig(
            name=str(chute_cam_raw.get("name", "chute_monitor")),
            enabled=bool(chute_cam_raw.get("enabled", False)),
            device_index=int(chute_cam_raw.get("device_index", 2)),
            width=int(chute_cam_raw.get("width", 1280)),
            height=int(chute_cam_raw.get("height", 720)),
            fps=int(chute_cam_raw.get("fps", 30)),
            roi=_parse_roi(chute_cam_raw.get("roi"), "chute_camera.roi"),
            save_drop_snapshots=bool(chute_cam_raw.get("save_drop_snapshots", True)),
            verify_drop_motion=bool(chute_cam_raw.get("verify_drop_motion", True)),
            drop_motion_threshold=float(chute_cam_raw.get("drop_motion_threshold", 12.0)),
        )
        cameras_cfg = CamerasConfig(scan_cameras=scan_cameras, chute_camera=chute_camera)
    else:
        single_cam = _parse_scan_camera(raw.get("camera", {}) or {}, default_name="top")
        cameras_cfg = CamerasConfig(scan_cameras=[single_cam], chute_camera=ChuteCameraConfig())

    return HardwareConfig(
        backend=str(raw.get("backend", "ev3")).lower(),
        connection=ConnectionConfig(
            nxt_host=conn_raw.get("nxt_host"),
            ev3_protocol=str(conn_raw.get("ev3_protocol", "USB")).upper(),
            ev3_host=conn_raw.get("ev3_host"),
        ),
        conveyor=ConveyorConfig(
            port=str(conv_raw.get("port", "A")).upper(),
            power=int(conv_raw.get("power", 45)),
            feed_degrees=int(conv_raw.get("feed_degrees", 160)),
            drop_degrees=int(conv_raw.get("drop_degrees", 220)),
            settle_seconds=float(conv_raw.get("settle_seconds", 0.35)),
            invert=bool(conv_raw.get("invert", False)),
        ),
        chute=ChuteConfig(
            port=str(chute_raw.get("port", "B")).upper(),
            power=int(chute_raw.get("power", 40)),
            invert=bool(chute_raw.get("invert", False)),
            home_sensor_port=(
                int(chute_raw["home_sensor_port"])
                if chute_raw.get("home_sensor_port") is not None
                else None
            ),
            home_power=int(chute_raw.get("home_power", -25)),
            home_timeout_s=float(chute_raw.get("home_timeout_s", 6.0)),
            home_backoff_deg=int(chute_raw.get("home_backoff_deg", 15)),
            home_on_startup=bool(chute_raw.get("home_on_startup", True)),
            rehome_every_n_bricks=int(chute_raw.get("rehome_every_n_bricks", 25)),
            settle_seconds=float(chute_raw.get("settle_seconds", 0.25)),
            bins=bins,
        ),
        sensors=SensorConfig(
            brick_trigger_port=(
                int(sens_raw["brick_trigger_port"])
                if sens_raw.get("brick_trigger_port") is not None
                else None
            ),
            brick_trigger_type=str(sens_raw.get("brick_trigger_type", "light")).lower(),
            brick_trigger_threshold=float(sens_raw.get("brick_trigger_threshold", 35.0)),
        ),
        cameras=cameras_cfg,
    )


def load_color_config(path: Path) -> ColorConfig:
    raw = _load_yaml(path)
    swatches: dict[str, ColorSwatch] = {}
    for name, sdata in (raw.get("colors", {}) or {}).items():
        lab_vals = sdata["lab"]
        rgb_vals = sdata.get("rgb", [128, 128, 128])
        swatches[str(name)] = ColorSwatch(
            name=str(name),
            family=str(sdata.get("family", name)),
            lab=(float(lab_vals[0]), float(lab_vals[1]), float(lab_vals[2])),
            rgb=(int(rgb_vals[0]), int(rgb_vals[1]), int(rgb_vals[2])),
        )
    return ColorConfig(
        max_delta_e=float(raw.get("max_delta_e", 48.0)),
        glare_v_threshold=int(raw.get("glare_v_threshold", 242)),
        glare_s_threshold=int(raw.get("glare_s_threshold", 35)),
        swatches=swatches,
    )


def load_sort_rules_config(path: Path) -> SortRulesConfig:
    raw = _load_yaml(path)
    cm_raw = raw.get("color_mode", {}) or {}
    tm_raw = raw.get("type_mode", {}) or {}
    sm_raw = raw.get("size_mode", {}) or {}
    lc_raw = raw.get("local_combined_mode", {}) or {}
    bm_raw = raw.get("brickognize_mode", {}) or {}
    hm_raw = raw.get("hybrid_mode", {}) or {}
    ds_raw = raw.get("dataset", {}) or {}

    combined_rules = [
        CombinedRule(
            name=str(r.get("name", "rule")),
            bin_id=str(r["bin"]),
            colors=[str(c).lower() for c in r.get("colors", [])],
            types=[str(t).lower() for t in r.get("types", [])],
            sizes=[str(s).lower() for s in r.get("sizes", [])],
        )
        for r in (lc_raw.get("rules", []) or [])
    ]

    cat_rules = [
        CategoryRule(match=str(r["match"]), bin_id=str(r["bin"]))
        for r in (bm_raw.get("category_rules", []) or [])
    ]

    return SortRulesConfig(
        default_bin=str(raw.get("default_bin", "bin_1")),
        unknown_bin=str(raw.get("unknown_bin", "bin_1")),
        color_mode=ColorModeConfig(
            use_family=bool(cm_raw.get("use_family", True)),
            bin_map={str(k).lower(): str(v) for k, v in (cm_raw.get("bin_map", {}) or {}).items()},
        ),
        type_mode=TypeModeConfig(
            backend=str(tm_raw.get("backend", "open_clip")).lower(),
            clip_model=str(tm_raw.get("clip_model", "ViT-B-32")),
            clip_pretrained=str(tm_raw.get("clip_pretrained", "laion2b_s34b_b79k")),
            onnx_model_path=str(tm_raw.get("onnx_model_path", "models/lego_type_classifier.onnx")),
            onnx_labels_path=str(tm_raw.get("onnx_labels_path", "models/lego_type_labels.json")),
            min_confidence=float(tm_raw.get("min_confidence", 0.30)),
            bin_map={str(k).lower(): str(v) for k, v in (tm_raw.get("bin_map", {}) or {}).items()},
        ),
        size_mode=SizeModeConfig(
            small_max_mm=float(sm_raw.get("small_max_mm", 20.0)),
            medium_max_mm=float(sm_raw.get("medium_max_mm", 40.0)),
            bin_map={str(k).lower(): str(v) for k, v in (sm_raw.get("bin_map", {}) or {}).items()},
        ),
        local_combined_rules=combined_rules,
        brickognize_mode=BrickognizeModeConfig(
            endpoint=str(bm_raw.get("endpoint", "https://api.brickognize.com/predict/parts/")),
            timeout_seconds=float(bm_raw.get("timeout_seconds", 10.0)),
            min_request_interval_s=float(bm_raw.get("min_request_interval_s", 0.5)),
            max_retries=int(bm_raw.get("max_retries", 3)),
            min_confidence=float(bm_raw.get("min_confidence", 0.65)),
            retry_secondary_angle_on_low_confidence=bool(
                bm_raw.get("retry_secondary_angle_on_low_confidence", False)
            ),
            part_id_map={str(k): str(v) for k, v in (bm_raw.get("part_id_map", {}) or {}).items()},
            category_rules=cat_rules,
        ),
        hybrid_mode=HybridModeConfig(
            escalate_types=[str(t).lower() for t in hm_raw.get("escalate_types", ["technic", "minifig", "other"])],
            escalate_below_confidence=float(hm_raw.get("escalate_below_confidence", 0.45)),
            local_fallback_mode=str(hm_raw.get("local_fallback_mode", "type")).lower(),
        ),
        dataset=DatasetConfig(
            enabled=bool(ds_raw.get("enabled", True)),
            root_dir=str(ds_raw.get("root_dir", "data")),
            save_images=bool(ds_raw.get("save_images", True)),
            jpeg_quality=int(ds_raw.get("jpeg_quality", 92)),
        ),
    )


def load_app_config(config_dir: Path | str = "config") -> AppConfig:
    base = Path(config_dir)
    return AppConfig(
        hardware=load_hardware_config(base / "hardware.yaml"),
        colors=load_color_config(base / "colors.yaml"),
        sort_rules=load_sort_rules_config(base / "sort_rules.yaml"),
    )


def save_chute_bins(hardware_path: Path, bins: dict[str, BinConfig]) -> None:
    """Update only chute.bins inside config/hardware.yaml after calibration."""
    raw = _load_yaml(hardware_path)
    chute = raw.setdefault("chute", {})
    chute["bins"] = {
        bin_id: {"angle_deg": round(cfg.angle_deg, 1), "label": cfg.label}
        for bin_id, cfg in bins.items()
    }
    with hardware_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh, sort_keys=False)


def save_color_swatches(color_path: Path, swatches: dict[str, ColorSwatch]) -> None:
    """Update calibrated Lab/RGB swatches inside config/colors.yaml."""
    raw = _load_yaml(color_path)
    raw["colors"] = {
        name: {
            "family": swatch.family,
            "lab": [round(v, 1) for v in swatch.lab],
            "rgb": list(swatch.rgb),
        }
        for name, swatch in swatches.items()
    }
    with color_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh, sort_keys=False)
