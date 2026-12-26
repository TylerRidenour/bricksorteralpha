"""Typed data models shared across vision, classification, routing, and hardware."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np


@dataclass
class SizeMetrics:
    """Physical and pixel geometry extracted from a segmented brick contour."""

    area_px: float
    width_px: float
    height_px: float
    width_mm: float
    height_mm: float
    area_mm2: float
    longest_mm: float
    aspect_ratio: float
    solidity: float
    thickness_mm: float | None = None  # Populated when a side-angle camera is enabled
    size_bucket: str = "unknown"       # "small" | "medium" | "large"


@dataclass
class CameraView:
    """Single camera angle crop and segmentation mask for a brick."""

    camera_name: str
    role: str  # "primary" | "angle"
    crop_bgr: np.ndarray
    mask: np.ndarray
    bbox_xywh: tuple[int, int, int, int]
    size_metrics: SizeMetrics
    full_frame_bgr: np.ndarray | None = None


@dataclass
class BrickCapture:
    """One brick capture event containing primary view plus any extra camera angles."""

    capture_id: str
    timestamp: datetime
    crop_bgr: np.ndarray
    mask: np.ndarray
    bbox_xywh: tuple[int, int, int, int]
    size_metrics: SizeMetrics
    full_frame_bgr: np.ndarray | None = None
    camera_name: str = "top"
    extra_views: dict[str, CameraView] = field(default_factory=dict)

    def all_views(self) -> list[CameraView]:
        """Return primary view followed by all enabled secondary camera angle views."""
        primary = CameraView(
            camera_name=self.camera_name,
            role="primary",
            crop_bgr=self.crop_bgr,
            mask=self.mask,
            bbox_xywh=self.bbox_xywh,
            size_metrics=self.size_metrics,
            full_frame_bgr=self.full_frame_bgr,
        )
        return [primary, *self.extra_views.values()]

    @classmethod
    def now_id(cls, prefix: str = "brick") -> tuple[str, datetime]:
        now = datetime.now(timezone.utc)
        return f"{prefix}_{now.strftime('%Y%m%d_%H%M%S_%f')}", now


@dataclass
class ChuteObservation:
    """Verification snapshot and motion check captured by the chute monitor camera."""

    camera_name: str
    timestamp: datetime
    pre_drop_bgr: np.ndarray | None = None
    post_drop_bgr: np.ndarray | None = None
    motion_score: float = 0.0
    drop_confirmed: bool | None = None


@dataclass
class ColorPrediction:
    """Output from calibrated local CIELAB color matching."""

    color_name: str
    color_family: str
    delta_e: float
    confidence: float
    measured_lab: tuple[float, float, float]


@dataclass
class TypePrediction:
    """Output from local broad part-family classification."""

    part_type: str
    confidence: float
    backend: str  # "open_clip" | "onnx" | "geometry"
    scores: dict[str, float] = field(default_factory=dict)
    views_used: list[str] = field(default_factory=list)


@dataclass
class BrickognizeItem:
    """Single candidate part returned by the Brickognize API."""

    part_id: str
    name: str
    category: str
    score: float
    img_url: str = ""
    external_sites: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class BrickognizePrediction:
    """Aggregated response from a Brickognize API prediction call."""

    listing_id: str
    items: list[BrickognizeItem] = field(default_factory=list)
    latency_ms: float = 0.0
    camera_used: str = "top"
    raw_response: dict[str, Any] = field(default_factory=dict)

    @property
    def top_item(self) -> BrickognizeItem | None:
        return self.items[0] if self.items else None


@dataclass
class ClassificationResult:
    """Unified classification output from local models and/or Brickognize."""

    mode: str
    color: ColorPrediction | None = None
    part_type: TypePrediction | None = None
    size: SizeMetrics | None = None
    brickognize: BrickognizePrediction | None = None
    used_api: bool = False
    api_calls: int = 0
    escalated_reason: str | None = None


@dataclass
class SortDecision:
    """Final routing decision sent to the rotating chute controller."""

    bin_id: str
    reason: str
    classification: ClassificationResult
    chute_observation: ChuteObservation | None = None
