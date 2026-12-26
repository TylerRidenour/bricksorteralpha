"""Local physical size classifier using calibrated contour dimensions."""

from __future__ import annotations

from dataclasses import replace

from bricksorter.config import SizeModeConfig
from bricksorter.models import BrickCapture, SizeMetrics


class LocalSizeClassifier:
    """Buckets a brick into small / medium / large using calibrated millimeter size."""

    def __init__(self, config: SizeModeConfig) -> None:
        self.config = config

    def classify(self, capture: BrickCapture) -> SizeMetrics:
        m = capture.size_metrics
        if m.longest_mm <= self.config.small_max_mm:
            bucket = "small"
        elif m.longest_mm <= self.config.medium_max_mm:
            bucket = "medium"
        else:
            bucket = "large"
        return replace(m, size_bucket=bucket)
