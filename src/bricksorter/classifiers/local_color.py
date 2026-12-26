"""Calibrated CIELAB local LEGO color classifier with specular glare filtering."""

from __future__ import annotations

import math

import cv2
import numpy as np

from bricksorter.config import ColorConfig
from bricksorter.models import BrickCapture, ColorPrediction


def extract_brick_lab(
    crop_bgr: np.ndarray,
    mask: np.ndarray,
    glare_v_threshold: int = 242,
    glare_s_threshold: int = 35,
) -> tuple[float, float, float]:
    """Compute robust median CIELAB color of a masked LEGO brick, ignoring stud glare."""
    fg = mask > 0
    if not np.any(fg):
        fg = np.ones(crop_bgr.shape[:2], dtype=bool)

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Exclude bright, washed-out specular reflections on glossy ABS plastic
    glare = (hsv[:, :, 2] >= glare_v_threshold) & (hsv[:, :, 1] <= glare_s_threshold)
    valid = fg & (~glare)

    # If the brick itself is pure white (many pixels look like glare), keep all foreground pixels
    if np.count_nonzero(valid) < max(20, int(0.15 * np.count_nonzero(fg))):
        valid = fg

    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    pixels = lab[valid]
    median = np.median(pixels, axis=0)
    return float(median[0]), float(median[1]), float(median[2])


class LocalColorClassifier:
    """Matches a brick's glare-filtered CIELAB color against calibrated LEGO swatches."""

    def __init__(self, config: ColorConfig) -> None:
        self.config = config

    def measure_capture_lab(self, capture: BrickCapture) -> tuple[float, float, float]:
        """Aggregate median Lab color across all enabled scan camera angles."""
        views = capture.all_views()
        labs = [
            extract_brick_lab(
                v.crop_bgr,
                v.mask,
                glare_v_threshold=self.config.glare_v_threshold,
                glare_s_threshold=self.config.glare_s_threshold,
            )
            for v in views
        ]
        arr = np.array(labs, dtype=np.float64)
        med = np.median(arr, axis=0)
        return float(med[0]), float(med[1]), float(med[2])

    def classify(self, capture: BrickCapture) -> ColorPrediction:
        measured = self.measure_capture_lab(capture)
        if not self.config.swatches:
            return ColorPrediction(
                color_name="unknown",
                color_family="unknown",
                delta_e=999.0,
                confidence=0.0,
                measured_lab=measured,
            )

        best_name = "unknown"
        best_family = "unknown"
        best_dist = float("inf")

        for swatch in self.config.swatches.values():
            dist = math.dist(measured, swatch.lab)
            if dist < best_dist:
                best_dist = dist
                best_name = swatch.name
                best_family = swatch.family

        if best_dist > self.config.max_delta_e:
            return ColorPrediction(
                color_name="unknown",
                color_family="unknown",
                delta_e=best_dist,
                confidence=0.0,
                measured_lab=measured,
            )

        confidence = max(0.0, min(1.0, 1.0 - (best_dist / max(self.config.max_delta_e, 1.0))))
        return ColorPrediction(
            color_name=best_name,
            color_family=best_family,
            delta_e=best_dist,
            confidence=confidence,
            measured_lab=measured,
        )
