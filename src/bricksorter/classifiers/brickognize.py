"""Brickognize API client with rate limiting, retries, and multi-angle fallback."""

from __future__ import annotations

import logging
import time
from typing import Any

import cv2
import numpy as np
import requests

from bricksorter.config import BrickognizeModeConfig
from bricksorter.models import BrickCapture, BrickognizeItem, BrickognizePrediction

logger = logging.getLogger(__name__)


class BrickognizeClient:
    """HTTP client for https://api.brickognize.com/predict/parts/."""

    def __init__(
        self,
        config: BrickognizeModeConfig,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config
        self.session = session or requests.Session()
        self._last_request_ts: float = 0.0
        self.total_api_calls: int = 0

    def _throttle(self) -> None:
        if self.config.min_request_interval_s <= 0:
            return
        elapsed = time.monotonic() - self._last_request_ts
        remaining = self.config.min_request_interval_s - elapsed
        if remaining > 0:
            time.sleep(remaining)

    def _encode_jpeg(self, bgr: np.ndarray, quality: int = 92) -> bytes:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("Failed to encode brick crop as JPEG.")
        return buf.tobytes()

    def predict_image(self, crop_bgr: np.ndarray, camera_name: str = "top") -> BrickognizePrediction:
        """Upload a single cropped brick image to Brickognize and parse candidate part IDs."""
        jpeg_bytes = self._encode_jpeg(crop_bgr)
        last_error: Exception | None = None

        for attempt in range(1, max(1, self.config.max_retries) + 1):
            self._throttle()
            t0 = time.monotonic()
            try:
                self._last_request_ts = t0
                resp = self.session.post(
                    self.config.endpoint,
                    files={"query_image": ("brick.jpg", jpeg_bytes, "image/jpeg")},
                    headers={"accept": "application/json"},
                    timeout=self.config.timeout_seconds,
                )
                self.total_api_calls += 1

                if resp.status_code == 429 or resp.status_code >= 500:
                    retry_after = float(resp.headers.get("Retry-After", 0.5 * attempt))
                    logger.warning(
                        "Brickognize HTTP %d (attempt %d/%d); retrying in %.2fs",
                        resp.status_code, attempt, self.config.max_retries, retry_after,
                    )
                    if attempt < self.config.max_retries:
                        time.sleep(retry_after)
                        continue
                    resp.raise_for_status()

                resp.raise_for_status()
                latency_ms = (time.monotonic() - t0) * 1000.0
                payload: dict[str, Any] = resp.json()
                return self._parse_payload(payload, latency_ms=latency_ms, camera_name=camera_name)

            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                logger.warning("Brickognize request error (attempt %d/%d): %s",
                               attempt, self.config.max_retries, exc)
                if attempt < self.config.max_retries:
                    time.sleep(0.5 * attempt)

        raise RuntimeError(f"Brickognize API failed after {self.config.max_retries} attempts: {last_error}")

    def predict_capture(self, capture: BrickCapture) -> tuple[BrickognizePrediction, int]:
        """Identify a brick using the primary view, with optional secondary-angle retry."""
        calls = 1
        best = self.predict_image(capture.crop_bgr, camera_name=capture.camera_name)

        if (
            self.config.retry_secondary_angle_on_low_confidence
            and capture.extra_views
            and (best.top_item is None or best.top_item.score < self.config.min_confidence)
        ):
            for cam_name, view in capture.extra_views.items():
                alt = self.predict_image(view.crop_bgr, camera_name=cam_name)
                calls += 1
                best_score = best.top_item.score if best.top_item else 0.0
                alt_score = alt.top_item.score if alt.top_item else 0.0
                if alt_score > best_score:
                    best = alt
                if best.top_item and best.top_item.score >= self.config.min_confidence:
                    break

        return best, calls

    @staticmethod
    def _parse_payload(
        payload: dict[str, Any],
        latency_ms: float,
        camera_name: str,
    ) -> BrickognizePrediction:
        items = [
            BrickognizeItem(
                part_id=str(item.get("id", "")),
                name=str(item.get("name", "")),
                category=str(item.get("category", "")),
                score=float(item.get("score", 0.0)),
                img_url=str(item.get("img_url", "")),
                external_sites=list(item.get("external_sites", []) or []),
            )
            for item in (payload.get("items", []) or [])
        ]
        items.sort(key=lambda it: it.score, reverse=True)
        return BrickognizePrediction(
            listing_id=str(payload.get("listing_id", "")),
            items=items,
            latency_ms=latency_ms,
            camera_used=camera_name,
            raw_response=payload,
        )
