"""End-to-end LEGO sorting state machine coordinating conveyor, vision, classifiers, and chute."""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field

import cv2

from bricksorter.classifiers.hybrid import CompositeClassifier
from bricksorter.config import AppConfig
from bricksorter.dataset.logger import DatasetLogger
from bricksorter.hardware.base import MotionController
from bricksorter.models import SortDecision
from bricksorter.router import BrickRouter
from bricksorter.vision.camera import MockCameraRig, MultiCameraRig, build_dashboard_frame

logger = logging.getLogger(__name__)


@dataclass
class SessionStats:
    """Live throughput, bin distribution, and API savings counters."""

    bricks_sorted: int = 0
    api_calls: int = 0
    api_calls_saved: int = 0
    drop_warnings: int = 0
    bin_counts: Counter[str] = field(default_factory=Counter)
    started_at: float = field(default_factory=time.monotonic)

    @property
    def bricks_per_minute(self) -> float:
        elapsed_min = max((time.monotonic() - self.started_at) / 60.0, 1e-6)
        return self.bricks_sorted / elapsed_min


class SorterPipeline:
    """Main sorting loop: feed -> stabilize -> classify -> rotate chute -> dispense -> log."""

    def __init__(
        self,
        config: AppConfig,
        controller: MotionController,
        camera_rig: MultiCameraRig,
        classifier: CompositeClassifier,
        router: BrickRouter,
        dataset_logger: DatasetLogger | None = None,
    ) -> None:
        self.config = config
        self.controller = controller
        self.camera_rig = camera_rig
        self.classifier = classifier
        self.router = router
        self.dataset_logger = dataset_logger
        self.stats = SessionStats()

    def process_one_brick(
        self,
        mode: str,
        headless: bool = False,
        max_feed_attempts: int = 8,
    ) -> SortDecision | None:
        """Advance conveyor until a brick settles, classify it, rotate chute, and dispense."""
        capture = None
        frames = {}

        for _attempt in range(max_feed_attempts):
            # Poll several frames to check if a brick is already sitting stably in the scan zone
            for _ in range(self.config.hardware.camera.stable_frames + 2):
                capture, frames, brick_present = self.camera_rig.poll_brick_capture()
                if not headless and frames:
                    self._render_preview(frames, mode, state="SCANNING" if brick_present else "WAITING")
                if capture is not None:
                    break
                if not brick_present:
                    break

            if capture is not None:
                break

            # No settled brick yet: step the conveyor forward
            self.controller.advance_conveyor()
            if isinstance(self.camera_rig, MockCameraRig):
                self.camera_rig.advance_synthetic_brick()

        if capture is None:
            logger.info("No brick detected after %d conveyor steps.", max_feed_attempts)
            return None

        # Classify using local models and/or Brickognize API depending on mode
        cls_result = self.classifier.classify(capture, mode=mode)
        decision = self.router.route(cls_result)

        # Rotate chute to target bin before dispensing
        self.controller.move_chute_to_bin(decision.bin_id)

        # Capture pre-drop chute monitor snapshot (if enabled), dispense, then verify drop
        self.camera_rig.mark_chute_pre_drop()
        self.controller.dispense_brick()
        chute_obs = self.camera_rig.observe_chute_post_drop()
        decision.chute_observation = chute_obs
        if chute_obs is not None and chute_obs.drop_confirmed is False:
            self.stats.drop_warnings += 1
            logger.warning(
                "Chute camera did not detect drop motion (score=%.1f) for %s -> %s!",
                chute_obs.motion_score, capture.capture_id, decision.bin_id,
            )

        # Reset stability tracker so next brick starts fresh
        self.camera_rig.reset_stability()
        if isinstance(self.camera_rig, MockCameraRig):
            self.camera_rig.advance_synthetic_brick()

        # Update stats & persist dataset record
        self.stats.bricks_sorted += 1
        self.stats.bin_counts[decision.bin_id] += 1
        self.stats.api_calls += cls_result.api_calls
        if not cls_result.used_api:
            self.stats.api_calls_saved += 1

        if self.dataset_logger is not None:
            self.dataset_logger.log(capture, decision)

        logger.info(
            "Sorted #%d [%s] -> %s | %s | views=%d | api_calls=%d",
            self.stats.bricks_sorted,
            capture.capture_id,
            decision.bin_id,
            decision.reason,
            len(capture.all_views()),
            cls_result.api_calls,
        )

        # Periodic re-homing prevents cumulative Mindstorms gear backlash over long runs
        rehome_every = self.config.hardware.chute.rehome_every_n_bricks
        if rehome_every > 0 and (self.stats.bricks_sorted % rehome_every == 0):
            logger.info("Periodic re-homing chute after %d bricks...", self.stats.bricks_sorted)
            self.controller.home_chute()

        if not headless and frames:
            self._render_preview(frames, mode, state=f"SORTED -> {decision.bin_id}", last_reason=decision.reason)

        return decision

    def run(
        self,
        mode: str = "local_combined",
        max_bricks: int | None = None,
        headless: bool = False,
    ) -> SessionStats:
        """Run continuous sorting loop until `max_bricks` reached or user quits."""
        logger.info("Starting bricksorteralpha pipeline (mode=%s, backend=%s, bins=%s)",
                    mode, self.config.hardware.backend, list(self.config.hardware.chute.bins.keys()))

        paused = False
        with self.controller, self.camera_rig:
            if self.config.hardware.chute.home_on_startup:
                self.controller.home_chute()
            self.camera_rig.capture_backgrounds()

            try:
                while max_bricks is None or self.stats.bricks_sorted < max_bricks:
                    if not headless:
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q"):
                            logger.info("Quit requested via keyboard.")
                            break
                        if key == ord("p"):
                            paused = not paused
                            logger.info("Pipeline %s.", "PAUSED" if paused else "RESUMED")
                        if key == ord("b"):
                            logger.info("Recapturing empty conveyor background...")
                            self.camera_rig.capture_backgrounds()
                        if key == ord("h"):
                            logger.info("Manual chute re-home requested...")
                            self.controller.home_chute()

                    if paused:
                        time.sleep(0.05)
                        continue

                    decision = self.process_one_brick(mode=mode, headless=headless)
                    if decision is None and max_bricks is not None:
                        break
            except KeyboardInterrupt:
                logger.info("Interrupted by user (Ctrl+C); stopping motors safely.")
            finally:
                self.controller.emergency_stop()
                if not headless:
                    cv2.destroyAllWindows()
                if self.dataset_logger is not None:
                    self.dataset_logger.close()

        return self.stats

    def _render_preview(
        self,
        frames: dict,
        mode: str,
        state: str,
        last_reason: str = "",
    ) -> None:
        bins_summary = " ".join(f"{k}:{v}" for k, v in sorted(self.stats.bin_counts.items()))
        lines = [
            f"MODE: {mode} | STATE: {state} | SORTED: {self.stats.bricks_sorted} ({self.stats.bricks_per_minute:.1f}/min)",
            f"BINS: {bins_summary or 'none'} | API CALLS: {self.stats.api_calls} (saved: {self.stats.api_calls_saved})",
            f"LAST: {last_reason}  [q=quit p=pause b=bg h=home]",
        ]
        dashboard = build_dashboard_frame(frames, status_lines=lines)
        cv2.imshow("bricksorteralpha - Live Monitor", dashboard)
        cv2.waitKey(1)
