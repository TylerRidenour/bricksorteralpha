"""Unified multi-mode classifier coordinating local rough models and Brickognize API."""

from __future__ import annotations

import logging

from bricksorter.classifiers.brickognize import BrickognizeClient
from bricksorter.classifiers.local_color import LocalColorClassifier
from bricksorter.classifiers.local_size import LocalSizeClassifier
from bricksorter.classifiers.local_type import LocalTypeClassifier
from bricksorter.config import SortRulesConfig
from bricksorter.models import BrickCapture, ClassificationResult

logger = logging.getLogger(__name__)

VALID_MODES = ("color", "type", "size", "local_combined", "brickognize", "hybrid")


class CompositeClassifier:
    """Runs local color/type/size classifiers and conditionally invokes Brickognize.

    - `color`, `type`, `size`, `local_combined`: 100% local, zero API calls.
    - `brickognize`: local color/size + Brickognize exact part ID on every brick.
    - `hybrid`: runs local classifiers first; only escalates to Brickognize when the
      local broad type matches `hybrid_mode.escalate_types` or confidence falls below
      `hybrid_mode.escalate_below_confidence`.
    """

    def __init__(
        self,
        sort_rules: SortRulesConfig,
        color_classifier: LocalColorClassifier,
        type_classifier: LocalTypeClassifier,
        size_classifier: LocalSizeClassifier,
        brickognize_client: BrickognizeClient | None = None,
    ) -> None:
        self.sort_rules = sort_rules
        self.color_classifier = color_classifier
        self.type_classifier = type_classifier
        self.size_classifier = size_classifier
        self.brickognize_client = brickognize_client

    def classify(self, capture: BrickCapture, mode: str) -> ClassificationResult:
        mode = mode.lower()
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Valid modes: {VALID_MODES}")

        # Color and size are ultra-fast (~5 ms on CPU), so always compute them for logging/fusion
        color_pred = self.color_classifier.classify(capture)
        size_pred = self.size_classifier.classify(capture)

        if mode == "color":
            return ClassificationResult(mode=mode, color=color_pred, size=size_pred)

        if mode == "size":
            return ClassificationResult(mode=mode, color=color_pred, size=size_pred)

        if mode in ("type", "local_combined"):
            type_pred = self.type_classifier.classify(capture)
            return ClassificationResult(
                mode=mode,
                color=color_pred,
                part_type=type_pred,
                size=size_pred,
            )

        if mode == "brickognize":
            if self.brickognize_client is None:
                raise RuntimeError("Brickognize client is not configured.")
            api_pred, calls = self.brickognize_client.predict_capture(capture)
            return ClassificationResult(
                mode=mode,
                color=color_pred,
                size=size_pred,
                brickognize=api_pred,
                used_api=True,
                api_calls=calls,
            )

        # Hybrid / Gatekeeper mode: run local type first, escalate only when warranted
        type_pred = self.type_classifier.classify(capture)
        hm = self.sort_rules.hybrid_mode
        escalate_reason: str | None = None
        if type_pred.part_type.lower() in hm.escalate_types:
            escalate_reason = f"local_type={type_pred.part_type}"
        elif type_pred.confidence < hm.escalate_below_confidence:
            escalate_reason = f"low_local_conf={type_pred.confidence:.2f}"

        if escalate_reason is None:
            return ClassificationResult(
                mode=mode,
                color=color_pred,
                part_type=type_pred,
                size=size_pred,
                used_api=False,
                api_calls=0,
            )

        if self.brickognize_client is None:
            logger.warning("Hybrid escalation (%s) requested but no Brickognize client attached.",
                           escalate_reason)
            return ClassificationResult(
                mode=mode,
                color=color_pred,
                part_type=type_pred,
                size=size_pred,
                used_api=False,
                api_calls=0,
                escalated_reason=f"{escalate_reason} (skipped: no API client)",
            )

        api_pred, calls = self.brickognize_client.predict_capture(capture)
        return ClassificationResult(
            mode=mode,
            color=color_pred,
            part_type=type_pred,
            size=size_pred,
            brickognize=api_pred,
            used_api=True,
            api_calls=calls,
            escalated_reason=escalate_reason,
        )
