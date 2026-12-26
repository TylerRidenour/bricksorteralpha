"""Rule-based routing engine mapping any ClassificationResult to an output chute bin."""

from __future__ import annotations

from bricksorter.config import SortRulesConfig
from bricksorter.models import ClassificationResult, SortDecision


class BrickRouter:
    """Routes bricks to configured bins (starts with 2 bins, scales to N bins via YAML)."""

    def __init__(self, rules: SortRulesConfig, valid_bins: set[str] | None = None) -> None:
        self.rules = rules
        self.valid_bins = valid_bins

    def _validate_bin(self, bin_id: str) -> str:
        if self.valid_bins and bin_id not in self.valid_bins:
            if self.rules.default_bin in self.valid_bins:
                return self.rules.default_bin
            return next(iter(sorted(self.valid_bins)))
        return bin_id

    def route(self, result: ClassificationResult) -> SortDecision:
        mode = result.mode.lower()
        if mode == "color":
            return self._route_color(result)
        if mode == "type":
            return self._route_type(result)
        if mode == "size":
            return self._route_size(result)
        if mode == "local_combined":
            return self._route_local_combined(result)
        if mode == "brickognize":
            return self._route_brickognize(result)
        if mode == "hybrid":
            if result.used_api and result.brickognize is not None:
                return self._route_brickognize(result)
            # Route non-escalated pieces using configured local fallback mode
            fallback = self.rules.hybrid_mode.local_fallback_mode
            if fallback == "color":
                return self._route_color(result)
            if fallback == "size":
                return self._route_size(result)
            if fallback == "local_combined":
                return self._route_local_combined(result)
            return self._route_type(result)
        raise ValueError(f"Unsupported routing mode '{mode}'.")

    def _route_color(self, result: ClassificationResult) -> SortDecision:
        color = result.color
        if color is None or color.color_name == "unknown":
            return SortDecision(
                bin_id=self._validate_bin(self.rules.unknown_bin),
                reason="color=unknown",
                classification=result,
            )
        key = (color.color_family if self.rules.color_mode.use_family else color.color_name).lower()
        target = self.rules.color_mode.bin_map.get(key, self.rules.default_bin)
        return SortDecision(
            bin_id=self._validate_bin(target),
            reason=f"color={color.color_name} (family={color.color_family}, dE={color.delta_e:.1f})",
            classification=result,
        )

    def _route_type(self, result: ClassificationResult) -> SortDecision:
        pt = result.part_type
        if pt is None or pt.confidence < self.rules.type_mode.min_confidence:
            conf = pt.confidence if pt else 0.0
            return SortDecision(
                bin_id=self._validate_bin(self.rules.unknown_bin),
                reason=f"type_low_conf ({conf:.2f} < {self.rules.type_mode.min_confidence:.2f})",
                classification=result,
            )
        target = self.rules.type_mode.bin_map.get(pt.part_type.lower(), self.rules.default_bin)
        return SortDecision(
            bin_id=self._validate_bin(target),
            reason=f"type={pt.part_type} ({pt.confidence:.2f}, {pt.backend})",
            classification=result,
        )

    def _route_size(self, result: ClassificationResult) -> SortDecision:
        sz = result.size
        if sz is None or sz.size_bucket == "unknown":
            return SortDecision(
                bin_id=self._validate_bin(self.rules.unknown_bin),
                reason="size=unknown",
                classification=result,
            )
        target = self.rules.size_mode.bin_map.get(sz.size_bucket.lower(), self.rules.default_bin)
        return SortDecision(
            bin_id=self._validate_bin(target),
            reason=f"size={sz.size_bucket} ({sz.longest_mm:.1f}mm)",
            classification=result,
        )

    def _route_local_combined(self, result: ClassificationResult) -> SortDecision:
        color_name = result.color.color_name.lower() if result.color else ""
        color_family = result.color.color_family.lower() if result.color else ""
        part_type = result.part_type.part_type.lower() if result.part_type else ""
        size_bucket = result.size.size_bucket.lower() if result.size else ""

        for rule in self.rules.local_combined_rules:
            if rule.colors and (color_name not in rule.colors and color_family not in rule.colors):
                continue
            if rule.types and part_type not in rule.types:
                continue
            if rule.sizes and size_bucket not in rule.sizes:
                continue
            return SortDecision(
                bin_id=self._validate_bin(rule.bin_id),
                reason=f"rule='{rule.name}' ({color_family}/{part_type}/{size_bucket})",
                classification=result,
            )

        return SortDecision(
            bin_id=self._validate_bin(self.rules.default_bin),
            reason=f"default ({color_family}/{part_type}/{size_bucket})",
            classification=result,
        )

    def _route_brickognize(self, result: ClassificationResult) -> SortDecision:
        pred = result.brickognize
        bm = self.rules.brickognize_mode
        if pred is None or pred.top_item is None or pred.top_item.score < bm.min_confidence:
            score = pred.top_item.score if (pred and pred.top_item) else 0.0
            return SortDecision(
                bin_id=self._validate_bin(self.rules.unknown_bin),
                reason=f"brickognize_low_conf ({score:.2f} < {bm.min_confidence:.2f})",
                classification=result,
            )

        top = pred.top_item
        if top.part_id in bm.part_id_map:
            return SortDecision(
                bin_id=self._validate_bin(bm.part_id_map[top.part_id]),
                reason=f"part_id={top.part_id} '{top.name}' ({top.score:.2f})",
                classification=result,
            )

        cat_lower = top.category.lower()
        for cat_rule in bm.category_rules:
            if cat_rule.match.lower() in cat_lower:
                return SortDecision(
                    bin_id=self._validate_bin(cat_rule.bin_id),
                    reason=f"category='{top.category}' part={top.part_id} ({top.score:.2f})",
                    classification=result,
                )

        return SortDecision(
            bin_id=self._validate_bin(self.rules.default_bin),
            reason=f"unmapped part_id={top.part_id} '{top.name}' ({top.score:.2f})",
            classification=result,
        )
