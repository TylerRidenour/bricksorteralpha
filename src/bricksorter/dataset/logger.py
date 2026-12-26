"""Persists brick scans, multi-angle crops, chute snapshots, and labels for local training."""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
from pathlib import Path

import cv2

from bricksorter.config import DatasetConfig
from bricksorter.models import BrickCapture, SortDecision

logger = logging.getLogger(__name__)


class DatasetLogger:
    """Logs every sorted brick to SQLite and saves crops to build a custom local dataset."""

    def __init__(self, config: DatasetConfig) -> None:
        self.config = config
        self.root_dir = Path(config.root_dir)
        self.captures_dir = self.root_dir / "captures"
        self.db_path = self.root_dir / "sorter_history.db"
        self._conn: sqlite3.Connection | None = None

        if self.config.enabled:
            self.root_dir.mkdir(parents=True, exist_ok=True)
            self.captures_dir.mkdir(parents=True, exist_ok=True)
            self._init_db()

    def _init_db(self) -> None:
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                capture_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                mode TEXT NOT NULL,
                bin_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                used_api INTEGER NOT NULL,
                api_calls INTEGER NOT NULL,
                local_color TEXT,
                local_color_family TEXT,
                local_type TEXT,
                local_type_conf REAL,
                size_bucket TEXT,
                longest_mm REAL,
                thickness_mm REAL,
                brickognize_part_id TEXT,
                brickognize_name TEXT,
                brickognize_category TEXT,
                brickognize_score REAL,
                chute_drop_confirmed INTEGER,
                chute_motion_score REAL,
                image_paths_json TEXT
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def log(self, capture: BrickCapture, decision: SortDecision) -> dict[str, str]:
        """Save crops (all angles + optional chute snapshot) and insert a SQLite record."""
        if not self.config.enabled or self._conn is None:
            return {}

        saved_paths: dict[str, str] = {}
        if self.config.save_images:
            day_dir = self.captures_dir / capture.timestamp.strftime("%Y-%m-%d")
            day_dir.mkdir(parents=True, exist_ok=True)
            jpg_opts = [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpeg_quality]

            for view in capture.all_views():
                fname = f"{capture.capture_id}_{view.camera_name}.jpg"
                fpath = day_dir / fname
                cv2.imwrite(str(fpath), view.crop_bgr, jpg_opts)
                saved_paths[view.camera_name] = str(fpath.relative_to(self.root_dir))

            obs = decision.chute_observation
            if obs is not None and obs.post_drop_bgr is not None:
                fname = f"{capture.capture_id}_{obs.camera_name}_post.jpg"
                fpath = day_dir / fname
                cv2.imwrite(str(fpath), obs.post_drop_bgr, jpg_opts)
                saved_paths[f"{obs.camera_name}_post"] = str(fpath.relative_to(self.root_dir))

        cls = decision.classification
        top = cls.brickognize.top_item if cls.brickognize else None
        obs = decision.chute_observation

        self._conn.execute(
            """
            INSERT OR REPLACE INTO scans (
                capture_id, timestamp, mode, bin_id, reason, used_api, api_calls,
                local_color, local_color_family, local_type, local_type_conf,
                size_bucket, longest_mm, thickness_mm,
                brickognize_part_id, brickognize_name, brickognize_category, brickognize_score,
                chute_drop_confirmed, chute_motion_score, image_paths_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                capture.capture_id,
                capture.timestamp.isoformat(),
                cls.mode,
                decision.bin_id,
                decision.reason,
                int(cls.used_api),
                int(cls.api_calls),
                cls.color.color_name if cls.color else None,
                cls.color.color_family if cls.color else None,
                cls.part_type.part_type if cls.part_type else None,
                cls.part_type.confidence if cls.part_type else None,
                cls.size.size_bucket if cls.size else None,
                cls.size.longest_mm if cls.size else None,
                cls.size.thickness_mm if cls.size else None,
                top.part_id if top else None,
                top.name if top else None,
                top.category if top else None,
                top.score if top else None,
                (None if (obs is None or obs.drop_confirmed is None) else int(obs.drop_confirmed)),
                obs.motion_score if obs else None,
                json.dumps(saved_paths),
            ),
        )
        self._conn.commit()
        return saved_paths

    def export_training_imagefolder(
        self,
        output_dir: Path | str,
        label_field: str = "brickognize_category",
        min_brickognize_score: float = 0.70,
    ) -> int:
        """Export high-confidence labeled brick crops into PyTorch ImageFolder structure."""
        if not self.db_path.exists():
            return 0
        allowed_fields = {"brickognize_category", "brickognize_part_id", "local_type", "local_color"}
        if label_field not in allowed_fields:
            raise ValueError(f"label_field must be one of {sorted(allowed_fields)}")

        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        exported = 0
        try:
            query = f"SELECT {label_field}, brickognize_score, image_paths_json FROM scans WHERE {label_field} IS NOT NULL"
            for label_val, score, paths_json in conn.execute(query):
                if label_field.startswith("brickognize") and (score is None or score < min_brickognize_score):
                    continue
                safe_label = "".join(c if c.isalnum() or c in ("-", "_") else "_" for str_c in [str(label_val)] for c in str_c).strip("_")
                if not safe_label:
                    continue
                paths = json.loads(paths_json or "{}")
                for cam_key, rel_path in paths.items():
                    if cam_key.endswith("_post"):
                        continue
                    src = self.root_dir / rel_path
                    if not src.exists():
                        continue
                    dst_dir = out_root / safe_label
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst_dir / src.name)
                    exported += 1
        finally:
            conn.close()
        logger.info("Exported %d labeled training images to %s", exported, out_root)
        return exported
