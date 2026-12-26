"""Command-line interface for bricksorteralpha."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from bricksorter.calibration import (
    run_camera_preview,
    run_chute_calibration,
    run_color_calibration,
)
from bricksorter.classifiers import (
    BrickognizeClient,
    CompositeClassifier,
    LocalColorClassifier,
    LocalSizeClassifier,
    create_type_classifier,
)
from bricksorter.classifiers.hybrid import VALID_MODES
from bricksorter.config import load_app_config
from bricksorter.dataset import DatasetLogger
from bricksorter.hardware import create_controller
from bricksorter.pipeline import SorterPipeline
from bricksorter.router import BrickRouter
from bricksorter.vision import create_camera_rig


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bricksorter",
        description="bricksorteralpha: LEGO brick sorter (Local Vision + Brickognize + Mindstorms NXT/EV3)",
    )
    parser.add_argument("--config-dir", default="config", help="Path to YAML config directory (default: config)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")

    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Run the sorting pipeline")
    p_run.add_argument(
        "--mode",
        choices=VALID_MODES,
        default="local_combined",
        help="Sorting mode (default: local_combined)",
    )
    p_run.add_argument("--mock", action="store_true", help="Use simulated hardware & synthetic cameras")
    p_run.add_argument("--headless", action="store_true", help="Disable OpenCV live monitor window")
    p_run.add_argument("--max-bricks", type=int, default=None, help="Stop after sorting N bricks")
    p_run.add_argument("--backend", choices=("nxt", "ev3", "mock"), default=None,
                       help="Override hardware backend from config/hardware.yaml")

    # test-hardware
    p_hw = sub.add_parser("test-hardware", help="Connect to NXT/EV3 brick and test conveyor & chute")
    p_hw.add_argument("--mock", action="store_true", help="Test against simulated controller")
    p_hw.add_argument("--backend", choices=("nxt", "ev3", "mock"), default=None)

    # calibrate-chute
    p_cal_chute = sub.add_parser("calibrate-chute", help="Interactively jog chute and save bin angles")
    p_cal_chute.add_argument("--mock", action="store_true")

    # calibrate-colors
    p_cal_color = sub.add_parser("calibrate-colors", help="Capture LEGO color swatches under your lighting")
    p_cal_color.add_argument("--mock", action="store_true")

    # preview-cameras
    p_prev = sub.add_parser("preview-cameras", help="Live preview of scan cameras, mirror ROIs, and chute cam")
    p_prev.add_argument("--mock", action="store_true")

    # export-dataset
    p_exp = sub.add_parser("export-dataset", help="Export logged brick crops to ImageFolder for model training")
    p_exp.add_argument("--output", default="data/training_export", help="Destination folder")
    p_exp.add_argument(
        "--label-field",
        default="brickognize_category",
        choices=("brickognize_category", "brickognize_part_id", "local_type", "local_color"),
    )
    p_exp.add_argument("--min-score", type=float, default=0.70, help="Min Brickognize confidence score")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    config_dir = Path(args.config_dir)
    app_cfg = load_app_config(config_dir)

    if getattr(args, "backend", None):
        app_cfg.hardware.backend = args.backend

    if args.command == "test-hardware":
        controller = create_controller(app_cfg.hardware, force_mock=args.mock)
        with controller:
            print("Connected! Homing chute...")
            controller.home_chute()
            for bin_id, bcfg in app_cfg.hardware.chute.bins.items():
                print(f"Moving chute to {bin_id} ({bcfg.angle_deg} deg)...")
                actual = controller.move_chute_to_bin(bin_id)
                print(f"  -> reached {actual:.1f} deg")
            print("Stepping conveyor slightly...")
            controller.advance_conveyor(degrees=90)
            print("Hardware smoke test complete!")
        return 0

    if args.command == "calibrate-chute":
        run_chute_calibration(app_cfg, config_dir=config_dir, force_mock=args.mock)
        return 0

    if args.command == "calibrate-colors":
        run_color_calibration(app_cfg, config_dir=config_dir, force_mock=args.mock)
        return 0

    if args.command == "preview-cameras":
        run_camera_preview(app_cfg, force_mock=args.mock)
        return 0

    if args.command == "export-dataset":
        ds_logger = DatasetLogger(app_cfg.sort_rules.dataset)
        count = ds_logger.export_training_imagefolder(
            output_dir=args.output,
            label_field=args.label_field,
            min_brickognize_score=args.min_score,
        )
        ds_logger.close()
        print(f"Exported {count} training images to {args.output}")
        return 0

    if args.command == "run":
        controller = create_controller(app_cfg.hardware, force_mock=args.mock)
        camera_rig = create_camera_rig(app_cfg.hardware.cameras, force_mock=args.mock)
        color_cls = LocalColorClassifier(app_cfg.colors)
        size_cls = LocalSizeClassifier(app_cfg.sort_rules.size_mode)
        type_cls = create_type_classifier(app_cfg.sort_rules.type_mode, allow_fallback=True)
        api_client = BrickognizeClient(app_cfg.sort_rules.brickognize_mode)
        composite = CompositeClassifier(
            sort_rules=app_cfg.sort_rules,
            color_classifier=color_cls,
            type_classifier=type_cls,
            size_classifier=size_cls,
            brickognize_client=api_client,
        )
        router = BrickRouter(
            rules=app_cfg.sort_rules,
            valid_bins=set(app_cfg.hardware.chute.bins.keys()),
        )
        ds_logger = DatasetLogger(app_cfg.sort_rules.dataset)
        pipeline = SorterPipeline(
            config=app_cfg,
            controller=controller,
            camera_rig=camera_rig,
            classifier=composite,
            router=router,
            dataset_logger=ds_logger,
        )
        stats = pipeline.run(
            mode=args.mode,
            max_bricks=args.max_bricks,
            headless=args.headless,
        )
        print(
            f"\nSession complete: sorted={stats.bricks_sorted}, "
            f"bins={dict(stats.bin_counts)}, api_calls={stats.api_calls}, "
            f"api_saved={stats.api_calls_saved}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
