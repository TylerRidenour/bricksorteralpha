"""Unit and end-to-end offline tests for bricksorteralpha."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np

from bricksorter.classifiers import (
    BrickognizeClient,
    CompositeClassifier,
    GeometryTypeClassifier,
    LocalColorClassifier,
    LocalSizeClassifier,
)
from bricksorter.cli import main as cli_main
from bricksorter.config import (
    CameraConfig,
    MirrorViewConfig,
    load_app_config,
)
from bricksorter.dataset import DatasetLogger
from bricksorter.hardware import MockMotionController, create_controller
from bricksorter.models import (
    BrickCapture,
    BrickognizeItem,
    BrickognizePrediction,
    CameraView,
    ClassificationResult,
    ColorPrediction,
    SizeMetrics,
    SortDecision,
    TypePrediction,
)
from bricksorter.pipeline import SorterPipeline
from bricksorter.router import BrickRouter
from bricksorter.vision import (
    ChuteMonitorCamera,
    MockCameraRig,
    build_dashboard_frame,
    extract_mirror_view,
    segment_brick,
    unmirror_image,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"


def _make_brick_frame(
    bgr: tuple[int, int, int],
    w: int = 120,
    h: int = 60,
    with_glare: bool = True,
    with_mirror: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    bg = np.full((480, 640, 3), (45, 45, 48), dtype=np.uint8)
    frame = bg.copy()
    # Main brick centered in primary ROI [200, 80, 400, 320]
    cx, cy = 400, 240
    cv2.rectangle(frame, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), bgr, -1)
    if with_glare:
        cv2.circle(frame, (cx - 20, cy), 10, (252, 252, 252), -1)
    if with_mirror:
        # Mirror reflection in left ROI [20, 80, 160, 320] with distinct left/right asymmetry
        # Left half of reflection is bright marker so we can verify horizontal un-mirroring
        mx, my = 100, 240
        mw, mh = 90, 34  # 3.4 mm tall at 10 px/mm (plate profile)
        cv2.rectangle(frame, (mx - mw // 2, my - mh // 2), (mx + mw // 2, my + mh // 2), bgr, -1)
        cv2.rectangle(frame, (mx - mw // 2, my - mh // 2), (mx - mw // 2 + 15, my + mh // 2), (0, 255, 255), -1)
    return bg, frame


def test_load_app_config_defaults() -> None:
    cfg = load_app_config(CONFIG_DIR)
    assert cfg.hardware.backend == "ev3"
    assert cfg.hardware.conveyor.port == "A"
    assert cfg.hardware.chute.port == "B"
    assert set(cfg.hardware.chute.bins.keys()) == {"bin_0", "bin_1"}
    assert cfg.hardware.camera.name == "top"
    assert len(cfg.hardware.camera.mirror_views) >= 1
    assert cfg.hardware.cameras.chute_camera.name == "chute_monitor"
    assert "red" in cfg.colors.swatches


def test_segment_brick_and_color_with_glare_masking() -> None:
    cfg = load_app_config(CONFIG_DIR)
    cam_cfg = CameraConfig(name="top", roi=(200, 80, 400, 320), px_per_mm=10.0)
    bg, frame = _make_brick_frame(bgr=(28, 40, 196), w=140, h=70, with_glare=True)

    view = segment_brick(frame, bg, cam_cfg)
    assert view is not None
    assert 13.0 <= view.size_metrics.longest_mm <= 15.0

    cid, ts = BrickCapture.now_id()
    capture = BrickCapture(
        capture_id=cid,
        timestamp=ts,
        crop_bgr=view.crop_bgr,
        mask=view.mask,
        bbox_xywh=view.bbox_xywh,
        size_metrics=view.size_metrics,
    )
    color_pred = LocalColorClassifier(cfg.colors).classify(capture)
    assert color_pred.color_family == "red"
    assert color_pred.confidence > 0.5


def test_mirror_view_extraction_and_unmirroring() -> None:
    bg, frame = _make_brick_frame(bgr=(28, 40, 196), w=140, h=70, with_mirror=True)
    mirror_cfg = MirrorViewConfig(
        name="mirror_side_left",
        enabled=True,
        roi=(20, 80, 160, 320),
        flip="horizontal",
        rotate_deg=0,
        is_side_profile=True,
        px_per_mm=10.0,
    )
    m_view = extract_mirror_view(frame, bg, mirror_cfg)
    assert m_view is not None
    assert m_view.role == "mirror"
    # Before flip, yellow strip was on LEFT side of reflected brick; after horizontal flip it must be on RIGHT
    _h, w = m_view.crop_bgr.shape[:2]
    left_mean_green = float(np.mean(m_view.crop_bgr[:, : w // 3, 1]))
    right_mean_green = float(np.mean(m_view.crop_bgr[:, (2 * w) // 3 :, 1]))
    assert right_mean_green > left_mean_green + 20.0

    # Verify rotation helper works for 90 deg
    img = np.zeros((20, 40, 3), dtype=np.uint8)
    rot = unmirror_image(img, flip="none", rotate_deg=90)
    assert rot.shape == (40, 20, 3)


def test_brickognize_client_retry_and_secondary_angle_fallback() -> None:
    cfg = load_app_config(CONFIG_DIR)
    bm_cfg = cfg.sort_rules.brickognize_mode
    bm_cfg.min_request_interval_s = 0.0
    bm_cfg.retry_secondary_angle_on_low_confidence = True
    bm_cfg.min_confidence = 0.65

    # 1st call returns 429, 2nd returns low confidence for top view, 3rd returns high confidence for mirror view
    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "0"})
    resp_low = MagicMock(status_code=200)
    resp_low.json.return_value = {
        "listing_id": "abc1",
        "items": [{"id": "3004", "name": "Brick 1 x 2", "category": "Brick", "score": 0.40}],
    }
    resp_high = MagicMock(status_code=200)
    resp_high.json.return_value = {
        "listing_id": "abc2",
        "items": [{"id": "3001", "name": "Brick 2 x 4", "category": "Brick", "score": 0.94}],
    }

    mock_session = MagicMock()
    mock_session.post.side_effect = [resp_429, resp_low, resp_high]

    client = BrickognizeClient(bm_cfg, session=mock_session)
    dummy_crop = np.full((64, 64, 3), 100, dtype=np.uint8)
    dummy_mask = np.full((64, 64), 255, dtype=np.uint8)
    metrics = SizeMetrics(4000, 64, 64, 6.4, 6.4, 40.0, 6.4, 1.0, 1.0)
    cid, ts = BrickCapture.now_id()
    capture = BrickCapture(
        capture_id=cid,
        timestamp=ts,
        crop_bgr=dummy_crop,
        mask=dummy_mask,
        bbox_xywh=(0, 0, 64, 64),
        size_metrics=metrics,
        extra_views={
            "mirror_side_left": CameraView(
                camera_name="mirror_side_left",
                role="mirror",
                crop_bgr=dummy_crop,
                mask=dummy_mask,
                bbox_xywh=(0, 0, 64, 64),
                size_metrics=metrics,
            )
        },
    )

    pred, calls = client.predict_capture(capture)
    assert calls == 2
    assert pred.top_item is not None
    assert pred.top_item.part_id == "3001"
    assert pred.camera_used == "mirror_side_left"


def test_hybrid_gatekeeper_skips_and_escalates_properly() -> None:
    cfg = load_app_config(CONFIG_DIR)
    mock_api = MagicMock(spec=BrickognizeClient)
    mock_api.predict_capture.return_value = (
        BrickognizePrediction(
            listing_id="test",
            items=[BrickognizeItem("32524", "Technic Liftarm", "Technic, Liftarm", 0.92)],
        ),
        1,
    )

    # Stub type classifier so we can deterministically test skip vs escalate
    stub_type = MagicMock()
    composite = CompositeClassifier(
        sort_rules=cfg.sort_rules,
        color_classifier=LocalColorClassifier(cfg.colors),
        type_classifier=stub_type,
        size_classifier=LocalSizeClassifier(cfg.sort_rules.size_mode),
        brickognize_client=mock_api,
    )

    dummy_crop = np.full((64, 64, 3), (28, 40, 196), dtype=np.uint8)
    dummy_mask = np.full((64, 64), 255, dtype=np.uint8)
    metrics = SizeMetrics(4000, 64, 64, 16.0, 32.0, 512.0, 32.0, 2.0, 0.98)
    cid, ts = BrickCapture.now_id()
    capture = BrickCapture(cid, ts, dummy_crop, dummy_mask, (0, 0, 64, 64), metrics)

    # Case 1: High-confidence "brick" -> MUST NOT call Brickognize API
    stub_type.classify.return_value = TypePrediction("brick", 0.88, "open_clip")
    res_local = composite.classify(capture, mode="hybrid")
    assert res_local.used_api is False
    assert res_local.api_calls == 0
    mock_api.predict_capture.assert_not_called()

    # Case 2: "technic" is in escalate_types -> MUST call Brickognize API
    stub_type.classify.return_value = TypePrediction("technic", 0.82, "open_clip")
    res_api = composite.classify(capture, mode="hybrid")
    assert res_api.used_api is True
    assert res_api.api_calls == 1
    assert res_api.brickognize is not None
    assert res_api.brickognize.top_item.part_id == "32524"


def test_router_all_modes() -> None:
    cfg = load_app_config(CONFIG_DIR)
    router = BrickRouter(cfg.sort_rules, valid_bins={"bin_0", "bin_1"})

    color_red = ColorPrediction("red", "red", 5.0, 0.9, (115, 188, 165))
    color_blue = ColorPrediction("blue", "blue", 4.0, 0.9, (98, 136, 68))
    size_small = SizeMetrics(1000, 10, 15, 10.0, 15.0, 150.0, 15.0, 1.5, 0.95, size_bucket="small")
    type_brick = TypePrediction("brick", 0.8, "open_clip")
    type_technic = TypePrediction("technic", 0.8, "open_clip")

    assert router.route(ClassificationResult("color", color=color_red)).bin_id == "bin_0"
    assert router.route(ClassificationResult("color", color=color_blue)).bin_id == "bin_1"
    assert router.route(ClassificationResult("size", size=size_small)).bin_id == "bin_0"
    assert router.route(ClassificationResult("type", part_type=type_brick)).bin_id == "bin_0"
    assert router.route(ClassificationResult("type", part_type=type_technic)).bin_id == "bin_1"
    assert (
        router.route(
            ClassificationResult("local_combined", color=color_blue, part_type=type_technic, size=size_small)
        ).bin_id
        == "bin_0"
    )

    api_pred = BrickognizePrediction(
        "id1", [BrickognizeItem("3001", "Brick 2 x 4", "Brick", 0.95)]
    )
    assert router.route(ClassificationResult("brickognize", brickognize=api_pred, used_api=True)).bin_id == "bin_0"


def test_chute_monitor_drop_detection() -> None:
    cfg = load_app_config(CONFIG_DIR)
    chute_cfg = cfg.hardware.cameras.chute_camera
    chute_cfg.enabled = True
    chute_cfg.drop_motion_threshold = 10.0

    # Mock stream returns clean empty chute pre-drop, then brick passing through post-drop
    pre_frame = np.full((240, 320, 3), 40, dtype=np.uint8)
    post_frame = pre_frame.copy()
    cv2.rectangle(post_frame, (60, 60), (260, 180), (20, 220, 220), -1)

    stream = MagicMock()
    stream.read_frame.side_effect = [pre_frame, post_frame, pre_frame]

    monitor = ChuteMonitorCamera(chute_cfg, stream)
    monitor.mark_pre_drop()
    obs = monitor.observe_post_drop(samples=2, delay_s=0.0)
    assert obs.drop_confirmed is True
    assert obs.motion_score >= 10.0

    grid = build_dashboard_frame({"top": pre_frame, "chute_monitor": post_frame}, status_lines=["OK"])
    assert grid.shape[0] > 320


def test_dataset_logger_and_training_export(tmp_path: Path) -> None:
    cfg = load_app_config(CONFIG_DIR)
    cfg.sort_rules.dataset.root_dir = str(tmp_path / "data")
    ds = DatasetLogger(cfg.sort_rules.dataset)

    crop = np.full((64, 64, 3), (28, 40, 196), dtype=np.uint8)
    mask = np.full((64, 64), 255, dtype=np.uint8)
    metrics = SizeMetrics(4000, 64, 64, 16.0, 32.0, 512.0, 32.0, 2.0, 0.95, size_bucket="medium")
    cid, ts = BrickCapture.now_id()
    cap = BrickCapture(cid, ts, crop, mask, (0, 0, 64, 64), metrics)

    cls = ClassificationResult(
        mode="brickognize",
        color=ColorPrediction("red", "red", 5.0, 0.9, (115, 188, 165)),
        size=metrics,
        brickognize=BrickognizePrediction(
            "l1", [BrickognizeItem("3001", "Brick 2 x 4", "Brick", 0.91)]
        ),
        used_api=True,
        api_calls=1,
    )
    decision = SortDecision(bin_id="bin_0", reason="part_id=3001", classification=cls)
    saved = ds.log(cap, decision)
    ds.close()

    assert "top" in saved
    export_dir = tmp_path / "export"
    count = ds.export_training_imagefolder(export_dir, label_field="brickognize_category")
    assert count == 1
    assert any((export_dir / "Brick").glob("*.jpg"))


def test_end_to_end_mock_pipeline_and_cli(tmp_path: Path) -> None:
    cfg = load_app_config(CONFIG_DIR)
    cfg.sort_rules.dataset.root_dir = str(tmp_path / "run_data")
    cfg.hardware.chute.rehome_every_n_bricks = 2

    controller = create_controller(cfg.hardware, force_mock=True)
    assert isinstance(controller, MockMotionController)
    rig = MockCameraRig(cfg.hardware.cameras)
    composite = CompositeClassifier(
        sort_rules=cfg.sort_rules,
        color_classifier=LocalColorClassifier(cfg.colors),
        type_classifier=GeometryTypeClassifier(),
        size_classifier=LocalSizeClassifier(cfg.sort_rules.size_mode),
        brickognize_client=None,
    )
    router = BrickRouter(cfg.sort_rules, valid_bins=set(cfg.hardware.chute.bins.keys()))
    ds_logger = DatasetLogger(cfg.sort_rules.dataset)

    pipeline = SorterPipeline(cfg, controller, rig, composite, router, ds_logger)
    stats = pipeline.run(mode="local_combined", max_bricks=4, headless=True)

    assert stats.bricks_sorted == 4
    assert stats.api_calls == 0
    assert stats.api_calls_saved == 4
    assert sum(stats.bin_counts.values()) == 4
    # Periodic re-home should have fired at startup + after bricks 2 and 4
    assert controller.state.history.count("home_chute") >= 2

    # Smoke-test CLI entrypoint directly
    rc = cli_main([
        "--config-dir", str(CONFIG_DIR),
        "test-hardware", "--mock",
    ])
    assert rc == 0
