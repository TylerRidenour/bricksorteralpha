"""Multi-camera vision rig, brick segmentation, mirror views, and chute monitoring."""

from bricksorter.vision.camera import (
    BrickSegmenter,
    ChuteMonitorCamera,
    MockCameraRig,
    MultiCameraRig,
    OpenCVCameraStream,
    build_dashboard_frame,
    create_camera_rig,
    extract_mirror_view,
    segment_brick,
    unmirror_image,
)

__all__ = [
    "BrickSegmenter",
    "ChuteMonitorCamera",
    "MockCameraRig",
    "MultiCameraRig",
    "OpenCVCameraStream",
    "build_dashboard_frame",
    "create_camera_rig",
    "extract_mirror_view",
    "segment_brick",
    "unmirror_image",
]
