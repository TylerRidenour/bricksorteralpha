"""Local and Brickognize API classifiers."""

from bricksorter.classifiers.brickognize import BrickognizeClient
from bricksorter.classifiers.hybrid import CompositeClassifier
from bricksorter.classifiers.local_color import LocalColorClassifier
from bricksorter.classifiers.local_size import LocalSizeClassifier
from bricksorter.classifiers.local_type import (
    GeometryTypeClassifier,
    LocalTypeClassifier,
    OnnxTypeClassifier,
    OpenClipTypeClassifier,
    create_type_classifier,
)

__all__ = [
    "BrickognizeClient",
    "CompositeClassifier",
    "GeometryTypeClassifier",
    "LocalColorClassifier",
    "LocalSizeClassifier",
    "LocalTypeClassifier",
    "OnnxTypeClassifier",
    "OpenClipTypeClassifier",
    "create_type_classifier",
]
