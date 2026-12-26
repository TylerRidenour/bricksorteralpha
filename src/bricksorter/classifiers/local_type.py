"""Local broad part-type classifiers (OpenCLIP GPU/CPU, custom ONNX, and Geometry fallback)."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from bricksorter.config import TypeModeConfig
from bricksorter.models import BrickCapture, TypePrediction

logger = logging.getLogger(__name__)

# Prompt ensembles tuned for broad LEGO part families in zero-shot OpenCLIP mode
LEGO_TYPE_PROMPTS: dict[str, list[str]] = {
    "brick": [
        "a photo of a standard rectangular LEGO brick with studs on top",
        "a tall blocky LEGO building brick",
    ],
    "plate": [
        "a photo of a thin flat LEGO plate with studs on top",
        "a flat LEGO plate piece",
    ],
    "tile": [
        "a photo of a smooth flat LEGO tile with no studs on top",
        "a glossy studless LEGO tile piece",
    ],
    "slope": [
        "a photo of an angled LEGO slope roof brick",
        "a wedge or sloped LEGO piece",
    ],
    "technic": [
        "a photo of a LEGO Technic beam, pin, gear, or axle with round holes",
        "a LEGO Technic mechanical part with circular pin holes",
    ],
    "round": [
        "a photo of a round cylindrical or circular LEGO brick, cone, or dish",
        "a circular stud or cylindrical LEGO piece",
    ],
    "minifig": [
        "a photo of a LEGO minifigure, head, torso, legs, helmet, or accessory",
        "a LEGO minifigure part",
    ],
    "wheel_tire": [
        "a photo of a LEGO wheel, rim, or rubber tire",
        "a round black LEGO tire or wheel hub",
    ],
    "other": [
        "a photo of a specialty decorative LEGO piece, plant, window, or hinge",
        "an unusual specialty LEGO element",
    ],
}


class LocalTypeClassifier(ABC):
    """Common interface for local broad part-family classification."""

    @abstractmethod
    def classify(self, capture: BrickCapture) -> TypePrediction:
        """Classify a brick capture across all available camera angles."""


class GeometryTypeClassifier(LocalTypeClassifier):
    """Zero-dependency OpenCV contour/aspect/thickness fallback classifier."""

    def classify(self, capture: BrickCapture) -> TypePrediction:
        m = capture.size_metrics
        scores: dict[str, float] = {k: 0.05 for k in LEGO_TYPE_PROMPTS}

        if m.aspect_ratio >= 3.2 and m.solidity < 0.90:
            scores["technic"] = 0.65
        elif m.solidity < 0.72:
            scores["other"] = 0.55
            scores["minifig"] = 0.25
        elif m.thickness_mm is not None and m.thickness_mm <= 4.5:
            scores["plate"] = 0.60
            scores["tile"] = 0.25
        elif abs(m.aspect_ratio - 1.0) <= 0.15 and m.solidity >= 0.76 and m.solidity <= 0.85:
            scores["round"] = 0.55
        elif m.aspect_ratio >= 2.2:
            scores["plate"] = 0.48
            scores["brick"] = 0.35
        else:
            scores["brick"] = 0.52
            scores["plate"] = 0.30

        total = sum(scores.values())
        probs = {k: v / total for k, v in scores.items()}
        best_type, best_score = max(probs.items(), key=lambda kv: kv[1])
        return TypePrediction(
            part_type=best_type,
            confidence=best_score,
            backend="geometry",
            scores=probs,
            views_used=[v.camera_name for v in capture.all_views()],
        )


class OpenClipTypeClassifier(LocalTypeClassifier):
    """Zero-shot neural part-family classifier using OpenCLIP (auto-uses CUDA on Quadro GPU)."""

    def __init__(self, config: TypeModeConfig) -> None:
        self.config = config
        self._model: Any = None
        self._preprocess: Any = None
        self._text_features: Any = None
        self._device: str = "cpu"
        self._labels: list[str] = list(LEGO_TYPE_PROMPTS.keys())

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "open-clip-torch / torch not installed. Run: pip install -e .[ml]"
            ) from exc

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading OpenCLIP %s (%s) on device=%s...",
                    self.config.clip_model, self.config.clip_pretrained, self._device)

        model, _, preprocess = open_clip.create_model_and_transforms(
            self.config.clip_model,
            pretrained=self.config.clip_pretrained,
            device=self._device,
        )
        model.eval()
        tokenizer = open_clip.get_tokenizer(self.config.clip_model)

        # Average normalized text embeddings per LEGO part family
        class_embeddings = []
        with torch.no_grad():
            for label in self._labels:
                tokens = tokenizer(LEGO_TYPE_PROMPTS[label]).to(self._device)
                emb = model.encode_text(tokens)
                emb = emb / emb.norm(dim=-1, keepdim=True)
                mean_emb = emb.mean(dim=0)
                mean_emb = mean_emb / mean_emb.norm()
                class_embeddings.append(mean_emb)
            self._text_features = torch.stack(class_embeddings, dim=0)

        self._model = model
        self._preprocess = preprocess
        logger.info("OpenCLIP classifier ready on %s.", self._device)

    def classify(self, capture: BrickCapture) -> TypePrediction:
        self._lazy_load()
        import torch

        views = capture.all_views()
        tensors = []
        for view in views:
            rgb = cv2.cvtColor(view.crop_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            tensors.append(self._preprocess(pil_img))

        batch = torch.stack(tensors, dim=0).to(self._device)
        with torch.no_grad():
            img_features = self._model.encode_image(batch)
            img_features = img_features / img_features.norm(dim=-1, keepdim=True)
            logits = 100.0 * (img_features @ self._text_features.T)
            probs = logits.softmax(dim=-1).mean(dim=0).cpu().numpy()

        scores = {label: float(prob) for label, prob in zip(self._labels, probs)}
        best_type, best_score = max(scores.items(), key=lambda kv: kv[1])
        return TypePrediction(
            part_type=best_type,
            confidence=best_score,
            backend="open_clip",
            scores=scores,
            views_used=[v.camera_name for v in views],
        )


class OnnxTypeClassifier(LocalTypeClassifier):
    """Runs a custom fine-tuned ONNX image classifier trained from logged Brickognize scans."""

    def __init__(self, config: TypeModeConfig) -> None:
        self.config = config
        self._session: Any = None
        self._input_name: str = ""
        self._input_size: tuple[int, int] = (224, 224)
        self._labels: list[str] = []

    def _lazy_load(self) -> None:
        if self._session is not None:
            return
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is not installed. Run: pip install -e .[ml]"
            ) from exc

        model_path = Path(self.config.onnx_model_path)
        labels_path = Path(self.config.onnx_labels_path)
        if not model_path.exists() or not labels_path.exists():
            raise FileNotFoundError(
                f"ONNX model or labels missing ({model_path}, {labels_path}). "
                "Collect scans via Brickognize mode and train/export your ONNX model first, "
                "or set type_mode.backend to 'open_clip' or 'geometry'."
            )

        with labels_path.open("r", encoding="utf-8") as fh:
            self._labels = list(json.load(fh))

        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self._session = ort.InferenceSession(str(model_path), providers=providers or None)
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
            self._input_size = (int(inp.shape[3]), int(inp.shape[2]))
        logger.info("Loaded ONNX classifier %s (providers=%s)", model_path, self._session.get_providers())

    def classify(self, capture: BrickCapture) -> TypePrediction:
        self._lazy_load()
        views = capture.all_views()
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        batch_list = []
        for view in views:
            rgb = cv2.cvtColor(view.crop_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, self._input_size).astype(np.float32) / 255.0
            norm = (resized - mean) / std
            batch_list.append(np.transpose(norm, (2, 0, 1)))  # CHW

        batch = np.stack(batch_list, axis=0)
        logits = self._session.run(None, {self._input_name: batch})[0]
        # Numerically stable softmax averaged across camera angles
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = np.mean(exps / np.sum(exps, axis=-1, keepdims=True), axis=0)

        scores = {label: float(prob) for label, prob in zip(self._labels, probs)}
        best_type, best_score = max(scores.items(), key=lambda kv: kv[1])
        return TypePrediction(
            part_type=best_type,
            confidence=best_score,
            backend="onnx",
            scores=scores,
            views_used=[v.camera_name for v in views],
        )


def create_type_classifier(config: TypeModeConfig, allow_fallback: bool = True) -> LocalTypeClassifier:
    """Instantiate the configured local part-type classifier, optionally falling back to geometry."""
    backend = config.backend.lower()
    if backend == "geometry":
        return GeometryTypeClassifier()
    if backend == "open_clip":
        try:
            import open_clip  # noqa: F401
            import torch  # noqa: F401
            return OpenClipTypeClassifier(config)
        except ImportError:
            if not allow_fallback:
                raise
            logger.warning("open_clip/torch not installed; falling back to GeometryTypeClassifier.")
            return GeometryTypeClassifier()
    if backend == "onnx":
        if Path(config.onnx_model_path).exists():
            return OnnxTypeClassifier(config)
        if not allow_fallback:
            raise FileNotFoundError(f"ONNX model not found: {config.onnx_model_path}")
        logger.warning("ONNX model %s not found; falling back to GeometryTypeClassifier.",
                       config.onnx_model_path)
        return GeometryTypeClassifier()
    raise ValueError(f"Unsupported type_mode.backend '{backend}'.")
