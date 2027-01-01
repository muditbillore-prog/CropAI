"""Wheat/not-wheat detector wrapper.

Encapsulates loading and running the wheat/not-rice logistic regression detector.
Extracted from app.py pattern to keep crop-specific code in one place.
"""
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from cropai_helpers import rice_probability


class WheatDetector:
    """Loads and runs the wheat/not-rice detector."""

    def __init__(self, detector_path: str | None = None, model_path: str | None = None):
        if detector_path is None:
            detector_path = (
                Path(__file__).resolve().parents[2]
                / "models"
                / "wheat_detector.npz"
            )
        if model_path is None:
            model_path = (
                Path(__file__).resolve().parents[2]
                / "runs"
                / "rice_classification"
                / "wheat_variety_clean_v1"
                / "weights"
                / "best.pt"
            )
        self.detector_path = Path(detector_path)
        self.model_path = Path(model_path)
        self._params = None
        self._model = None

    def load_params(self):
        """Load the detector parameters (mean, std, weights, bias) once."""
        if self._params is None:
            if not self.detector_path.is_file():
                raise FileNotFoundError(
                    f"Wheat detector not found: {self.detector_path}"
                )
            with np.load(self.detector_path) as data:
                self._params = (
                    data["mean"],
                    data["std"],
                    data["weights"],
                    float(data["bias"]),
                )
        return self._params

    def load_model(self):
        """Load the YOLO model once and reuse it for feature extraction."""
        if self._model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Model not found: {self.model_path}")
            self._model = YOLO(str(self.model_path))
        return self._model

    def embed(self, image):
        """Extract a feature vector from an image using the YOLO model."""
        model = self.load_model()
        return model.embed(source=image, imgsz=224, device="cpu", verbose=False)[0]

    def probability(self, image):
        """Return the probability (0 to 1) that an image is wheat."""
        params = self.load_params()
        vector = self.embed(image).cpu().numpy()
        return rice_probability(params, vector)

    def is_wheat(self, image, threshold: float = 0.5):
        """Return True if the image is classified as wheat."""
        return self.probability(image) >= threshold