"""Wheat variety classifier wrapper.

Encapsulates loading and running the wheat variety classification model.
"""
from pathlib import Path

from ultralytics import YOLO


class WheatClassifier:
    """Loads and runs the wheat variety classification model."""

    def __init__(self, model_path: str | None = None):
        if model_path is None:
            model_path = (
                Path(__file__).resolve().parents[2]
                / "runs"
                / "rice_classification"
                / "wheat_variety_clean_v1"
                / "weights"
                / "best.pt"
            )
        self.model_path = Path(model_path)
        self._model = None

    def load_model(self):
        """Load the YOLO model once and reuse it."""
        if self._model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Wheat model not found: {self.model_path}")
            self._model = YOLO(str(self.model_path))
        return self._model

    def predict(self, image, imgsz: int = 224, device: str = "cpu"):
        """Run classification on an image and return the result object."""
        model = self.load_model()
        return model.predict(
            source=image, imgsz=imgsz, device=device, verbose=False
        )[0]

    def get_classes(self):
        """Return the mapping of class IDs to variety names."""
        model = self.load_model()
        return model.names