"""Crop registry.

Maps crop names to their classifier and detector classes.
The dashboard uses this instead of importing crop classes directly,
so adding a new crop means adding one entry here — not editing app.py.
"""
from crops.rice.classifier import RiceClassifier
from crops.rice.detector import RiceDetector
from crops.wheat.classifier import WheatClassifier


CROP_REGISTRY = {
    "rice": {
        "classifier": RiceClassifier,
        "detector": RiceDetector,
    },
    "wheat": {
        "classifier": WheatClassifier,
        "detector": None,  # Wheat/not-wheat detector not yet built
    },
}


def get_crop_config(crop_name: str):
    """Return the classifier and detector classes for a crop name.

    Raises KeyError if the crop is not registered.
    """
    if crop_name not in CROP_REGISTRY:
        raise KeyError(f"Crop '{crop_name}' is not registered. Available: {list(CROP_REGISTRY.keys())}")
    return CROP_REGISTRY[crop_name]


def list_crops():
    """Return the names of all registered crops."""
    return list(CROP_REGISTRY.keys())