"""Small helpers used by the CropAI dashboard (app.py).

They live in their own module so that they can be imported and unit tested
without starting the Streamlit app.
"""
from datetime import date, timedelta

import numpy as np
from PIL import Image


def load_uploaded_image(uploaded_file):
    """Open an uploaded image as RGB, or raise ValueError with a message that is safe to show."""
    try:
        return Image.open(uploaded_file).convert("RGB")
    except OSError as error:
        raise ValueError(
            "This file could not be read as an image. Please upload a JPG, PNG or WEBP photo."
        ) from error


def rice_similarity(reference, vector, k=5):
    """Average cosine similarity between a photo's features and its k closest rice photos.

    The reference rows must already have unit length.
    """
    vector = np.asarray(vector, dtype=np.float32)
    scores = np.asarray(reference, dtype=np.float32) @ (vector / np.linalg.norm(vector))
    return float(np.sort(scores)[-k:].mean())


def fit_logistic(x, y, w, steps=600, lam=0.01):
    """Train an L2 logistic regression with numpy. Returns (mean, std, weights, bias)."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    weights, bias = np.zeros(z.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(z @ weights + bias)))
        grad = w * (p - y)
        weights -= 0.5 * (z.T @ grad / w.sum() + lam * weights)
        bias -= 0.5 * grad.sum() / w.sum()
    return mean, std, weights, bias


def rice_probability(params, vector):
    """Probability (0 to 1) that a feature vector comes from a rice picture."""
    mean, std, weights, bias = params
    vector = np.asarray(vector, dtype=np.float64)
    vector = vector / np.linalg.norm(vector)  # training used unit-length features
    z = (vector - mean) / std
    return float(1 / (1 + np.exp(-(z @ weights + bias))))


def count_low_confidence(confidences_pct, threshold=90.0):
    """Count the confidence scores (in percent) that are below the threshold."""
    return sum(1 for value in confidences_pct if value < threshold)


def calculate_maturity(planting_date, crop_duration):
    """Calculate a planning estimate using planting date and crop duration."""
    duration_days = int(crop_duration)
    maturity_date = planting_date + timedelta(days=duration_days)
    today = date.today()
    elapsed = (today - planting_date).days
    remaining = (maturity_date - today).days
    progress = min(1.0, max(0.0, elapsed / duration_days))

    if progress < 0.15:
        stage = "Early establishment"
    elif progress < 0.60:
        stage = "Vegetative growth"
    elif progress < 0.80:
        stage = "Reproductive growth"
    elif progress < 1.0:
        stage = "Ripening / grain filling"
    else:
        stage = "Expected maturity window reached"

    return {
        "duration_days": duration_days,
        "maturity_date": maturity_date,
        "remaining": remaining,
        "progress": progress,
        "stage": stage,
    }
